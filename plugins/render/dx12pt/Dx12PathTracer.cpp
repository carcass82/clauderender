#include "Dx12PathTracer.h"

#include <cr/Log.h>
#include <cr/ShaderLibrary.h>
#include <cr/Types.h>
#include <cr/base/Algorithm.h>
#include <cr/base/Containers.h>
#include <cr/base/Math.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>
#include <cr/base/Time.h>

#include <dxcapi.h>

namespace
{

using Microsoft::WRL::ComPtr;

// Structs shared with pathtrace.hlsl (structured buffers pack members to 4 bytes, no padding).
// cr::PtTriangle and cr::BvhTriangle are uploaded as they are.
static_assert(sizeof(cr::PtTriangle) == 31 * 4 && sizeof(cr::BvhTriangle) == 10 * 4);

struct GpuMaterial
{
	cr::Float3 BaseColor, Emissive;
	f32 Metallic, Roughness, Reflectance, Opacity;
	i32 Blend;
	f32 Transmission, Ior;
	i32 BaseColorTexture, MetallicRoughnessTexture, EmissiveTexture, NormalTexture;
	f32 AmbientOcclusion;
	i32 OcclusionTexture;
};
struct GpuLight
{
	i32 Type;
	cr::Float3 Color;
	f32 Intensity;
	cr::Float3 Position, Direction;
	f32 Range;
	i32 CastShadows;
};
struct GpuImage
{
	i32 Width, Height;
	u32 Offset; // first texel
};
// Root constants: the cbuffer `Push`, where a float3 plus a scalar fill one 16-byte register.
struct PushConstants
{
	cr::Float3 Position;
	i32 Width;
	cr::Float3 Forward;
	i32 Height;
	cr::Float3 Right;
	u32 SampleIndex;
	cr::Float3 Up;
	u32 LightCount;
	cr::Float3 Background;
	f32 Epsilon;
	i32 HasTranslucent;
	i32 EnvironmentSize;
	f32 Exposure;
	i32 EnvironmentRes; // 0 = no importance sampling
	f32 InvGamma;
	i32 DebugMode;  // cr::DebugView, 0 = lit
	i32 ToneMapper; // cr::ToneMapper
	u32 Samples;    // samples per pixel in this dispatch
};
static_assert(sizeof(PushConstants) == 112);

constexpr UINT kROOT_CONSTANTS = sizeof(PushConstants) / 4;
constexpr UINT kFIRST_SRV_PARAM = 2;                 // 0: constants, 1: acceleration structure
constexpr UINT kACCUM_PARAM = kFIRST_SRV_PARAM + 10; // after the kSLOT_COUNT buffers
constexpr UINT kPIXELS_PARAM = kACCUM_PARAM + 1;
constexpr UINT kRECORD_SIZE = D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT;
constexpr UINT kTABLE_ALIGNMENT = D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT;

bool Check(HRESULT inHr, const char* inWhat)
{
	if (FAILED(inHr))
	{
		cr::LogError("Direct3D 12 path tracer: {} failed (0x{:08x})", inWhat, u32(inHr));
		return false;
	}
	return true;
}

D3D12_RESOURCE_BARRIER Transition(ID3D12Resource* inResource, D3D12_RESOURCE_STATES inBefore, D3D12_RESOURCE_STATES inAfter)
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = inResource;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	b.Transition.StateBefore = inBefore;
	b.Transition.StateAfter = inAfter;
	return b;
}

D3D12_RESOURCE_BARRIER UavBarrier()
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	return b;
}

// HLSL library (shader model 6.3) -> validated DXIL. Strict IEEE arithmetic, like the other kernels.
ComPtr<IDxcBlob> CompileLibrary(const cr::String& inSource)
{
	ComPtr<IDxcCompiler3> compiler;
	if (!Check(DxcCreateInstance(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler)), "DxcCreateInstance"))
	{
		return nullptr;
	}
	const DxcBuffer buffer{inSource.data(), inSource.size(), DXC_CP_UTF8};
	LPCWSTR arguments[] = {L"-T", L"lib_6_3", L"-Gis", L"-denorm", L"preserve"};
	ComPtr<IDxcResult> result;
	if (!Check(compiler->Compile(&buffer, arguments, UINT32(cr::Size(arguments)), nullptr, IID_PPV_ARGS(&result)), "DXC compile"))
	{
		return nullptr;
	}
	ComPtr<IDxcBlobUtf8> messages;
	result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&messages), nullptr);
	if (messages && messages->GetStringLength() > 0)
	{
		cr::LogWarning("pathtrace.hlsl: {}", messages->GetStringPointer());
	}
	HRESULT status = S_OK;
	result->GetStatus(&status);
	ComPtr<IDxcBlob> object;
	if (FAILED(status) || FAILED(result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr)))
	{
		cr::LogError("Direct3D 12 path tracer: pathtrace.hlsl does not compile");
		return nullptr;
	}
	return object;
}

} // namespace

Dx12PathTracer::Dx12PathTracer(const Dx12PtContext& inContext, cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer)
	: Context(inContext)
	, Window(inWindow)
	, Framebuffer(inFramebuffer)
{
}

Dx12PathTracer::~Dx12PathTracer()
{
	// Every submit waits for completion, so nothing is in flight.
	if (Event)
	{
		CloseHandle(Event);
	}
}

bool Dx12PathTracer::Init()
{
	ID3D12Device5* device = Context.Device.Get();
	if (!Check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&Allocator)), "CreateCommandAllocator")
	    || !Check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, Allocator.Get(), nullptr, IID_PPV_ARGS(&Commands)), "CreateCommandList")
	    || !Check(Commands->Close(), "Close") || !Check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&Fence)), "CreateFence"))
	{
		return false;
	}
	Event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	CreateTimer();
	return Event && CreatePipeline();
}

void Dx12PathTracer::CreateTimer()
{
	D3D12_QUERY_HEAP_DESC heap{};
	heap.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
	heap.Count = 2;
	if (FAILED(Context.Queue->GetTimestampFrequency(&TimerFrequency)) || FAILED(Context.Device->CreateQueryHeap(&heap, IID_PPV_ARGS(&TimerHeap)))
	    || !CreateBuffer(TimerReadback, 2 * sizeof(u64), Heap::eREADBACK))
	{
		TimerHeap.Reset();
	}
}

void Dx12PathTracer::ReadTimer()
{
	void* mapped = nullptr;
	if (TimerHeap && SUCCEEDED(TimerReadback->Map(0, nullptr, &mapped)))
	{
		const u64* ticks = static_cast<const u64*>(mapped);
		Framebuffer.GpuMs = f32(f64(ticks[1] - ticks[0]) * 1000.0 / f64(TimerFrequency));
		const D3D12_RANGE written{0, 0};
		TimerReadback->Unmap(0, &written);
	}
}

bool Dx12PathTracer::CreatePipeline()
{
	ID3D12Device5* device = Context.Device.Get();

	// --- Root signature: constants, acceleration structure, 10 read-only and 2 read-write buffers ---
	cr::Array<D3D12_ROOT_PARAMETER> params(kPIXELS_PARAM + 1);
	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[0].Constants = {0, 0, kROOT_CONSTANTS};
	for (UINT i = 1; i < kACCUM_PARAM; ++i) // t0 is the acceleration structure, t1... the buffers
	{
		params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
		params[i].Descriptor = {i - 1, 0};
	}
	for (UINT i = kACCUM_PARAM; i <= kPIXELS_PARAM; ++i)
	{
		params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
		params[i].Descriptor = {i - kACCUM_PARAM, 0};
	}
	for (D3D12_ROOT_PARAMETER& p : params)
	{
		p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
	}
	D3D12_ROOT_SIGNATURE_DESC rootDesc{};
	rootDesc.NumParameters = UINT(params.size());
	rootDesc.pParameters = params.data();
	ComPtr<ID3DBlob> blob, errors;
	if (FAILED(D3D12SerializeRootSignature(&rootDesc, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &errors)))
	{
		cr::LogError("Direct3D 12 path tracer: root signature: {}", errors ? static_cast<const char*>(errors->GetBufferPointer()) : "failed");
		return false;
	}
	if (!Check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&RootSignature)), "CreateRootSignature"))
	{
		return false;
	}

	// --- Pipeline: ray generation, miss, and a hit group with the closest-hit shader ---
	const cr::String dir = cr::String(CR_SHADER_DIR) + "/hlsl";
	const cr::String source = cr::LoadShaderSource(dir + "/pathtrace.hlsl", dir);
	ComPtr<IDxcBlob> dxil = source.empty() ? nullptr : CompileLibrary(source);
	if (!dxil)
	{
		return false;
	}
	D3D12_DXIL_LIBRARY_DESC library{};
	library.DXILLibrary = {dxil->GetBufferPointer(), dxil->GetBufferSize()};
	D3D12_HIT_GROUP_DESC hitGroup{};
	hitGroup.HitGroupExport = L"HitGroup";
	hitGroup.Type = D3D12_HIT_GROUP_TYPE_TRIANGLES;
	hitGroup.ClosestHitShaderImport = L"ClosestHit";
	D3D12_RAYTRACING_SHADER_CONFIG shaderConfig{sizeof(i32), sizeof(f32) * 2}; // payload, barycentrics
	D3D12_GLOBAL_ROOT_SIGNATURE globalRoot{RootSignature.Get()};
	D3D12_RAYTRACING_PIPELINE_CONFIG pipelineConfig{1}; // the path loop is in the ray generation shader
	const D3D12_STATE_SUBOBJECT subobjects[] = {
		{D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &library},
		{D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hitGroup},
		{D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shaderConfig},
		{D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &globalRoot},
		{D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pipelineConfig},
	};
	D3D12_STATE_OBJECT_DESC pipelineDesc{D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, UINT(cr::Size(subobjects)), subobjects};
	if (!Check(device->CreateStateObject(&pipelineDesc, IID_PPV_ARGS(&Pipeline)), "CreateStateObject"))
	{
		return false;
	}

	// --- Shader table: ray generation, miss and hit records, each table on its own alignment ---
	ComPtr<ID3D12StateObjectProperties> properties;
	if (!Check(Pipeline.As(&properties), "ID3D12StateObjectProperties") || !CreateBuffer(ShaderTable, 3 * kTABLE_ALIGNMENT, Heap::eUPLOAD))
	{
		return false;
	}
	const wchar_t* const names[] = {L"RayGen", L"Miss", L"HitGroup"};
	u8* table = nullptr;
	if (!Check(ShaderTable->Map(0, nullptr, reinterpret_cast<void**>(&table)), "Map"))
	{
		return false;
	}
	for (UINT i = 0; i < 3; ++i)
	{
		const void* id = properties->GetShaderIdentifier(names[i]);
		if (!id)
		{
			ShaderTable->Unmap(0, nullptr);
			cr::LogError("Direct3D 12 path tracer: shader export missing from pathtrace.hlsl");
			return false;
		}
		cr::MemCopy(table + i * kTABLE_ALIGNMENT, id, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
	}
	ShaderTable->Unmap(0, nullptr);
	return true;
}

bool Dx12PathTracer::CreateBuffer(
	ComPtr<ID3D12Resource>& outBuffer, UINT64 inSize, Heap inHeap, D3D12_RESOURCE_FLAGS inFlags, D3D12_RESOURCE_STATES inState)
{
	outBuffer.Reset();
	D3D12_HEAP_PROPERTIES props{};
	props.Type = inHeap == Heap::eDEFAULT ? D3D12_HEAP_TYPE_DEFAULT : inHeap == Heap::eUPLOAD ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_READBACK;
	if (inHeap == Heap::eUPLOAD)
	{
		inState = D3D12_RESOURCE_STATE_GENERIC_READ;
	}
	else if (inHeap == Heap::eREADBACK)
	{
		inState = D3D12_RESOURCE_STATE_COPY_DEST;
	}
	D3D12_RESOURCE_DESC desc{};
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = cr::Max<UINT64>(inSize, 256); // empty arrays still need a bindable buffer
	desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
	desc.SampleDesc = {1, 0};
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	desc.Flags = inFlags;
	return Check(Context.Device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, inState, nullptr, IID_PPV_ARGS(&outBuffer)),
	             "CreateCommittedResource");
}

template<typename Record>
bool Dx12PathTracer::Submit(Record&& inRecord)
{
	if (!Check(Allocator->Reset(), "command allocator reset") || !Check(Commands->Reset(Allocator.Get(), nullptr), "command list reset"))
	{
		return false;
	}
	inRecord(Commands.Get());
	if (!Check(Commands->Close(), "Close"))
	{
		return false;
	}
	ID3D12CommandList* lists[] = {Commands.Get()};
	Context.Queue->ExecuteCommandLists(1, lists);
	if (!Check(Context.Queue->Signal(Fence.Get(), ++FenceValue), "Signal")
	    || !Check(Fence->SetEventOnCompletion(FenceValue, Event), "SetEventOnCompletion"))
	{
		return false;
	}
	WaitForSingleObject(Event, INFINITE);
	return true;
}

bool Dx12PathTracer::UploadBuffer(ComPtr<ID3D12Resource>& outBuffer, const void* inData, UINT64 inSize)
{
	ComPtr<ID3D12Resource> staging;
	if (!CreateBuffer(outBuffer, inSize, Heap::eDEFAULT) || !CreateBuffer(staging, inSize, Heap::eUPLOAD))
	{
		return false;
	}
	if (inSize == 0)
	{
		return true;
	}
	void* mapped = nullptr;
	if (!Check(staging->Map(0, nullptr, &mapped), "Map"))
	{
		return false;
	}
	cr::MemCopy(mapped, inData, inSize);
	staging->Unmap(0, nullptr);
	return Submit(
		[&](ID3D12GraphicsCommandList4* inCommands)
		{
			D3D12_RESOURCE_BARRIER to = Transition(outBuffer.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
			inCommands->ResourceBarrier(1, &to);
			inCommands->CopyBufferRegion(outBuffer.Get(), 0, staging.Get(), 0, inSize);
			D3D12_RESOURCE_BARRIER from = Transition(outBuffer.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			inCommands->ResourceBarrier(1, &from);
		});
}

bool Dx12PathTracer::BuildAccel(ComPtr<ID3D12Resource>& outAccel, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inInputs)
{
	D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO sizes{};
	Context.Device->GetRaytracingAccelerationStructurePrebuildInfo(&inInputs, &sizes);
	ComPtr<ID3D12Resource> scratch;
	if (!CreateBuffer(outAccel,
	                  sizes.ResultDataMaxSizeInBytes,
	                  Heap::eDEFAULT,
	                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
	                  D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)
	    || !CreateBuffer(scratch,
	                     sizes.ScratchDataSizeInBytes,
	                     Heap::eDEFAULT,
	                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
	                     D3D12_RESOURCE_STATE_COMMON))
	{
		return false;
	}
	D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
	build.Inputs = inInputs;
	build.DestAccelerationStructureData = outAccel->GetGPUVirtualAddress();
	build.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
	return Submit(
		[&](ID3D12GraphicsCommandList4* inCommands)
		{
			D3D12_RESOURCE_BARRIER to = Transition(scratch.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			inCommands->ResourceBarrier(1, &to);
			inCommands->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
			D3D12_RESOURCE_BARRIER done = UavBarrier();
			inCommands->ResourceBarrier(1, &done);
		});
}

void Dx12PathTracer::SetScene(const cr::Scene& inScene)
{
	Scene.Build(inScene);
	View = {}; // restart accumulation
	SceneReady = false;

	// Triangle edges in the order of PtScene::triangles, which is the primitive order of the BLAS.
	cr::Array<cr::BvhTriangle> edges(Scene.Bvh.TriangleCount());
	for (const cr::BvhTriangle& tri : Scene.Bvh.Triangles())
	{
		edges[tri.Id] = tri;
	}
	cr::Array<cr::Float3> positions;
	positions.reserve(edges.size() * 3);
	for (const cr::BvhTriangle& tri : edges)
	{
		positions.insert(positions.end(), {tri.V0, tri.V0 + tri.Edge1, tri.V0 + tri.Edge2});
	}

	cr::Array<GpuMaterial> materials;
	for (const cr::PtMaterial& m : Scene.Materials)
	{
		materials.push_back({m.BaseColor,
		                     m.Emissive,
		                     m.Metallic,
		                     m.Roughness,
		                     m.Reflectance,
		                     m.Opacity,
		                     m.Blend ? 1 : 0,
		                     m.Transmission,
		                     m.Ior,
		                     m.BaseColorTexture,
		                     m.MetallicRoughnessTexture,
		                     m.EmissiveTexture,
		                     m.NormalTexture,
		                     m.AmbientOcclusion,
		                     m.OcclusionTexture});
	}

	cr::Array<GpuImage> images;
	cr::Array<u32> texels;
	for (const cr::PtTexture& t : Scene.Textures)
	{
		images.push_back({t.Width, t.Height, u32(texels.size())});
		const usize count = usize(t.Width) * t.Height;
		texels.resize(texels.size() + count);
		if (count)
		{
			cr::MemCopy(texels.data() + texels.size() - count, t.Rgba, count * 4);
		}
	}

	auto upload = [&](u32 inSlot, const auto& inData) { return UploadBuffer(Buffers[inSlot], inData.data(), inData.size() * sizeof(inData[0])); };
	if (!upload(kTRIANGLES, Scene.Triangles) || !upload(kEDGES, edges) || !upload(kMATERIALS, materials) || !upload(kIMAGES, images)
	    || !upload(kTEXELS, texels) || !upload(kSRGB, Scene.SrgbToLinear) || !upload(kENVIRONMENT, inScene.Sky.Texels)
	    || !upload(kENVIRONMENT_CDF, Scene.EnvironmentCdf) || !upload(kDFG, Scene.Dfg))
	{
		return;
	}

	// --- Acceleration structures: one BLAS with every world-space triangle, one instance of it ---
	ComPtr<ID3D12Resource> vertices, instances;
	if (!UploadBuffer(vertices, positions.data(), positions.size() * sizeof(cr::Float3)))
	{
		return;
	}
	D3D12_RAYTRACING_GEOMETRY_DESC geometry{};
	geometry.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
	geometry.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE; // transparency is handled by the integrator
	geometry.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
	geometry.Triangles.VertexCount = UINT(positions.size());
	geometry.Triangles.VertexBuffer = {vertices->GetGPUVirtualAddress(), sizeof(cr::Float3)};
	D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
	inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
	inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
	inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
	inputs.NumDescs = 1;
	inputs.pGeometryDescs = &geometry;
	if (!BuildAccel(Blas, inputs))
	{
		return;
	}

	D3D12_RAYTRACING_INSTANCE_DESC instance{};
	instance.Transform[0][0] = instance.Transform[1][1] = instance.Transform[2][2] = 1.0f;
	instance.InstanceMask = 0xff;
	instance.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
	instance.AccelerationStructure = Blas->GetGPUVirtualAddress();
	if (!UploadBuffer(instances, &instance, sizeof(instance)))
	{
		return;
	}
	inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
	inputs.InstanceDescs = instances->GetGPUVirtualAddress();
	if (!BuildAccel(Tlas, inputs))
	{
		return;
	}
	SceneReady = true;
}

void Dx12PathTracer::Render(const cr::Camera& inCamera)
{
	cr::Int2 size = Window.GetFramebufferSize();
	if (!SceneReady || size.x <= 0 || size.y <= 0)
	{
		return;
	}

	cr::PtView view;
	view.Position = inCamera.Position;
	inCamera.RayBasis(view.Forward, view.Right, view.Up);
	view.Width = size.x;
	view.Height = size.y;
	view.DebugMode = i32(Scene.Source->DebugMode);
	const usize pixelCount = usize(size.x) * size.y;
	const bool restart = !(view == View); // camera moved, window resized or debug view changed
	if (restart)
	{
		// The buffers depend on the size only: a camera move just starts counting samples again (the first sample ignores the old sums).
		const bool resized = !Accum || View.Width != view.Width || View.Height != view.Height;
		View = {};
		if (resized)
		{
			const D3D12_RESOURCE_FLAGS uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			if (!CreateBuffer(Accum, pixelCount * sizeof(cr::Float3), Heap::eDEFAULT, uav)
			    || !CreateBuffer(Pixels, pixelCount * sizeof(u32), Heap::eDEFAULT, uav)
			    || !CreateBuffer(Readback, pixelCount * sizeof(u32), Heap::eREADBACK)
			    || !Submit(
					[&](ID3D12GraphicsCommandList4* inCommands)
					{
						const D3D12_RESOURCE_BARRIER to[]
				            = {Transition(Accum.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
				               Transition(Pixels.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
						inCommands->ResourceBarrier(2, to);
					}))
			{
				return;
			}
			Framebuffer.Width = size.x;
			Framebuffer.Height = size.y;
			Framebuffer.Pixels.assign(pixelCount, 0xff000000u);
		}
		View = view;
		SampleCount = 0;
		TotalMs = 0.0;
		LastSamples = 0;
	}

	auto start = cr::Now();
	cr::Array<GpuLight> lights; // re-uploaded every frame: lights may change
	for (const cr::Light& l : Scene.Source->Lights)
	{
		lights.push_back(
			{l.Type == cr::LightType::eDIRECTIONAL ? 0 : 1, l.Color, l.Intensity, l.Position, l.Direction, l.Range, l.CastShadows ? 1 : 0});
	}
	const UINT64 lightBytes = lights.size() * sizeof(GpuLight);
	ComPtr<ID3D12Resource>& lightBuffer = Buffers[kLIGHTS];
	if (!lightBuffer || LightCapacity < lightBytes)
	{
		if (!CreateBuffer(lightBuffer, lightBytes, Heap::eUPLOAD))
		{
			return;
		}
		LightCapacity = lightBuffer->GetDesc().Width;
	}
	if (lightBytes)
	{
		void* mapped = nullptr;
		if (!Check(lightBuffer->Map(0, nullptr, &mapped), "Map"))
		{
			return;
		}
		cr::MemCopy(mapped, lights.data(), lightBytes);
		lightBuffer->Unmap(0, nullptr);
	}

	// Debug views hold one value, not a sum: one "sample".
	const u32 samples = View.DebugMode != 0 ? 1 : cr::PtChooseSamples(Scene.Source->SamplesPerFrame, SampleCount == 0, LastGpuMs, LastSamples);
	const PushConstants push{View.Position,
	                         View.Width,
	                         View.Forward,
	                         View.Height,
	                         View.Right,
	                         SampleCount,
	                         View.Up,
	                         u32(lights.size()),
	                         Scene.Background,
	                         Scene.Epsilon,
	                         Scene.HasTranslucent ? 1 : 0,
	                         Scene.Source->Sky.IsValid() ? Scene.Source->Sky.Size : 0,
	                         Scene.Source->Exposure,
	                         Scene.HostView().EnvironmentRes,
	                         1.0f / Scene.Source->Gamma,
	                         View.DebugMode,
	                         i32(Scene.Source->ToneMapping),
	                         samples};
	const bool ok = Submit(
		[&](ID3D12GraphicsCommandList4* inCommands)
		{
			inCommands->SetComputeRootSignature(RootSignature.Get());
			inCommands->SetPipelineState1(Pipeline.Get());
			inCommands->SetComputeRoot32BitConstants(0, kROOT_CONSTANTS, &push, 0);
			inCommands->SetComputeRootShaderResourceView(1, Tlas->GetGPUVirtualAddress());
			static_assert(kACCUM_PARAM == kFIRST_SRV_PARAM + kSLOT_COUNT);
			for (UINT i = 0; i < kSLOT_COUNT; ++i)
			{
				inCommands->SetComputeRootShaderResourceView(kFIRST_SRV_PARAM + i, Buffers[i]->GetGPUVirtualAddress());
			}
			inCommands->SetComputeRootUnorderedAccessView(kACCUM_PARAM, Accum->GetGPUVirtualAddress());
			inCommands->SetComputeRootUnorderedAccessView(kPIXELS_PARAM, Pixels->GetGPUVirtualAddress());

			const D3D12_GPU_VIRTUAL_ADDRESS table = ShaderTable->GetGPUVirtualAddress();
			D3D12_DISPATCH_RAYS_DESC dispatch{};
			dispatch.RayGenerationShaderRecord = {table, kRECORD_SIZE};
			dispatch.MissShaderTable = {table + kTABLE_ALIGNMENT, kRECORD_SIZE, kRECORD_SIZE};
			dispatch.HitGroupTable = {table + 2 * kTABLE_ALIGNMENT, kRECORD_SIZE, kRECORD_SIZE};
			dispatch.Width = UINT(View.Width);
			dispatch.Height = UINT(View.Height);
			dispatch.Depth = 1;
			if (TimerHeap)
			{
				inCommands->EndQuery(TimerHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
			}
			inCommands->DispatchRays(&dispatch);
			if (TimerHeap)
			{
				inCommands->EndQuery(TimerHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
				inCommands->ResolveQueryData(TimerHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, TimerReadback.Get(), 0);
			}

			D3D12_RESOURCE_BARRIER toCopy = Transition(Pixels.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
			inCommands->ResourceBarrier(1, &toCopy);
			inCommands->CopyBufferRegion(Readback.Get(), 0, Pixels.Get(), 0, pixelCount * sizeof(u32));
			D3D12_RESOURCE_BARRIER toUav = Transition(Pixels.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			inCommands->ResourceBarrier(1, &toUav);
		});
	if (!ok)
	{
		return;
	}
	const D3D12_RANGE range{0, pixelCount * sizeof(u32)};
	void* mapped = nullptr;
	if (!Check(Readback->Map(0, &range, &mapped), "Map"))
	{
		return;
	}
	cr::MemCopy(Framebuffer.Pixels.data(), mapped, pixelCount * sizeof(u32));
	Readback->Unmap(0, nullptr);
	ReadTimer(); // Submit() waited for the commands
	SampleCount += samples;
	LastSamples = samples;
	LastGpuMs = Framebuffer.GpuMs > 0.0f ? Framebuffer.GpuMs : f32(cr::ElapsedMs(start)); // no GPU timer: the CPU time of the frame

	TotalMs += cr::ElapsedMs(start);
}

bool Dx12PathTracer::ReadRadiance(cr::Array<f32>& outRgb, i32& outWidth, i32& outHeight)
{
	if (SampleCount == 0 || View.DebugMode != 0 || !Accum) // a debug view holds a value, not a sum
	{
		return false;
	}
	const usize pixelCount = usize(View.Width) * View.Height;
	const UINT64 bytes = pixelCount * sizeof(cr::Float3);
	ComPtr<ID3D12Resource> staging;
	if (!CreateBuffer(staging, bytes, Heap::eREADBACK)
	    || !Submit(
			[&](ID3D12GraphicsCommandList4* inCommands)
			{
				D3D12_RESOURCE_BARRIER toCopy = Transition(Accum.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
				inCommands->ResourceBarrier(1, &toCopy);
				inCommands->CopyBufferRegion(staging.Get(), 0, Accum.Get(), 0, bytes);
				D3D12_RESOURCE_BARRIER toUav = Transition(Accum.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
				inCommands->ResourceBarrier(1, &toUav);
			}))
	{
		return false;
	}
	const D3D12_RANGE range{0, bytes};
	void* mapped = nullptr;
	if (!Check(staging->Map(0, &range, &mapped), "Map"))
	{
		return false;
	}
	outWidth = View.Width;
	outHeight = View.Height;
	outRgb.resize(pixelCount * 3);
	const f32 scale = 1.0f / f32(SampleCount);
	const auto* sums = static_cast<const f32*>(mapped);
	for (usize i = 0; i < pixelCount * 3; ++i)
	{
		outRgb[i] = sums[i] * scale;
	}
	staging->Unmap(0, nullptr);
	return true;
}

cr::String Dx12PathTracer::Status() const
{
	if (SampleCount == 0)
	{
		return {};
	}
	return cr::FormatString("{} spp - {:.2f} ms/spp", SampleCount, TotalMs / SampleCount);
}
