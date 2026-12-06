#include "Dx12PathTracer.h"

#include <cr/Log.h>
#include <cr/ShaderLibrary.h>

#include <dxcapi.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>
#include <vector>

namespace
{

using Microsoft::WRL::ComPtr;

// Structs shared with pathtrace.hlsl (structured buffers pack members to 4 bytes, no padding).
// cr::PtTriangle and cr::BvhTriangle are uploaded as they are.
static_assert(sizeof(cr::PtTriangle) == 19 * 4 && sizeof(cr::BvhTriangle) == 10 * 4);

struct GpuMaterial
{
	glm::vec3 diffuse, specular, emissive;
	float shininess, diffuseProbability;
	int diffuseTexture;
	float opacity;
	int blend;
	float transmission, ior;
	glm::vec3 tint;
};
struct GpuLight
{
	int type;
	glm::vec3 color;
	float intensity;
	glm::vec3 position, direction;
	float range;
	int castShadows;
};
struct GpuImage
{
	int width, height;
	uint32_t offset; // first texel
};
// Root constants: the cbuffer `Push`, where a float3 plus a scalar fill one 16-byte register.
struct PushConstants
{
	glm::vec3 position;
	int width;
	glm::vec3 forward;
	int height;
	glm::vec3 right;
	uint32_t sampleIndex;
	glm::vec3 up;
	uint32_t lightCount;
	glm::vec3 background;
	float epsilon;
	int hasTranslucent;
	int environmentSize;
	float exposure;
	int environmentRes; // 0 = no importance sampling
};
static_assert(sizeof(PushConstants) == 96);

constexpr UINT kRootConstants = sizeof(PushConstants) / 4;
constexpr UINT kFirstSrvParam = 2; // 0: constants, 1: acceleration structure
constexpr UINT kAccumParam = kFirstSrvParam + 9;
constexpr UINT kPixelsParam = kAccumParam + 1;
constexpr UINT kRecordSize = D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT;
constexpr UINT kTableAlignment = D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT;

bool Check(HRESULT hr, const char* what)
{
	if (FAILED(hr))
	{
		cr::LogError("Direct3D 12 path tracer: {} failed (0x{:08x})", what, unsigned(hr));
		return false;
	}
	return true;
}

D3D12_RESOURCE_BARRIER Transition(ID3D12Resource* resource,
                                  D3D12_RESOURCE_STATES before,
                                  D3D12_RESOURCE_STATES after)
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = resource;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	b.Transition.StateBefore = before;
	b.Transition.StateAfter = after;
	return b;
}

D3D12_RESOURCE_BARRIER UavBarrier()
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	return b;
}

// HLSL library (shader model 6.3) -> validated DXIL. Strict IEEE arithmetic, like the other kernels.
ComPtr<IDxcBlob> CompileLibrary(const std::string& source)
{
	ComPtr<IDxcCompiler3> compiler;
	if (!Check(DxcCreateInstance(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler)), "DxcCreateInstance"))
	{
		return nullptr;
	}
	const DxcBuffer buffer{source.data(), source.size(), DXC_CP_UTF8};
	LPCWSTR arguments[] = {L"-T", L"lib_6_3", L"-Gis", L"-denorm", L"preserve"};
	ComPtr<IDxcResult> result;
	if (!Check(compiler->Compile(&buffer,
	                             arguments,
	                             UINT32(std::size(arguments)),
	                             nullptr,
	                             IID_PPV_ARGS(&result)),
	           "DXC compile"))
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

Dx12PathTracer::Dx12PathTracer(const Dx12PtContext& context,
                               cr::IWindow& window,
                               cr::CpuFramebuffer& framebuffer)
	: m_context(context)
	, m_window(window)
	, m_framebuffer(framebuffer)
{
}

Dx12PathTracer::~Dx12PathTracer()
{
	// Every submit waits for completion, so nothing is in flight.
	if (m_event)
	{
		CloseHandle(m_event);
	}
}

bool Dx12PathTracer::Init()
{
	ID3D12Device5* device = m_context.device.Get();
	if (!Check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                          IID_PPV_ARGS(&m_allocator)),
	           "CreateCommandAllocator")
	    || !Check(device->CreateCommandList(0,
	                                        D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                        m_allocator.Get(),
	                                        nullptr,
	                                        IID_PPV_ARGS(&m_commands)),
	              "CreateCommandList")
	    || !Check(m_commands->Close(), "Close")
	    || !Check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence)),
	              "CreateFence"))
	{
		return false;
	}
	m_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	return m_event && CreatePipeline();
}

bool Dx12PathTracer::CreatePipeline()
{
	ID3D12Device5* device = m_context.device.Get();

	// --- Root signature: constants, acceleration structure, 9 read-only and 2 read-write buffers ---
	std::vector<D3D12_ROOT_PARAMETER> params(kPixelsParam + 1);
	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[0].Constants = {0, 0, kRootConstants};
	for (UINT i = 1; i < kAccumParam; ++i) // t0 is the acceleration structure, t1... the buffers
	{
		params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
		params[i].Descriptor = {i - 1, 0};
	}
	for (UINT i = kAccumParam; i <= kPixelsParam; ++i)
	{
		params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
		params[i].Descriptor = {i - kAccumParam, 0};
	}
	for (D3D12_ROOT_PARAMETER& p : params)
	{
		p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
	}
	D3D12_ROOT_SIGNATURE_DESC rootDesc{};
	rootDesc.NumParameters = UINT(params.size());
	rootDesc.pParameters = params.data();
	ComPtr<ID3DBlob> blob, errors;
	if (FAILED(
			D3D12SerializeRootSignature(&rootDesc, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &errors)))
	{
		cr::LogError("Direct3D 12 path tracer: root signature: {}",
		             errors ? static_cast<const char*>(errors->GetBufferPointer()) : "failed");
		return false;
	}
	if (!Check(device->CreateRootSignature(0,
	                                       blob->GetBufferPointer(),
	                                       blob->GetBufferSize(),
	                                       IID_PPV_ARGS(&m_rootSignature)),
	           "CreateRootSignature"))
	{
		return false;
	}

	// --- Pipeline: ray generation, miss, and a hit group with the closest-hit shader ---
	const std::string dir = std::string(CR_SHADER_DIR) + "/hlsl";
	const std::string source = cr::LoadShaderSource(dir + "/pathtrace.hlsl", dir);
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
	D3D12_RAYTRACING_SHADER_CONFIG shaderConfig{sizeof(int),
	                                            sizeof(float) * 2}; // payload, barycentrics
	D3D12_GLOBAL_ROOT_SIGNATURE globalRoot{m_rootSignature.Get()};
	D3D12_RAYTRACING_PIPELINE_CONFIG pipelineConfig{
		1}; // the path loop is in the ray generation shader
	const D3D12_STATE_SUBOBJECT subobjects[] = {
		{D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &library},
		{D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hitGroup},
		{D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shaderConfig},
		{D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &globalRoot},
		{D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pipelineConfig},
	};
	D3D12_STATE_OBJECT_DESC pipelineDesc{D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
	                                     UINT(std::size(subobjects)),
	                                     subobjects};
	if (!Check(device->CreateStateObject(&pipelineDesc, IID_PPV_ARGS(&m_pipeline)),
	           "CreateStateObject"))
	{
		return false;
	}

	// --- Shader table: ray generation, miss and hit records, each table on its own alignment ---
	ComPtr<ID3D12StateObjectProperties> properties;
	if (!Check(m_pipeline.As(&properties), "ID3D12StateObjectProperties")
	    || !CreateBuffer(m_shaderTable, 3 * kTableAlignment, Heap::Upload))
	{
		return false;
	}
	const wchar_t* const names[] = {L"RayGen", L"Miss", L"HitGroup"};
	uint8_t* table = nullptr;
	if (!Check(m_shaderTable->Map(0, nullptr, reinterpret_cast<void**>(&table)), "Map"))
	{
		return false;
	}
	for (UINT i = 0; i < 3; ++i)
	{
		const void* id = properties->GetShaderIdentifier(names[i]);
		if (!id)
		{
			m_shaderTable->Unmap(0, nullptr);
			cr::LogError("Direct3D 12 path tracer: shader export missing from pathtrace.hlsl");
			return false;
		}
		std::memcpy(table + i * kTableAlignment, id, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
	}
	m_shaderTable->Unmap(0, nullptr);
	return true;
}

bool Dx12PathTracer::CreateBuffer(ComPtr<ID3D12Resource>& out,
                                  UINT64 size,
                                  Heap heap,
                                  D3D12_RESOURCE_FLAGS flags,
                                  D3D12_RESOURCE_STATES state)
{
	out.Reset();
	D3D12_HEAP_PROPERTIES props{};
	props.Type = heap == Heap::Default  ? D3D12_HEAP_TYPE_DEFAULT
	             : heap == Heap::Upload ? D3D12_HEAP_TYPE_UPLOAD
	                                    : D3D12_HEAP_TYPE_READBACK;
	if (heap == Heap::Upload)
	{
		state = D3D12_RESOURCE_STATE_GENERIC_READ;
	}
	else if (heap == Heap::Readback)
	{
		state = D3D12_RESOURCE_STATE_COPY_DEST;
	}
	D3D12_RESOURCE_DESC desc{};
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = std::max<UINT64>(size, 256); // empty arrays still need a bindable buffer
	desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
	desc.SampleDesc = {1, 0};
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	desc.Flags = flags;
	return Check(m_context.device->CreateCommittedResource(&props,
	                                                       D3D12_HEAP_FLAG_NONE,
	                                                       &desc,
	                                                       state,
	                                                       nullptr,
	                                                       IID_PPV_ARGS(&out)),
	             "CreateCommittedResource");
}

template<typename Record>
bool Dx12PathTracer::Submit(Record&& record)
{
	if (!Check(m_allocator->Reset(), "command allocator reset")
	    || !Check(m_commands->Reset(m_allocator.Get(), nullptr), "command list reset"))
	{
		return false;
	}
	record(m_commands.Get());
	if (!Check(m_commands->Close(), "Close"))
	{
		return false;
	}
	ID3D12CommandList* lists[] = {m_commands.Get()};
	m_context.queue->ExecuteCommandLists(1, lists);
	if (!Check(m_context.queue->Signal(m_fence.Get(), ++m_fenceValue), "Signal")
	    || !Check(m_fence->SetEventOnCompletion(m_fenceValue, m_event), "SetEventOnCompletion"))
	{
		return false;
	}
	WaitForSingleObject(m_event, INFINITE);
	return true;
}

bool Dx12PathTracer::UploadBuffer(ComPtr<ID3D12Resource>& out, const void* data, UINT64 size)
{
	ComPtr<ID3D12Resource> staging;
	if (!CreateBuffer(out, size, Heap::Default) || !CreateBuffer(staging, size, Heap::Upload))
	{
		return false;
	}
	if (size == 0)
	{
		return true;
	}
	void* mapped = nullptr;
	if (!Check(staging->Map(0, nullptr, &mapped), "Map"))
	{
		return false;
	}
	std::memcpy(mapped, data, size);
	staging->Unmap(0, nullptr);
	return Submit(
		[&](ID3D12GraphicsCommandList4* commands)
		{
			D3D12_RESOURCE_BARRIER to = Transition(out.Get(),
			                                       D3D12_RESOURCE_STATE_COMMON,
			                                       D3D12_RESOURCE_STATE_COPY_DEST);
			commands->ResourceBarrier(1, &to);
			commands->CopyBufferRegion(out.Get(), 0, staging.Get(), 0, size);
			D3D12_RESOURCE_BARRIER from = Transition(out.Get(),
			                                         D3D12_RESOURCE_STATE_COPY_DEST,
			                                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			commands->ResourceBarrier(1, &from);
		});
}

bool Dx12PathTracer::BuildAccel(ComPtr<ID3D12Resource>& out,
                                const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs)
{
	D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO sizes{};
	m_context.device->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &sizes);
	ComPtr<ID3D12Resource> scratch;
	if (!CreateBuffer(out,
	                  sizes.ResultDataMaxSizeInBytes,
	                  Heap::Default,
	                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
	                  D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)
	    || !CreateBuffer(scratch,
	                     sizes.ScratchDataSizeInBytes,
	                     Heap::Default,
	                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
	                     D3D12_RESOURCE_STATE_COMMON))
	{
		return false;
	}
	D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
	build.Inputs = inputs;
	build.DestAccelerationStructureData = out->GetGPUVirtualAddress();
	build.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
	return Submit(
		[&](ID3D12GraphicsCommandList4* commands)
		{
			D3D12_RESOURCE_BARRIER to = Transition(scratch.Get(),
			                                       D3D12_RESOURCE_STATE_COMMON,
			                                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			commands->ResourceBarrier(1, &to);
			commands->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
			D3D12_RESOURCE_BARRIER done = UavBarrier();
			commands->ResourceBarrier(1, &done);
		});
}

void Dx12PathTracer::SetScene(const cr::Scene& scene)
{
	m_scene.Build(scene);
	m_view = {}; // restart accumulation
	m_sceneReady = false;

	// Triangle edges in the order of PtScene::triangles, which is the primitive order of the BLAS.
	std::vector<cr::BvhTriangle> edges(m_scene.bvh.TriangleCount());
	for (const cr::BvhTriangle& tri : m_scene.bvh.Triangles())
	{
		edges[tri.id] = tri;
	}
	std::vector<glm::vec3> positions;
	positions.reserve(edges.size() * 3);
	for (const cr::BvhTriangle& tri : edges)
	{
		positions.insert(positions.end(), {tri.v0, tri.v0 + tri.edge1, tri.v0 + tri.edge2});
	}

	std::vector<GpuMaterial> materials;
	for (const cr::PtMaterial& m : m_scene.materials)
	{
		materials.push_back({m.diffuse,
		                     m.specular,
		                     m.emissive,
		                     m.shininess,
		                     m.diffuseProbability,
		                     m.diffuseTexture,
		                     m.opacity,
		                     m.blend ? 1 : 0,
		                     m.transmission,
		                     m.ior,
		                     m.tint});
	}

	std::vector<GpuImage> images;
	std::vector<uint32_t> texels;
	for (const cr::PtTexture& t : m_scene.textures)
	{
		images.push_back({t.width, t.height, uint32_t(texels.size())});
		const size_t count = size_t(t.width) * t.height;
		texels.resize(texels.size() + count);
		if (count)
		{
			std::memcpy(texels.data() + texels.size() - count, t.rgba, count * 4);
		}
	}

	auto upload = [&](Slot slot, const auto& data)
	{ return UploadBuffer(m_buffers[slot], data.data(), data.size() * sizeof(data[0])); };
	if (!upload(kTriangles, m_scene.triangles) || !upload(kEdges, edges)
	    || !upload(kMaterials, materials) || !upload(kImages, images) || !upload(kTexels, texels)
	    || !upload(kSrgb, m_scene.srgbToLinear) || !upload(kEnvironment, scene.environment.texels)
	    || !upload(kEnvironmentCdf, m_scene.environmentCdf))
	{
		return;
	}

	// --- Acceleration structures: one BLAS with every world-space triangle, one instance of it ---
	ComPtr<ID3D12Resource> vertices, instances;
	if (!UploadBuffer(vertices, positions.data(), positions.size() * sizeof(glm::vec3)))
	{
		return;
	}
	D3D12_RAYTRACING_GEOMETRY_DESC geometry{};
	geometry.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
	geometry.Flags
	    = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE; // transparency is handled by the integrator
	geometry.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
	geometry.Triangles.VertexCount = UINT(positions.size());
	geometry.Triangles.VertexBuffer = {vertices->GetGPUVirtualAddress(), sizeof(glm::vec3)};
	D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
	inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
	inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
	inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
	inputs.NumDescs = 1;
	inputs.pGeometryDescs = &geometry;
	if (!BuildAccel(m_blas, inputs))
	{
		return;
	}

	D3D12_RAYTRACING_INSTANCE_DESC instance{};
	instance.Transform[0][0] = instance.Transform[1][1] = instance.Transform[2][2] = 1.0f;
	instance.InstanceMask = 0xff;
	instance.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
	instance.AccelerationStructure = m_blas->GetGPUVirtualAddress();
	if (!UploadBuffer(instances, &instance, sizeof(instance)))
	{
		return;
	}
	inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
	inputs.InstanceDescs = instances->GetGPUVirtualAddress();
	if (!BuildAccel(m_tlas, inputs))
	{
		return;
	}
	m_sceneReady = true;
}

void Dx12PathTracer::Render(const cr::Camera& camera)
{
	glm::ivec2 size = m_window.GetFramebufferSize();
	if (!m_sceneReady || size.x <= 0 || size.y <= 0)
	{
		return;
	}

	cr::PtView view;
	view.position = camera.position;
	camera.RayBasis(view.forward, view.right, view.up);
	view.width = size.x;
	view.height = size.y;
	const size_t pixelCount = size_t(size.x) * size.y;
	const bool restart = !(view == m_view); // camera moved or window resized
	if (restart)
	{
		m_view = {};
		const D3D12_RESOURCE_FLAGS uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		if (!CreateBuffer(m_accum, pixelCount * sizeof(glm::vec3), Heap::Default, uav)
		    || !CreateBuffer(m_pixels, pixelCount * sizeof(uint32_t), Heap::Default, uav)
		    || !CreateBuffer(m_readback, pixelCount * sizeof(uint32_t), Heap::Readback)
		    || !Submit(
				[&](ID3D12GraphicsCommandList4* commands)
				{
					const D3D12_RESOURCE_BARRIER to[]
			            = {Transition(m_accum.Get(),
			                          D3D12_RESOURCE_STATE_COMMON,
			                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
			               Transition(m_pixels.Get(),
			                          D3D12_RESOURCE_STATE_COMMON,
			                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
					commands->ResourceBarrier(2, to);
				}))
		{
			return;
		}
		m_view = view;
		m_framebuffer.width = size.x;
		m_framebuffer.height = size.y;
		m_framebuffer.pixels.assign(pixelCount, 0xff000000u);
		m_sampleCount = 0;
		m_totalMs = 0.0;
	}

	auto start = std::chrono::steady_clock::now();
	std::vector<GpuLight> lights; // re-uploaded every frame: lights may change
	for (const cr::Light& l : m_scene.scene->lights)
	{
		lights.push_back({l.type == cr::LightType::Directional ? 0 : 1,
		                  l.color,
		                  l.intensity,
		                  l.position,
		                  l.direction,
		                  l.range,
		                  l.castShadows ? 1 : 0});
	}
	const UINT64 lightBytes = lights.size() * sizeof(GpuLight);
	ComPtr<ID3D12Resource>& lightBuffer = m_buffers[kLights];
	if (!lightBuffer || m_lightCapacity < lightBytes)
	{
		if (!CreateBuffer(lightBuffer, lightBytes, Heap::Upload))
		{
			return;
		}
		m_lightCapacity = lightBuffer->GetDesc().Width;
	}
	if (lightBytes)
	{
		void* mapped = nullptr;
		if (!Check(lightBuffer->Map(0, nullptr, &mapped), "Map"))
		{
			return;
		}
		std::memcpy(mapped, lights.data(), lightBytes);
		lightBuffer->Unmap(0, nullptr);
	}

	const PushConstants push{m_view.position,
	                         m_view.width,
	                         m_view.forward,
	                         m_view.height,
	                         m_view.right,
	                         m_sampleCount,
	                         m_view.up,
	                         uint32_t(lights.size()),
	                         m_scene.background,
	                         m_scene.epsilon,
	                         m_scene.hasTranslucent ? 1 : 0,
	                         m_scene.scene->environment.IsValid() ? m_scene.scene->environment.size
	                                                              : 0,
	                         m_scene.scene->exposure,
	                         m_scene.HostView().environmentRes};
	const bool ok = Submit(
		[&](ID3D12GraphicsCommandList4* commands)
		{
			commands->SetComputeRootSignature(m_rootSignature.Get());
			commands->SetPipelineState1(m_pipeline.Get());
			commands->SetComputeRoot32BitConstants(0, kRootConstants, &push, 0);
			commands->SetComputeRootShaderResourceView(1, m_tlas->GetGPUVirtualAddress());
			for (UINT i = 0; i < kSlotCount; ++i)
			{
				commands->SetComputeRootShaderResourceView(kFirstSrvParam + i,
				                                           m_buffers[i]->GetGPUVirtualAddress());
			}
			commands->SetComputeRootUnorderedAccessView(kAccumParam,
			                                            m_accum->GetGPUVirtualAddress());
			commands->SetComputeRootUnorderedAccessView(kPixelsParam,
			                                            m_pixels->GetGPUVirtualAddress());

			const D3D12_GPU_VIRTUAL_ADDRESS table = m_shaderTable->GetGPUVirtualAddress();
			D3D12_DISPATCH_RAYS_DESC dispatch{};
			dispatch.RayGenerationShaderRecord = {table, kRecordSize};
			dispatch.MissShaderTable = {table + kTableAlignment, kRecordSize, kRecordSize};
			dispatch.HitGroupTable = {table + 2 * kTableAlignment, kRecordSize, kRecordSize};
			dispatch.Width = UINT(m_view.width);
			dispatch.Height = UINT(m_view.height);
			dispatch.Depth = 1;
			commands->DispatchRays(&dispatch);

			D3D12_RESOURCE_BARRIER toCopy = Transition(m_pixels.Get(),
			                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
			                                           D3D12_RESOURCE_STATE_COPY_SOURCE);
			commands->ResourceBarrier(1, &toCopy);
			commands->CopyBufferRegion(m_readback.Get(),
			                           0,
			                           m_pixels.Get(),
			                           0,
			                           pixelCount * sizeof(uint32_t));
			D3D12_RESOURCE_BARRIER toUav = Transition(m_pixels.Get(),
			                                          D3D12_RESOURCE_STATE_COPY_SOURCE,
			                                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			commands->ResourceBarrier(1, &toUav);
		});
	if (!ok)
	{
		return;
	}
	const D3D12_RANGE range{0, pixelCount * sizeof(uint32_t)};
	void* mapped = nullptr;
	if (!Check(m_readback->Map(0, &range, &mapped), "Map"))
	{
		return;
	}
	std::memcpy(m_framebuffer.pixels.data(), mapped, pixelCount * sizeof(uint32_t));
	m_readback->Unmap(0, nullptr);
	++m_sampleCount;

	m_totalMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
	                 .count();
}

std::string Dx12PathTracer::Status() const
{
	if (m_sampleCount == 0)
	{
		return {};
	}
	return std::format("{} spp - {:.2f} ms/spp", m_sampleCount, m_totalMs / m_sampleCount);
}
