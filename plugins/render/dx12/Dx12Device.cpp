// Direct3D 12 render kernel ("--render dx12").
//
// Same shader path and conventions as the Direct3D 11 kernel (see Dx11Device.cpp): GLSL -> SPIR-V ->
// HLSL (SPIRV-Cross) -> FXC, here as shader model 5.1. Offscreen targets keep GL's bottom-up rows
// through a second vertex shader variant with flipped clip y; the back buffer is linear UNORM.
//
// The device is immediate-mode on top of one command list per frame in flight (2):
//   - buffer and texture updates are recorded in order with the draws (copies from an upload ring), so
//     "UpdateBuffer, Draw" behaves as in GL;
//   - resource states are tracked per resource and transitions are recorded when a resource is used;
//   - one root signature: root CBVs b0-b7, one table of 8 SRVs (t0-t7), one table of 8 samplers (s0-s7).
//     SRVs are copied into a per-frame ring of shader-visible descriptors when the bound set changes;
//     sampler sets are cached in a persistent heap;
//   - pipeline state objects are created at the first draw for each set of target formats.

#include "HlslTranslator.h"

#include <cr/HandlePool.h>
#include <cr/Log.h>
#include <cr/Plugin.h>
#include <cr/RenderDevice.h>
#include <cr/Types.h>
#include <cr/base/Algorithm.h>
#include <cr/base/Containers.h>
#include <cr/base/Math.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>

#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

namespace
{

using namespace cr;
using Microsoft::WRL::ComPtr;

constexpr UINT kFRAMES = 2;
constexpr UINT kSRV_TABLE = kUNIFORM_SLOTS; // root parameters after the uniform buffers' CBVs
constexpr UINT kSAMPLER_TABLE = kUNIFORM_SLOTS + 1;
constexpr UINT kRING_SETS = 8192;                 // SRV sets per frame
constexpr UINT kSAMPLER_HEAP_SIZE = 2048;         // D3D12 maximum for a shader-visible sampler heap
constexpr UINT64 kUPLOAD_RING_SIZE = 32ull << 20; // per frame; bigger requests get their own buffer
constexpr UINT kRTV_CAPACITY = 256;
constexpr UINT kDSV_CAPACITY = 64;
constexpr UINT kSRV_CAPACITY = 4096;
constexpr D3D12_RESOURCE_STATES kSRV_STATE = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

template<typename T>
T AlignUp(T inValue, T inAlignment)
{
	return (inValue + inAlignment - 1) / inAlignment * inAlignment;
}

cr::String Narrow(const wchar_t* inText)
{
	const i32 size = WideCharToMultiByte(CP_UTF8, 0, inText, -1, nullptr, 0, nullptr, nullptr);
	cr::String out(size > 1 ? usize(size - 1) : 0, '\0');
	if (size > 1)
	{
		WideCharToMultiByte(CP_UTF8, 0, inText, -1, out.data(), size, nullptr, nullptr);
	}
	return out;
}

void SetName(ID3D12Object* inObject, const cr::String& inName)
{
	if (!inObject || inName.empty())
	{
		return;
	}
	const i32 size = MultiByteToWideChar(CP_UTF8, 0, inName.c_str(), -1, nullptr, 0);
	cr::WString wide(size > 1 ? usize(size - 1) : 0, L'\0');
	if (size > 1)
	{
		MultiByteToWideChar(CP_UTF8, 0, inName.c_str(), -1, wide.data(), size);
	}
	inObject->SetName(wide.c_str());
}

struct FormatInfo
{
	DXGI_FORMAT Storage; // resource format (typeless for depth)
	DXGI_FORMAT View;    // shader resource / render target view
	DXGI_FORMAT Dsv;
	UINT Bytes; // per texel
};

FormatInfo GetFormat(PixelFormat inF)
{
	switch (inF)
	{
	case PixelFormat::eR8:
		return {DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_UNKNOWN, 1};
	case PixelFormat::eR_G8:
		return {DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_UNKNOWN, 2};
	case PixelFormat::eRGB_A8:
		return {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, 4};
	case PixelFormat::eRGB_A8_S_RGB:
		return {DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_UNKNOWN, 4};
	case PixelFormat::eR16_F:
		return {DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_UNKNOWN, 2};
	case PixelFormat::eR_G16_F:
		return {DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_UNKNOWN, 4};
	case PixelFormat::eRGB_A16_F:
		return {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, 8};
	case PixelFormat::eR32_F:
		return {DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_UNKNOWN, 4};
	case PixelFormat::eR_G32_F:
		return {DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_UNKNOWN, 8};
	case PixelFormat::eRGB_A32_F:
		return {DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN, 16};
	case PixelFormat::eR32_UI:
		return {DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_UNKNOWN, 4};
	case PixelFormat::eDEPTH32_F:
		return {DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_D32_FLOAT, 4};
	case PixelFormat::eDEPTH24_STENCIL8:
		return {DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R24_UNORM_X8_TYPELESS, DXGI_FORMAT_D24_UNORM_S8_UINT, 4};
	default:
		return {DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, 0};
	}
}

D3D12_COMPARISON_FUNC ToD3D(CompareOp inOp)
{
	switch (inOp)
	{
	case CompareOp::eNEVER:
		return D3D12_COMPARISON_FUNC_NEVER;
	case CompareOp::eLESS:
		return D3D12_COMPARISON_FUNC_LESS;
	case CompareOp::eLESS_EQUAL:
		return D3D12_COMPARISON_FUNC_LESS_EQUAL;
	case CompareOp::eEQUAL:
		return D3D12_COMPARISON_FUNC_EQUAL;
	case CompareOp::eGREATER_EQUAL:
		return D3D12_COMPARISON_FUNC_GREATER_EQUAL;
	case CompareOp::eGREATER:
		return D3D12_COMPARISON_FUNC_GREATER;
	case CompareOp::eNOT_EQUAL:
		return D3D12_COMPARISON_FUNC_NOT_EQUAL;
	case CompareOp::eALWAYS:
		return D3D12_COMPARISON_FUNC_ALWAYS;
	}
	return D3D12_COMPARISON_FUNC_ALWAYS;
}

D3D12_TEXTURE_ADDRESS_MODE ToD3D(AddressMode inMode)
{
	switch (inMode)
	{
	case AddressMode::eREPEAT:
		return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
	case AddressMode::eCLAMP_TO_EDGE:
		return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
	case AddressMode::eCLAMP_TO_BORDER:
		return D3D12_TEXTURE_ADDRESS_MODE_BORDER;
	case AddressMode::eMIRRORED_REPEAT:
		return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
	}
	return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
}

DXGI_FORMAT ToD3D(VertexFormat inF)
{
	switch (inF)
	{
	case VertexFormat::eFLOAT:
		return DXGI_FORMAT_R32_FLOAT;
	case VertexFormat::eFLOAT2:
		return DXGI_FORMAT_R32G32_FLOAT;
	case VertexFormat::eFLOAT3:
		return DXGI_FORMAT_R32G32B32_FLOAT;
	case VertexFormat::eFLOAT4:
		return DXGI_FORMAT_R32G32B32A32_FLOAT;
	}
	return DXGI_FORMAT_R32G32B32_FLOAT;
}

// --- Resources ---------------------------------------------------------------------------------

struct Dx12Buffer
{
	ComPtr<ID3D12Resource> Resource;
	BufferType Type = BufferType::eVERTEX;
	UINT64 Size = 0; // allocated (constant buffers: multiple of 256)
	D3D12_RESOURCE_STATES UseState = D3D12_RESOURCE_STATE_COMMON;
};

struct Dx12Texture
{
	ComPtr<ID3D12Resource> Resource;
	TextureDesc Desc;
	i32 MipLevels = 1;
	i32 Layers = 1;
	D3D12_RESOURCE_STATES State = D3D12_RESOURCE_STATE_COMMON;
	UINT Srv = UINT(-1); // slot in the CPU descriptor heap
	bool CanMips = false;
};

struct Dx12Sampler
{
	D3D12_SAMPLER_DESC Desc{};
};

struct ShaderData
{
	cr::String VertexGlsl, FragmentGlsl, Name;
	cr::StaticArray<ComPtr<ID3DBlob>, 2> Vs; // [flipped y], the second one compiled on first use
	ComPtr<ID3DBlob> Ps;
};

struct Dx12Shader
{
	cr::SharedPtr<ShaderData> Data;
};

struct PsoKey
{
	bool Flipped;
	DXGI_FORMAT Color;
	DXGI_FORMAT Depth;
	auto operator<=>(const PsoKey&) const = default;
};

struct Dx12Pipeline
{
	PipelineDesc Desc;
	cr::SharedPtr<ShaderData> Shader;
	cr::Array<D3D12_INPUT_ELEMENT_DESC> Elements;
	cr::SharedPtr<cr::Map<PsoKey, ComPtr<ID3D12PipelineState>>> States;
};

struct Dx12Framebuffer
{
	cr::Array<UINT> Rtv; // slots of the CPU RTV heap
	cr::Array<TextureHandle> Colors;
	UINT Dsv = UINT(-1);
	TextureHandle Depth;
	i32 Width = 0, Height = 0;
};

// Free-list allocator of CPU-only descriptors.
class DescriptorHeap
{
public:
	bool Init(ID3D12Device* inDevice, D3D12_DESCRIPTOR_HEAP_TYPE inType, UINT inCapacity)
	{
		D3D12_DESCRIPTOR_HEAP_DESC d{};
		d.Type = inType;
		d.NumDescriptors = inCapacity;
		if (FAILED(inDevice->CreateDescriptorHeap(&d, IID_PPV_ARGS(&Heap))))
		{
			return false;
		}
		Increment = inDevice->GetDescriptorHandleIncrementSize(inType);
		Capacity = inCapacity;
		return true;
	}
	UINT Allocate()
	{
		if (!FreeList.empty())
		{
			const UINT i = FreeList.back();
			FreeList.pop_back();
			return i;
		}
		return Next < Capacity ? Next++ : UINT(-1);
	}
	void Free(UINT inIndex)
	{
		if (inIndex != UINT(-1))
		{
			FreeList.push_back(inIndex);
		}
	}
	D3D12_CPU_DESCRIPTOR_HANDLE Cpu(UINT inIndex) const
	{
		D3D12_CPU_DESCRIPTOR_HANDLE h = Heap->GetCPUDescriptorHandleForHeapStart();
		h.ptr += SIZE_T(inIndex) * Increment;
		return h;
	}
	void Reset()
	{
		Heap.Reset();
		FreeList.clear();
		Next = 0;
	}

private:
	ComPtr<ID3D12DescriptorHeap> Heap;
	UINT Increment = 0, Capacity = 0, Next = 0;
	cr::Array<UINT> FreeList;
};

// Shader code for mip generation: a fullscreen triangle that samples the previous mip.
const char* KMipShader = R"(
Texture2D src : register(t0);
SamplerState smp : register(s0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut VSMain(uint id : SV_VertexID)
{
    VSOut o;
    float2 p = float2((id << 1) & 2, id & 2);
    o.uv = p;
    o.pos = float4(p * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float4 PSMain(VSOut i) : SV_Target { return src.SampleLevel(smp, i.uv, 0); }
)";

struct FrameData
{
	ComPtr<ID3D12CommandAllocator> Allocator;
	UINT64 Fence = 0;
	ComPtr<ID3D12Resource> UploadRing;
	u8* UploadMapped = nullptr;
	UINT64 UploadOffset = 0;
	UINT RingBase = 0; // first SRV set of this frame's ring segment
	UINT RingUsed = 0;
	cr::Array<ComPtr<ID3D12Object>> Deferred; // released once the GPU is done with the frame
	bool Timed = false;                       // this frame resolved its pair of timestamps
};

class Dx12Device final : public IRenderDevice
{
public:
	~Dx12Device() override { Shutdown(); }

	GraphicsApi RequiredApi() const override { return GraphicsApi::eDIRECT3_D; }

	bool Init(IWindow& inWindow, const DeviceOptions& inOptions) override
	{
		Window = &inWindow;
		Debug = inOptions.Debug;
		Vsync = inOptions.Vsync;
		Hwnd = static_cast<HWND>(inWindow.GetNativeWindowHandle());
		if (!Hwnd)
		{
			LogError("Direct3D 12: the window plugin gives no native window handle");
			return false;
		}
		if (!CreateDevice(inOptions.GpuIndex) || !CreateObjects() || !CreateSwapChain())
		{
			return false;
		}
		CapsInfo.ApiName = "Direct3D 12";
		CapsInfo.Rasterization = true;
		CreateTimer();
		CapsInfo.ComputeShaders = false;
		CapsInfo.MaxTextureSize = 16384;
		LogInfo("Direct3D 12 device: {}", CapsInfo.DeviceName);
		BeginCommandList();
		return true;
	}

	void Shutdown() override
	{
		if (!Device)
		{
			return;
		}
		if (Queue)
		{
			WaitIdle();
		}
		ReportDebugMessages();
		for (FrameData& f : Frames)
		{
			f.Deferred.clear();
		}
		Buffers.Clear();
		Textures.Clear();
		Samplers.Clear();
		Shaders.Clear();
		Pipelines.Clear();
		Framebuffers.Clear();
		MipPso.clear();
		DummyConstants.Reset();
		RootSignature.Reset();
		MipRootSignature.Reset();
		RingHeap.Reset();
		SamplerHeap.Reset();
		RtvHeap.Reset();
		DsvHeap.Reset();
		SrvHeap.Reset();
		for (auto& b : BackBuffers)
		{
			b.Reset();
		}
		BackDepth.Reset();
		SwapChain.Reset();
		TimerHeap.Reset();
		TimerReadback.Reset();
		List.Reset();
		Queue.Reset();
		InfoQueue.Reset();
		Device.Reset();
		Factory.Reset();
		if (FenceEvent)
		{
			CloseHandle(FenceEvent);
			FenceEvent = nullptr;
		}
	}

	const DeviceCaps& Caps() const override { return CapsInfo; }
	cr::String ShaderLanguage() const override { return "glsl"; }

	// --- Resources ---

	BufferHandle CreateBuffer(const BufferDesc& inDesc) override
	{
		if (inDesc.Type == BufferType::eSTORAGE)
		{
			LogError("Direct3D 12 kernel: storage buffers are not supported");
			return {};
		}
		Dx12Buffer b;
		b.Type = inDesc.Type;
		b.Size = inDesc.Type == BufferType::eUNIFORM ? AlignUp<UINT64>(cr::Max<usize>(inDesc.Size, 1), 256)
		                                             : cr::Max<UINT64>(AlignUp<UINT64>(inDesc.Size, 4), 4);
		b.UseState = inDesc.Type == BufferType::eINDEX ? D3D12_RESOURCE_STATE_INDEX_BUFFER : D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
		// Buffers always start in COMMON; the state the draws read them in is set right away.
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_DEFAULT), BufferResourceDesc(b.Size), D3D12_RESOURCE_STATE_COMMON, nullptr, b.Resource))
		{
			LogError("Direct3D 12: CreateBuffer '{}' failed", inDesc.DebugName);
			return {};
		}
		SetName(b.Resource.Get(), inDesc.DebugName);
		ResourceBarrier(b.Resource.Get(), D3D12_RESOURCE_STATE_COMMON, b.UseState);
		const BufferHandle handle{Buffers.Add(b)};
		if (inDesc.Data)
		{
			UpdateBuffer(handle, inDesc.Data, inDesc.Size, 0);
		}
		return handle;
	}

	void UpdateBuffer(BufferHandle inHandle, const void* inData, usize inSize, usize inOffset) override
	{
		Dx12Buffer* b = Buffers.Get(inHandle.Id);
		if (!b || !inData || inSize == 0 || inOffset + inSize > b->Size)
		{
			return;
		}
		ComPtr<ID3D12Resource> upload;
		UINT64 uploadOffset = 0;
		u8* mapped = AllocateUpload(inSize, 16, upload, uploadOffset);
		if (!mapped)
		{
			return;
		}
		cr::MemCopy(mapped, inData, inSize);
		ResourceBarrier(b->Resource.Get(), b->UseState, D3D12_RESOURCE_STATE_COPY_DEST);
		List->CopyBufferRegion(b->Resource.Get(), inOffset, upload.Get(), uploadOffset, inSize);
		ResourceBarrier(b->Resource.Get(), D3D12_RESOURCE_STATE_COPY_DEST, b->UseState);
	}

	void DestroyBuffer(BufferHandle inHandle) override
	{
		if (Dx12Buffer* b = Buffers.Get(inHandle.Id))
		{
			Defer(b->Resource);
			Buffers.Remove(inHandle.Id);
		}
	}

	TextureHandle CreateTexture(const TextureDesc& inDesc) override
	{
		const FormatInfo f = GetFormat(inDesc.Format);
		if (f.Storage == DXGI_FORMAT_UNKNOWN)
		{
			LogError("Direct3D 12: unsupported texture format for '{}'", inDesc.DebugName);
			return {};
		}
		if (HasUsage(inDesc.Usage, TextureUsage::eSTORAGE))
		{
			LogError("Direct3D 12 kernel: storage images are not supported");
			return {};
		}
		Dx12Texture t;
		t.Desc = inDesc;
		const bool depth = IsDepthFormat(inDesc.Format);
		t.Layers = inDesc.Type == TextureType::eCUBE ? 6 : cr::Max(inDesc.Layers, 1);
		t.MipLevels = inDesc.MipLevels > 0 ? inDesc.MipLevels : i32(cr::BitWidth(u32(cr::Max(inDesc.Width, inDesc.Height))));
		t.Desc.MipLevels = t.MipLevels;

		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = UINT64(inDesc.Width);
		d.Height = UINT(inDesc.Height);
		d.DepthOrArraySize = UINT16(inDesc.Type == TextureType::eTEX2_D ? 1 : t.Layers);
		d.MipLevels = UINT16(t.MipLevels);
		d.Format = f.Storage;
		d.SampleDesc = {1, 0};
		d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
		if (HasUsage(inDesc.Usage, TextureUsage::eRENDER_TARGET))
		{
			d.Flags |= depth ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
		}
		if (!depth && t.MipLevels > 1 && inDesc.Type == TextureType::eTEX2_D && (HasUsage(inDesc.Usage, TextureUsage::eSAMPLED)))
		{
			d.Flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET; // GenerateMips renders into the mips
			t.CanMips = true;
		}
		D3D12_CLEAR_VALUE clear{};
		const D3D12_CLEAR_VALUE* clearPtr = nullptr;
		if (HasUsage(inDesc.Usage, TextureUsage::eRENDER_TARGET))
		{
			clear.Format = depth ? f.Dsv : f.View;
			if (depth)
			{
				clear.DepthStencil = {1.0f, 0};
			}
			clearPtr = &clear;
		}
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_DEFAULT), d, D3D12_RESOURCE_STATE_COMMON, clearPtr, t.Resource))
		{
			LogError("Direct3D 12: CreateTexture '{}' failed", inDesc.DebugName);
			return {};
		}
		SetName(t.Resource.Get(), inDesc.DebugName);

		if (HasUsage(inDesc.Usage, TextureUsage::eSAMPLED))
		{
			t.Srv = SrvHeap.Allocate();
			if (t.Srv == UINT(-1))
			{
				LogError("Direct3D 12: out of texture descriptors");
				return {};
			}
			CreateSrv(t, 0, t.MipLevels, SrvHeap.Cpu(t.Srv));
		}
		const TextureHandle handle{Textures.Add(t)};
		if (inDesc.Data)
		{
			UpdateTexture(handle, inDesc.Data, 0, 0);
		}
		return handle;
	}

	void UpdateTexture(TextureHandle inHandle, const void* inData, i32 inMip, i32 inLayer) override
	{
		Dx12Texture* t = Textures.Get(inHandle.Id);
		if (!t || !inData || inMip < 0 || inMip >= t->MipLevels || inLayer < 0 || inLayer >= (t->Desc.Type == TextureType::eTEX2_D ? 1 : t->Layers))
		{
			return;
		}
		const FormatInfo f = GetFormat(t->Desc.Format);
		const UINT subresource = UINT(inMip + inLayer * t->MipLevels);
		const D3D12_RESOURCE_DESC rd = t->Resource->GetDesc();
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
		UINT rows = 0;
		UINT64 rowSize = 0, total = 0;
		Device->GetCopyableFootprints(&rd, subresource, 1, 0, &footprint, &rows, &rowSize, &total);

		ComPtr<ID3D12Resource> upload;
		UINT64 uploadOffset = 0;
		u8* mapped = AllocateUpload(total, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, upload, uploadOffset);
		if (!mapped)
		{
			return;
		}
		const UINT width = UINT(cr::Max(t->Desc.Width >> inMip, 1));
		const usize srcPitch = usize(width) * f.Bytes;
		for (UINT y = 0; y < rows; ++y)
		{
			cr::MemCopy(mapped + usize(y) * footprint.Footprint.RowPitch, static_cast<const u8*>(inData) + usize(y) * srcPitch, srcPitch);
		}
		footprint.Offset = uploadOffset;
		ResourceBarrier(t->Resource.Get(), t->State, D3D12_RESOURCE_STATE_COPY_DEST);
		t->State = D3D12_RESOURCE_STATE_COPY_DEST;
		D3D12_TEXTURE_COPY_LOCATION dst{};
		dst.pResource = t->Resource.Get();
		dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		dst.SubresourceIndex = subresource;
		D3D12_TEXTURE_COPY_LOCATION src{};
		src.pResource = upload.Get();
		src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		src.PlacedFootprint = footprint;
		List->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
	}

	void GenerateMips(TextureHandle inHandle) override
	{
		Dx12Texture* t = Textures.Get(inHandle.Id);
		if (!t || !t->CanMips)
		{
			return;
		}
		const FormatInfo f = GetFormat(t->Desc.Format);
		ID3D12PipelineState* pso = MipPipeline(f.View);
		if (!pso)
		{
			return;
		}
		Transition(*t, kSRV_STATE);
		const UINT mips = UINT(t->MipLevels);
		const D3D12_VIEWPORT savedViewport = CurViewport;
		const D3D12_RECT savedScissor = Scissor;
		List->SetGraphicsRootSignature(MipRootSignature.Get());
		List->SetPipelineState(pso);
		List->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		for (UINT mip = 1; mip < mips; ++mip)
		{
			const UINT w = UINT(cr::Max(t->Desc.Width >> mip, 1));
			const UINT h = UINT(cr::Max(t->Desc.Height >> mip, 1));
			ResourceBarrierSub(t->Resource.Get(), mip, kSRV_STATE, D3D12_RESOURCE_STATE_RENDER_TARGET);

			const UINT rtv = RtvHeap.Allocate();
			D3D12_RENDER_TARGET_VIEW_DESC rv{};
			rv.Format = f.View;
			rv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
			rv.Texture2D.MipSlice = mip;
			Device->CreateRenderTargetView(t->Resource.Get(), &rv, RtvHeap.Cpu(rtv));

			D3D12_CPU_DESCRIPTOR_HANDLE srvCpu;
			D3D12_GPU_DESCRIPTOR_HANDLE srvGpu;
			AllocateRingSet(srvCpu, srvGpu);
			D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
			sv.Format = f.View;
			sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			sv.Texture2D.MostDetailedMip = mip - 1;
			sv.Texture2D.MipLevels = 1;
			Device->CreateShaderResourceView(t->Resource.Get(), &sv, srvCpu);

			D3D12_CPU_DESCRIPTOR_HANDLE rtvCpu = RtvHeap.Cpu(rtv);
			List->OMSetRenderTargets(1, &rtvCpu, FALSE, nullptr);
			D3D12_VIEWPORT vp{0, 0, f32(w), f32(h), 0, 1};
			D3D12_RECT sc{0, 0, LONG(w), LONG(h)};
			List->RSSetViewports(1, &vp);
			List->RSSetScissorRects(1, &sc);
			List->SetGraphicsRootDescriptorTable(0, srvGpu);
			List->DrawInstanced(3, 1, 0, 0);
			ResourceBarrierSub(t->Resource.Get(), mip, D3D12_RESOURCE_STATE_RENDER_TARGET, kSRV_STATE);
			RtvHeap.Free(rtv);
		}
		t->State = kSRV_STATE;
		// Back to the state the draws expect.
		List->SetGraphicsRootSignature(RootSignature.Get());
		CurViewport = savedViewport;
		Scissor = savedScissor;
		CurrentPso = nullptr;
		StateDirty = true;
	}

	void DestroyTexture(TextureHandle inHandle) override
	{
		if (Dx12Texture* t = Textures.Get(inHandle.Id))
		{
			SrvHeap.Free(t->Srv);
			Defer(t->Resource);
			Textures.Remove(inHandle.Id);
		}
	}

	SamplerHandle CreateSampler(const SamplerDesc& inDesc) override
	{
		const bool linearMin = inDesc.MinFilter == Filter::eLINEAR;
		const bool linearMag = inDesc.MagFilter == Filter::eLINEAR;
		const bool linearMip = linearMin && inDesc.Mipmaps;
		const bool aniso = inDesc.MaxAnisotropy > 1.0f && linearMin && linearMag;
		UINT filter = aniso ? 0x55u : (linearMin ? 0x10u : 0u) | (linearMag ? 0x04u : 0u) | (linearMip ? 0x01u : 0u);
		if (inDesc.Compare)
		{
			filter |= 0x80u;
		}
		Dx12Sampler s;
		D3D12_SAMPLER_DESC& d = s.Desc;
		d.Filter = D3D12_FILTER(filter);
		d.AddressU = d.AddressV = d.AddressW = ToD3D(inDesc.Address);
		d.MaxAnisotropy = aniso ? UINT(cr::Clamp(inDesc.MaxAnisotropy, 1.0f, 16.0f)) : 1;
		d.ComparisonFunc = inDesc.Compare ? ToD3D(inDesc.CompareFunc) : D3D12_COMPARISON_FUNC_NEVER;
		for (i32 i = 0; i < 4; ++i)
		{
			d.BorderColor[i] = inDesc.BorderColor[i];
		}
		d.MinLOD = 0.0f;
		d.MaxLOD = inDesc.Mipmaps ? D3D12_FLOAT32_MAX : 0.0f;
		return SamplerHandle{Samplers.Add(s)};
	}

	void DestroySampler(SamplerHandle inHandle) override
	{
		// Cached descriptor sets that contain it must not be found again (the id can be reused).
		for (auto it = SamplerSets.begin(); it != SamplerSets.end();)
		{
			if (cr::Find(it->first.begin(), it->first.end(), inHandle.Id) != it->first.end())
			{
				it = SamplerSets.erase(it);
			}
			else
			{
				++it;
			}
		}
		Samplers.Remove(inHandle.Id);
	}

	ShaderHandle CreateShader(const ShaderDesc& inDesc) override
	{
		if (!inDesc.Compute.empty())
		{
			LogError("Direct3D 12 kernel: compute shaders are not supported ('{}')", inDesc.DebugName);
			return {};
		}
		auto data = cr::MakeShared<ShaderData>();
		data->VertexGlsl = inDesc.Vertex;
		data->FragmentGlsl = inDesc.Fragment;
		data->Name = inDesc.DebugName;
		data->Vs[0] = CompileStage(*data, ShaderStage::eVERTEX, false);
		data->Ps = CompileStage(*data, ShaderStage::eFRAGMENT, false);
		if (!data->Vs[0] || !data->Ps)
		{
			return {};
		}
		return ShaderHandle{Shaders.Add(Dx12Shader{data})};
	}

	void DestroyShader(ShaderHandle inHandle) override { Shaders.Remove(inHandle.Id); }

	PipelineHandle CreatePipeline(const PipelineDesc& inDesc) override
	{
		Dx12Shader* shader = Shaders.Get(inDesc.Shader.Id);
		if (!shader)
		{
			LogError("Direct3D 12: pipeline '{}' without a valid shader", inDesc.DebugName);
			return {};
		}
		Dx12Pipeline p;
		p.Desc = inDesc;
		p.Shader = shader->Data;
		p.States = cr::MakeShared<cr::Map<PsoKey, ComPtr<ID3D12PipelineState>>>();
		for (const VertexAttribute& a : inDesc.VertexInput.Attributes)
		{
			D3D12_INPUT_ELEMENT_DESC e{};
			e.SemanticName = "TEXCOORD";
			e.SemanticIndex = a.Location;
			e.Format = ToD3D(a.Format);
			e.AlignedByteOffset = a.Offset;
			e.InputSlotClass = D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
			p.Elements.push_back(e);
		}
		return PipelineHandle{Pipelines.Add(p)};
	}

	void DestroyPipeline(PipelineHandle inHandle) override
	{
		if (Dx12Pipeline* p = Pipelines.Get(inHandle.Id))
		{
			for (auto& [key, pso] : *p->States)
			{
				Defer(pso);
			}
			Pipelines.Remove(inHandle.Id);
			CurrentPso = nullptr; // the address may be reused
		}
	}

	FramebufferHandle CreateFramebuffer(const FramebufferDesc& inDesc) override
	{
		Dx12Framebuffer fb;
		fb.Colors = inDesc.Colors;
		fb.Depth = inDesc.Depth;
		for (TextureHandle h : inDesc.Colors)
		{
			Dx12Texture* t = Textures.Get(h.Id);
			if (!t)
			{
				return {};
			}
			D3D12_RENDER_TARGET_VIEW_DESC v{};
			v.Format = GetFormat(t->Desc.Format).View;
			if (t->Desc.Type == TextureType::eTEX2_D)
			{
				v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
			}
			else
			{
				v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
				v.Texture2DArray.ArraySize = UINT(t->Layers);
			}
			const UINT slot = RtvHeap.Allocate();
			Device->CreateRenderTargetView(t->Resource.Get(), &v, RtvHeap.Cpu(slot));
			fb.Rtv.push_back(slot);
			fb.Width = t->Desc.Width;
			fb.Height = t->Desc.Height;
		}
		if (Dx12Texture* t = Textures.Get(inDesc.Depth.Id))
		{
			D3D12_DEPTH_STENCIL_VIEW_DESC v{};
			v.Format = GetFormat(t->Desc.Format).Dsv;
			if (t->Desc.Type == TextureType::eTEX2_D)
			{
				v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
			}
			else
			{
				v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
				v.Texture2DArray.FirstArraySlice = inDesc.DepthLayer >= 0 ? UINT(inDesc.DepthLayer) : 0;
				v.Texture2DArray.ArraySize = inDesc.DepthLayer >= 0 ? 1u : UINT(t->Layers);
			}
			fb.Dsv = DsvHeap.Allocate();
			Device->CreateDepthStencilView(t->Resource.Get(), &v, DsvHeap.Cpu(fb.Dsv));
			fb.Width = t->Desc.Width;
			fb.Height = t->Desc.Height;
		}
		return FramebufferHandle{Framebuffers.Add(fb)};
	}

	void DestroyFramebuffer(FramebufferHandle inHandle) override
	{
		if (Dx12Framebuffer* fb = Framebuffers.Get(inHandle.Id))
		{
			for (UINT slot : fb->Rtv)
			{
				RtvHeap.Free(slot);
			}
			DsvHeap.Free(fb->Dsv);
			Framebuffers.Remove(inHandle.Id);
		}
	}

	// --- Frame ---

	void BeginFrame() override
	{
		const cr::Int2 size = Window->GetFramebufferSize();
		if (size.x > 0 && size.y > 0 && size != Size)
		{
			ResizeSwapChain(size);
		}
	}

	void EndFrame() override
	{
		const UINT index = SwapChain->GetCurrentBackBufferIndex();
		ResourceBarrier(BackBuffers[index].Get(), BackState[index], D3D12_RESOURCE_STATE_PRESENT);
		BackState[index] = D3D12_RESOURCE_STATE_PRESENT;
		List->Close();
		ID3D12CommandList* lists[] = {List.Get()};
		Queue->ExecuteCommandLists(1, lists);

		const UINT flags = !Vsync && Tearing ? DXGI_PRESENT_ALLOW_TEARING : 0;
		const HRESULT hr = SwapChain->Present(Vsync ? 1 : 0, flags);
		if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
		{
			LogError("Direct3D 12: device lost (0x{:08x}, reason 0x{:08x})", u32(hr), u32(Device->GetDeviceRemovedReason()));
		}
		Frames[Frame].Fence = ++FenceValue;
		Queue->Signal(Fence.Get(), FenceValue);

		Frame = (Frame + 1) % kFRAMES;
		WaitFor(Frames[Frame].Fence);
		RecycleFrame(Frames[Frame]);
		ReadTimer();
		Frames[Frame].Allocator->Reset();
		List->Reset(Frames[Frame].Allocator.Get(), nullptr);
		BeginCommandList();
	}

	cr::Int2 BackbufferSize() const override { return Size; }

	// One pair of timestamps per frame in flight, resolved into a readback buffer.
	void BeginGpuTimer() override
	{
		if (TimerHeap)
		{
			List->EndQuery(TimerHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, Frame * 2);
		}
	}

	void EndGpuTimer() override
	{
		if (TimerHeap)
		{
			List->EndQuery(TimerHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, Frame * 2 + 1);
			List->ResolveQueryData(TimerHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, Frame * 2, 2, TimerReadback.Get(), Frame * 2 * sizeof(u64));
			Frames[Frame].Timed = true;
		}
	}

	f32 GpuTimeMs() const override { return GpuMs; }

	void BeginPass(const PassDesc& inPass) override
	{
		// Textures sampled by earlier passes may be this pass' targets.
		BoundTextures.fill(0);
		BoundSamplers.fill(0);
		TablesDirty = true;

		Dx12Framebuffer* fb = Framebuffers.Get(inPass.Framebuffer.Id);
		Flipped = fb != nullptr;
		cr::StaticArray<D3D12_CPU_DESCRIPTOR_HANDLE, 8> rtvs{};
		UINT rtvCount = 0;
		D3D12_CPU_DESCRIPTOR_HANDLE dsv{};
		bool hasDepth = false;
		i32 width = Size.x, height = Size.y;
		PassColorFormat = DXGI_FORMAT_UNKNOWN;
		PassDepthFormat = DXGI_FORMAT_UNKNOWN;
		if (fb)
		{
			for (usize i = 0; i < fb->Rtv.size() && rtvCount < rtvs.size(); ++i)
			{
				if (Dx12Texture* t = Textures.Get(fb->Colors[i].Id))
				{
					Transition(*t, D3D12_RESOURCE_STATE_RENDER_TARGET);
					if (i == 0)
					{
						PassColorFormat = GetFormat(t->Desc.Format).View;
					}
				}
				rtvs[rtvCount++] = RtvHeap.Cpu(fb->Rtv[i]);
			}
			if (fb->Dsv != UINT(-1))
			{
				if (Dx12Texture* t = Textures.Get(fb->Depth.Id))
				{
					Transition(*t, D3D12_RESOURCE_STATE_DEPTH_WRITE);
					PassDepthFormat = GetFormat(t->Desc.Format).Dsv;
				}
				dsv = DsvHeap.Cpu(fb->Dsv);
				hasDepth = true;
			}
			width = fb->Width;
			height = fb->Height;
		}
		else
		{
			const UINT index = SwapChain->GetCurrentBackBufferIndex();
			ResourceBarrier(BackBuffers[index].Get(), BackState[index], D3D12_RESOURCE_STATE_RENDER_TARGET);
			BackState[index] = D3D12_RESOURCE_STATE_RENDER_TARGET;
			rtvs[rtvCount++] = RtvHeap.Cpu(BackRtv[index]);
			dsv = DsvHeap.Cpu(BackDsv);
			hasDepth = true;
			PassColorFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
			PassDepthFormat = DXGI_FORMAT_D32_FLOAT;
		}
		List->OMSetRenderTargets(rtvCount, rtvs.data(), FALSE, hasDepth ? &dsv : nullptr);
		if (inPass.ClearColor)
		{
			for (UINT i = 0; i < rtvCount; ++i)
			{
				List->ClearRenderTargetView(rtvs[i], &inPass.Color.x, 0, nullptr);
			}
		}
		if (inPass.ClearDepth && hasDepth)
		{
			List->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, inPass.Depth, 0, 0, nullptr);
		}

		const Viewport& vp = inPass.ViewRect;
		const i32 w = vp.Width > 0 ? vp.Width : width;
		const i32 h = vp.Height > 0 ? vp.Height : height;
		CurViewport = {f32(vp.X), f32(fb ? vp.Y : height - (vp.Y + h)), f32(w), f32(h), 0.0f, 1.0f};
		Scissor = {0, 0, LONG(width), LONG(height)};
		List->RSSetViewports(1, &CurViewport);
		List->RSSetScissorRects(1, &Scissor);
		CurrentPso = nullptr;
		PassHeight = height;
	}

	void SetScissor(i32 inX, i32 inY, i32 inWidth, i32 inHeight) override
	{
		const i32 top = Flipped ? inY : PassHeight - (inY + inHeight); // rows as the viewport's
		Scissor = {inX, top, inX + inWidth, top + inHeight};
		List->RSSetScissorRects(1, &Scissor);
	}

	void EndPass() override {}

	// --- Commands ---

	void SetPipeline(PipelineHandle inHandle) override { PipelineId = inHandle.Id; }

	void SetVertexBuffer(BufferHandle inHandle, usize inOffset) override
	{
		VertexBuffer = inHandle.Id;
		VertexOffset = inOffset;
	}

	void SetIndexBuffer(BufferHandle inHandle, IndexType inType, usize inOffset) override
	{
		if (Dx12Buffer* b = Buffers.Get(inHandle.Id))
		{
			D3D12_INDEX_BUFFER_VIEW v{};
			v.BufferLocation = b->Resource->GetGPUVirtualAddress() + inOffset;
			v.SizeInBytes = UINT(b->Size - inOffset);
			v.Format = inType == IndexType::eU_INT16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
			List->IASetIndexBuffer(&v);
		}
	}

	void BindUniformBuffer(u32 inSlot, BufferHandle inHandle, usize inOffset, usize /*size*/) override
	{
		Dx12Buffer* b = Buffers.Get(inHandle.Id);
		if (!b || inSlot >= kUNIFORM_SLOTS)
		{
			return;
		}
		UniformAddress[inSlot] = b->Resource->GetGPUVirtualAddress() + inOffset;
		UniformDirty |= 1u << inSlot;
	}

	void BindStorageBuffer(u32, BufferHandle, usize, usize) override { Unsupported("storage buffers"); }

	void BindTexture(u32 inSlot, TextureHandle inTexture, SamplerHandle inSampler) override
	{
		if (inSlot >= kTEXTURE_SLOTS)
		{
			return;
		}
		BoundTextures[inSlot] = inTexture.Id;
		BoundSamplers[inSlot] = inSampler.Id;
		TablesDirty = true;
	}

	void BindImage(u32, TextureHandle, i32, bool) override { Unsupported("storage images"); }

	void Draw(u32 inVertexCount, u32 inFirstVertex, u32 inInstanceCount) override
	{
		if (PrepareDraw())
		{
			List->DrawInstanced(inVertexCount, inInstanceCount, inFirstVertex, 0);
		}
	}

	void DrawIndexed(u32 inIndexCount, u32 inFirstIndex, i32 inBaseVertex, u32 inInstanceCount) override
	{
		if (PrepareDraw())
		{
			List->DrawIndexedInstanced(inIndexCount, inInstanceCount, inFirstIndex, inBaseVertex, 0);
		}
	}

	void SetComputePipeline(ShaderHandle) override { Unsupported("compute shaders"); }
	void Dispatch(u32, u32, u32) override { Unsupported("compute shaders"); }
	void Barrier() override {}

	bool ReadBackbuffer(cr::Array<u8>& outRgba, i32& outWidth, i32& outHeight) override
	{
		const UINT index = SwapChain->GetCurrentBackBufferIndex();
		ID3D12Resource* back = BackBuffers[index].Get();
		const D3D12_RESOURCE_DESC rd = back->GetDesc();
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
		UINT rows = 0;
		UINT64 rowSize = 0, total = 0;
		Device->GetCopyableFootprints(&rd, 0, 1, 0, &footprint, &rows, &rowSize, &total);

		ComPtr<ID3D12Resource> readback;
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_READBACK), BufferResourceDesc(total), D3D12_RESOURCE_STATE_COPY_DEST, nullptr, readback))
		{
			return false;
		}
		const D3D12_RESOURCE_STATES before = BackState[index];
		ResourceBarrier(back, before, D3D12_RESOURCE_STATE_COPY_SOURCE);
		D3D12_TEXTURE_COPY_LOCATION dst{};
		dst.pResource = readback.Get();
		dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		dst.PlacedFootprint = footprint;
		D3D12_TEXTURE_COPY_LOCATION src{};
		src.pResource = back;
		src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		List->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
		ResourceBarrier(back, D3D12_RESOURCE_STATE_COPY_SOURCE, before);
		Flush();

		void* mapped = nullptr;
		const D3D12_RANGE range{0, usize(total)};
		if (FAILED(readback->Map(0, &range, &mapped)))
		{
			return false;
		}
		outWidth = i32(rd.Width);
		outHeight = i32(rd.Height);
		outRgba.resize(usize(outWidth) * usize(outHeight) * 4);
		for (i32 y = 0; y < outHeight; ++y)
		{
			cr::MemCopy(outRgba.data() + usize(y) * usize(outWidth) * 4,
			            static_cast<const u8*>(mapped) + usize(y) * footprint.Footprint.RowPitch,
			            usize(outWidth) * 4);
		}
		readback->Unmap(0, nullptr);
		return true;
	}

private:
	void Unsupported(const char* inWhat)
	{
		if (!Warned)
		{
			LogError("Direct3D 12 kernel: {} are not supported", inWhat);
			Warned = true;
		}
	}

	// --- Helpers for resources and barriers ---

	static D3D12_HEAP_PROPERTIES HeapType(D3D12_HEAP_TYPE inType)
	{
		D3D12_HEAP_PROPERTIES p{};
		p.Type = inType;
		return p;
	}

	static D3D12_RESOURCE_DESC BufferResourceDesc(UINT64 inSize)
	{
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Width = inSize;
		d.Height = 1;
		d.DepthOrArraySize = 1;
		d.MipLevels = 1;
		d.Format = DXGI_FORMAT_UNKNOWN;
		d.SampleDesc = {1, 0};
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		return d;
	}

	bool CreateResource(const D3D12_HEAP_PROPERTIES& inHeap,
	                    const D3D12_RESOURCE_DESC& inDesc,
	                    D3D12_RESOURCE_STATES inState,
	                    const D3D12_CLEAR_VALUE* inClear,
	                    ComPtr<ID3D12Resource>& outResource)
	{
		return SUCCEEDED(Device->CreateCommittedResource(&inHeap, D3D12_HEAP_FLAG_NONE, &inDesc, inState, inClear, IID_PPV_ARGS(&outResource)));
	}

	void ResourceBarrier(ID3D12Resource* inResource, D3D12_RESOURCE_STATES inFrom, D3D12_RESOURCE_STATES inTo)
	{
		ResourceBarrierSub(inResource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, inFrom, inTo);
	}

	void ResourceBarrierSub(ID3D12Resource* inResource, UINT inSubresource, D3D12_RESOURCE_STATES inFrom, D3D12_RESOURCE_STATES inTo)
	{
		if (inFrom == inTo)
		{
			return;
		}
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = inResource;
		b.Transition.Subresource = inSubresource;
		b.Transition.StateBefore = inFrom;
		b.Transition.StateAfter = inTo;
		List->ResourceBarrier(1, &b);
	}

	void Transition(Dx12Texture& inoutTexture, D3D12_RESOURCE_STATES inTo)
	{
		ResourceBarrier(inoutTexture.Resource.Get(), inoutTexture.State, inTo);
		inoutTexture.State = inTo;
	}

	template<typename T>
	void Defer(const ComPtr<T>& inObject)
	{
		ComPtr<ID3D12Object> base;
		if (inObject && SUCCEEDED(inObject.As(&base)))
		{
			Frames[Frame].Deferred.push_back(cr::Move(base));
		}
	}

	// Space in the upload ring of the current frame, or a buffer of its own for big requests.
	u8* AllocateUpload(UINT64 inSize, UINT64 inAlignment, ComPtr<ID3D12Resource>& outResource, UINT64& outOffset)
	{
		FrameData& f = Frames[Frame];
		const UINT64 start = AlignUp<UINT64>(f.UploadOffset, inAlignment);
		if (start + inSize <= kUPLOAD_RING_SIZE)
		{
			f.UploadOffset = start + inSize;
			outResource = f.UploadRing;
			outOffset = start;
			return f.UploadMapped + start;
		}
		ComPtr<ID3D12Resource> own;
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_UPLOAD), BufferResourceDesc(inSize), D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, own))
		{
			LogError("Direct3D 12: out of upload memory ({} bytes)", inSize);
			return nullptr;
		}
		void* mapped = nullptr;
		own->Map(0, nullptr, &mapped);
		outResource = own;
		outOffset = 0;
		Defer(own);
		return static_cast<u8*>(mapped);
	}

	void CreateSrv(const Dx12Texture& inT, UINT inFirstMip, i32 inMips, D3D12_CPU_DESCRIPTOR_HANDLE inDest)
	{
		D3D12_SHADER_RESOURCE_VIEW_DESC v{};
		v.Format = GetFormat(inT.Desc.Format).View;
		v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		switch (inT.Desc.Type)
		{
		case TextureType::eTEX2_D:
			v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			v.Texture2D.MostDetailedMip = inFirstMip;
			v.Texture2D.MipLevels = UINT(inMips);
			break;
		case TextureType::eTEX2_D_ARRAY:
			v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
			v.Texture2DArray.MostDetailedMip = inFirstMip;
			v.Texture2DArray.MipLevels = UINT(inMips);
			v.Texture2DArray.ArraySize = UINT(inT.Layers);
			break;
		case TextureType::eCUBE:
			v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
			v.TextureCube.MostDetailedMip = inFirstMip;
			v.TextureCube.MipLevels = UINT(inMips);
			break;
		}
		Device->CreateShaderResourceView(inT.Resource.Get(), &v, inDest);
	}

	// One SRV in the shader-visible ring of the current frame.
	void AllocateRingSet(D3D12_CPU_DESCRIPTOR_HANDLE& outCpu, D3D12_GPU_DESCRIPTOR_HANDLE& outGpu)
	{
		FrameData& f = Frames[Frame];
		if (f.RingUsed >= kRING_SETS)
		{
			LogError("Direct3D 12: out of shader-visible descriptors, reusing the frame's first ones");
			f.RingUsed = 0;
		}
		const UINT index = f.RingBase + f.RingUsed++ * kTEXTURE_SLOTS;
		outCpu = RingHeap->GetCPUDescriptorHandleForHeapStart();
		outCpu.ptr += SIZE_T(index) * SrvIncrement;
		outGpu = RingHeap->GetGPUDescriptorHandleForHeapStart();
		outGpu.ptr += UINT64(index) * SrvIncrement;
	}

	// --- Drawing ---

	bool PrepareDraw()
	{
		Dx12Pipeline* p = Pipelines.Get(PipelineId);
		if (!p)
		{
			return false;
		}
		const PsoKey key{Flipped, PassColorFormat, PassDepthFormat};
		ID3D12PipelineState* pso = nullptr;
		if (auto it = p->States->find(key); it != p->States->end())
		{
			pso = it->second.Get();
		}
		else
		{
			ComPtr<ID3D12PipelineState> created = CreatePso(*p, key);
			if (!created)
			{
				return false;
			}
			pso = created.Get();
			(*p->States)[key] = cr::Move(created);
		}
		if (pso != CurrentPso)
		{
			List->SetPipelineState(pso);
			CurrentPso = pso;
		}
		List->IASetPrimitiveTopology(p->Desc.Primitive == PrimitiveType::eTRIANGLES ? D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
		                             : p->Desc.Primitive == PrimitiveType::eLINES   ? D3D_PRIMITIVE_TOPOLOGY_LINELIST
		                                                                            : D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
		if (StateDirty)
		{
			List->RSSetViewports(1, &CurViewport);
			List->RSSetScissorRects(1, &Scissor);
			UniformDirty = 0xff;
			TablesDirty = true;
			StateDirty = false;
		}
		for (UINT i = 0; i < kUNIFORM_SLOTS; ++i)
		{
			if (UniformDirty & (1u << i))
			{
				List->SetGraphicsRootConstantBufferView(i, UniformAddress[i]);
			}
		}
		UniformDirty = 0;
		if (TablesDirty)
		{
			BindTables();
			TablesDirty = false;
		}
		if (Dx12Buffer* b = Buffers.Get(VertexBuffer))
		{
			D3D12_VERTEX_BUFFER_VIEW v{};
			v.BufferLocation = b->Resource->GetGPUVirtualAddress() + VertexOffset;
			v.SizeInBytes = UINT(b->Size - VertexOffset);
			v.StrideInBytes = p->Desc.VertexInput.Stride;
			List->IASetVertexBuffers(0, 1, &v);
		}
		return true;
	}

	void BindTables()
	{
		D3D12_CPU_DESCRIPTOR_HANDLE srvCpu;
		D3D12_GPU_DESCRIPTOR_HANDLE srvGpu;
		AllocateRingSet(srvCpu, srvGpu);
		cr::StaticArray<D3D12_CPU_DESCRIPTOR_HANDLE, kTEXTURE_SLOTS> sources{};
		for (UINT i = 0; i < kTEXTURE_SLOTS; ++i)
		{
			Dx12Texture* t = Textures.Get(BoundTextures[i]);
			if (t && t->Srv != UINT(-1))
			{
				Transition(*t, kSRV_STATE);
				sources[i] = SrvHeap.Cpu(t->Srv);
			}
			else
			{
				sources[i] = SrvHeap.Cpu(NullSrv);
			}
		}
		cr::StaticArray<UINT, kTEXTURE_SLOTS> sizes{};
		sizes.fill(1);
		const UINT destSize = kTEXTURE_SLOTS;
		Device->CopyDescriptors(1, &srvCpu, &destSize, kTEXTURE_SLOTS, sources.data(), sizes.data(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		List->SetGraphicsRootDescriptorTable(kSRV_TABLE, srvGpu);
		List->SetGraphicsRootDescriptorTable(kSAMPLER_TABLE, SamplerSet());
	}

	// Descriptors of the bound samplers: one block of kTEXTURE_SLOTS per distinct combination, kept for good.
	D3D12_GPU_DESCRIPTOR_HANDLE SamplerSet()
	{
		auto found = SamplerSets.find(BoundSamplers);
		UINT block = 0;
		if (found != SamplerSets.end())
		{
			block = found->second;
		}
		else
		{
			if (SamplerBlocks >= kSAMPLER_HEAP_SIZE / kTEXTURE_SLOTS)
			{
				if (!WarnedSamplers)
				{
					LogError("Direct3D 12: out of sampler descriptors");
					WarnedSamplers = true;
				}
				block = 0;
			}
			else
			{
				block = SamplerBlocks++;
				for (UINT i = 0; i < kTEXTURE_SLOTS; ++i)
				{
					const Dx12Sampler* s = Samplers.Get(BoundSamplers[i]);
					D3D12_CPU_DESCRIPTOR_HANDLE h = SamplerHeap->GetCPUDescriptorHandleForHeapStart();
					h.ptr += SIZE_T(block * kTEXTURE_SLOTS + i) * SamplerIncrement;
					Device->CreateSampler(s ? &s->Desc : &DefaultSampler, h);
				}
				SamplerSets[BoundSamplers] = block;
			}
		}
		D3D12_GPU_DESCRIPTOR_HANDLE h = SamplerHeap->GetGPUDescriptorHandleForHeapStart();
		h.ptr += UINT64(block * kTEXTURE_SLOTS) * SamplerIncrement;
		return h;
	}

	ComPtr<ID3D12PipelineState> CreatePso(Dx12Pipeline& inP, const PsoKey& inKey)
	{
		ShaderData& s = *inP.Shader;
		ComPtr<ID3DBlob>& vs = s.Vs[inKey.Flipped ? 1 : 0];
		if (!vs)
		{
			vs = CompileStage(s, ShaderStage::eVERTEX, true);
			if (!vs)
			{
				return {};
			}
		}
		const PipelineDesc& d = inP.Desc;
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
		pd.pRootSignature = RootSignature.Get();
		pd.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
		pd.PS = {s.Ps->GetBufferPointer(), s.Ps->GetBufferSize()};
		pd.SampleMask = UINT_MAX;
		pd.InputLayout = {inP.Elements.data(), UINT(inP.Elements.size())};
		pd.PrimitiveTopologyType = d.Primitive == PrimitiveType::eTRIANGLES ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
		                           : d.Primitive == PrimitiveType::eLINES   ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
		                                                                    : D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
		if (inKey.Color != DXGI_FORMAT_UNKNOWN)
		{
			pd.NumRenderTargets = 1;
			pd.RTVFormats[0] = inKey.Color;
		}
		pd.DSVFormat = inKey.Depth;
		pd.SampleDesc = {1, 0};

		D3D12_RENDER_TARGET_BLEND_DESC& rt = pd.BlendState.RenderTarget[0];
		rt.RenderTargetWriteMask = d.ColorWrite ? D3D12_COLOR_WRITE_ENABLE_ALL : 0;
		rt.SrcBlend = rt.SrcBlendAlpha = D3D12_BLEND_ONE;
		rt.DestBlend = rt.DestBlendAlpha = D3D12_BLEND_ZERO;
		rt.BlendOp = rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
		rt.LogicOp = D3D12_LOGIC_OP_NOOP;
		if (d.Blend != BlendMode::eOPAQUE)
		{
			const bool alpha = d.Blend == BlendMode::eALPHA;
			rt.BlendEnable = TRUE;
			rt.SrcBlend = alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_ONE;
			rt.SrcBlendAlpha = D3D12_BLEND_ONE;
			rt.DestBlend = rt.DestBlendAlpha = alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_ONE;
		}
		D3D12_RASTERIZER_DESC& r = pd.RasterizerState;
		r.FillMode = D3D12_FILL_MODE_SOLID;
		r.CullMode = d.Cull == CullMode::eNONE ? D3D12_CULL_MODE_NONE : d.Cull == CullMode::eBACK ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_FRONT;
		r.FrontCounterClockwise = inKey.Flipped ? FALSE : TRUE;
		r.DepthBias = INT(cr::LRound(d.DepthBiasConstant));
		r.SlopeScaledDepthBias = d.DepthBiasSlope;
		r.DepthClipEnable = TRUE;
		D3D12_DEPTH_STENCIL_DESC& ds = pd.DepthStencilState;
		ds.DepthEnable = d.DepthTest ? TRUE : FALSE;
		ds.DepthWriteMask = d.DepthTest && d.DepthWrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
		ds.DepthFunc = d.DepthTest ? ToD3D(d.DepthCompare) : D3D12_COMPARISON_FUNC_ALWAYS;

		ComPtr<ID3D12PipelineState> pso;
		if (FAILED(Device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso))))
		{
			LogError("Direct3D 12: creating pipeline '{}' failed", d.DebugName);
			return {};
		}
		SetName(pso.Get(), d.DebugName);
		return pso;
	}

	ID3D12PipelineState* MipPipeline(DXGI_FORMAT inFormat)
	{
		if (auto it = MipPso.find(inFormat); it != MipPso.end())
		{
			return it->second.Get();
		}
		ComPtr<ID3DBlob> vs, ps, errors;
		const UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
		if (FAILED(D3DCompile(KMipShader, cr::StrLength(KMipShader), "mips", nullptr, nullptr, "VSMain", "vs_5_1", flags, 0, &vs, &errors))
		    || FAILED(D3DCompile(KMipShader, cr::StrLength(KMipShader), "mips", nullptr, nullptr, "PSMain", "ps_5_1", flags, 0, &ps, &errors)))
		{
			LogError("Direct3D 12: mip shader: {}", errors ? static_cast<const char*>(errors->GetBufferPointer()) : "?");
			return nullptr;
		}
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
		pd.pRootSignature = MipRootSignature.Get();
		pd.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
		pd.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
		pd.SampleMask = UINT_MAX;
		pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
		pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
		pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
		pd.RasterizerState.DepthClipEnable = TRUE;
		pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		pd.NumRenderTargets = 1;
		pd.RTVFormats[0] = inFormat;
		pd.SampleDesc = {1, 0};
		ComPtr<ID3D12PipelineState> pso;
		if (FAILED(Device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso))))
		{
			LogError("Direct3D 12: mip pipeline failed");
			return nullptr;
		}
		MipPso[inFormat] = pso;
		return pso.Get();
	}

	// GLSL -> HLSL -> bytecode (shader model 5.1).
	ComPtr<ID3DBlob> CompileStage(const ShaderData& inData, ShaderStage inStage, bool inFlipY)
	{
		const bool vertex = inStage == ShaderStage::eVERTEX;
		cr::String hlsl;
		const cr::String name = inData.Name + (vertex ? ".vert" : ".frag") + (inFlipY ? " (flipY)" : "");
		if (!TranslateGlslToHlsl(vertex ? inData.VertexGlsl : inData.FragmentGlsl, inStage, name, {.ShaderModel = 51, .FlipY = inFlipY}, hlsl))
		{
			return {};
		}
		const UINT flags = Debug ? D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION : D3DCOMPILE_OPTIMIZATION_LEVEL3;
		ComPtr<ID3DBlob> code, errors;
		if (FAILED(
				D3DCompile(hlsl.data(), hlsl.size(), name.c_str(), nullptr, nullptr, "main", vertex ? "vs_5_1" : "ps_5_1", flags, 0, &code, &errors)))
		{
			LogError("Direct3D 12: compiling '{}' failed: {}", name, errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no message");
			return {};
		}
		return code;
	}

	// --- Device, swap chain, synchronization ---

	bool CreateDevice(i32 inGpuIndex)
	{
		if (Debug)
		{
			ComPtr<ID3D12Debug> debug;
			if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
			{
				debug->EnableDebugLayer();
			}
			else
			{
				LogWarning("Direct3D 12: the debug layer is not installed, running without it");
			}
		}
		if (FAILED(CreateDXGIFactory2(Debug ? DXGI_CREATE_FACTORY_DEBUG : 0, IID_PPV_ARGS(&Factory))))
		{
			Factory.Reset();
			if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&Factory))))
			{
				LogError("Direct3D 12: cannot create the DXGI factory");
				return false;
			}
		}
		ComPtr<IDXGIAdapter1> adapter;
		for (UINT i = 0;; ++i)
		{
			ComPtr<IDXGIAdapter1> a;
			if (Factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND)
			{
				break;
			}
			DXGI_ADAPTER_DESC1 ad{};
			a->GetDesc1(&ad);
			LogInfo("GPU {}: {}{}", i, Narrow(ad.Description), (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ? " (software)" : "");
			if (i32(i) == inGpuIndex)
			{
				adapter = a;
			}
		}
		if (inGpuIndex >= 0 && !adapter)
		{
			LogError("Direct3D 12: --gpu {} is out of range", inGpuIndex);
			return false;
		}
		if (!adapter)
		{
			Factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
		}
		if (adapter)
		{
			DXGI_ADAPTER_DESC1 ad{};
			adapter->GetDesc1(&ad);
			CapsInfo.DeviceName = Narrow(ad.Description);
		}
		if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&Device))))
		{
			LogError("Direct3D 12: cannot create the device");
			return false;
		}
		if (Debug && SUCCEEDED(Device.As(&InfoQueue)))
		{
			// Performance hints only: the scene clears with its own colour, not the one given at creation.
			D3D12_MESSAGE_ID hidden[] = {D3D12_MESSAGE_ID_CLEARRENDERTARGETVIEW_MISMATCHINGCLEARVALUE,
			                             D3D12_MESSAGE_ID_CLEARDEPTHSTENCILVIEW_MISMATCHINGCLEARVALUE};
			D3D12_INFO_QUEUE_FILTER filter{};
			filter.DenyList.NumIDs = UINT(cr::Size(hidden));
			filter.DenyList.pIDList = hidden;
			InfoQueue->AddStorageFilterEntries(&filter);
		}
		D3D12_COMMAND_QUEUE_DESC q{};
		q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		if (FAILED(Device->CreateCommandQueue(&q, IID_PPV_ARGS(&Queue))))
		{
			LogError("Direct3D 12: cannot create the command queue");
			return false;
		}
		ComPtr<IDXGIFactory5> factory5;
		BOOL tearing = FALSE;
		if (SUCCEEDED(Factory.As(&factory5)))
		{
			factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing));
		}
		Tearing = tearing != FALSE;
		return true;
	}

	bool CreateObjects()
	{
		if (!RtvHeap.Init(Device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kRTV_CAPACITY)
		    || !DsvHeap.Init(Device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kDSV_CAPACITY)
		    || !SrvHeap.Init(Device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSRV_CAPACITY))
		{
			LogError("Direct3D 12: cannot create descriptor heaps");
			return false;
		}
		SrvIncrement = Device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		SamplerIncrement = Device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

		D3D12_DESCRIPTOR_HEAP_DESC ring{};
		ring.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		ring.NumDescriptors = kFRAMES * kRING_SETS * kTEXTURE_SLOTS;
		ring.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		D3D12_DESCRIPTOR_HEAP_DESC samplers{};
		samplers.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
		samplers.NumDescriptors = kSAMPLER_HEAP_SIZE;
		samplers.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		if (FAILED(Device->CreateDescriptorHeap(&ring, IID_PPV_ARGS(&RingHeap)))
		    || FAILED(Device->CreateDescriptorHeap(&samplers, IID_PPV_ARGS(&SamplerHeap))))
		{
			LogError("Direct3D 12: cannot create shader-visible descriptor heaps");
			return false;
		}
		DefaultSampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
		DefaultSampler.AddressU = DefaultSampler.AddressV = DefaultSampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
		DefaultSampler.MaxAnisotropy = 1;
		DefaultSampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
		DefaultSampler.MaxLOD = D3D12_FLOAT32_MAX;

		// Empty SRV for texture slots that are not bound.
		NullSrv = SrvHeap.Allocate();
		D3D12_SHADER_RESOURCE_VIEW_DESC nv{};
		nv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
		nv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		nv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		nv.Texture2D.MipLevels = 1;
		Device->CreateShaderResourceView(nullptr, &nv, SrvHeap.Cpu(NullSrv));

		if (!CreateRootSignatures())
		{
			return false;
		}

		for (UINT i = 0; i < kFRAMES; ++i)
		{
			FrameData& f = Frames[i];
			if (FAILED(Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.Allocator)))
			    || !CreateResource(HeapType(D3D12_HEAP_TYPE_UPLOAD),
			                       BufferResourceDesc(kUPLOAD_RING_SIZE),
			                       D3D12_RESOURCE_STATE_GENERIC_READ,
			                       nullptr,
			                       f.UploadRing))
			{
				LogError("Direct3D 12: cannot create frame resources");
				return false;
			}
			void* mapped = nullptr;
			f.UploadRing->Map(0, nullptr, &mapped);
			f.UploadMapped = static_cast<u8*>(mapped);
			f.RingBase = i * kRING_SETS * kTEXTURE_SLOTS;
		}
		if (FAILED(Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, Frames[0].Allocator.Get(), nullptr, IID_PPV_ARGS(&List)))
		    || FAILED(Device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&Fence))))
		{
			LogError("Direct3D 12: cannot create the command list");
			return false;
		}
		FenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		// A buffer for root CBVs that no draw has set.
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_DEFAULT), BufferResourceDesc(65536), D3D12_RESOURCE_STATE_COMMON, nullptr, DummyConstants))
		{
			return false;
		}
		DummyAddress = DummyConstants->GetGPUVirtualAddress();
		return true;
	}

	bool CreateRootSignatures()
	{
		// Main: a root CBV per uniform slot, a table of SRVs, a table of samplers.
		cr::StaticArray<D3D12_ROOT_PARAMETER, kUNIFORM_SLOTS + 2> params{};
		for (UINT i = 0; i < kUNIFORM_SLOTS; ++i)
		{
			params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
			params[i].Descriptor.ShaderRegister = i;
			params[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
		}
		D3D12_DESCRIPTOR_RANGE srvRange{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kTEXTURE_SLOTS, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
		D3D12_DESCRIPTOR_RANGE samplerRange{D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, kTEXTURE_SLOTS, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
		params[kSRV_TABLE].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[kSRV_TABLE].DescriptorTable = {1, &srvRange};
		params[kSRV_TABLE].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
		params[kSAMPLER_TABLE].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[kSAMPLER_TABLE].DescriptorTable = {1, &samplerRange};
		params[kSAMPLER_TABLE].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
		D3D12_ROOT_SIGNATURE_DESC rs{};
		rs.NumParameters = UINT(params.size());
		rs.pParameters = params.data();
		rs.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
		if (!Serialize(rs, RootSignature))
		{
			return false;
		}

		// Mip generation: one SRV and a linear clamp sampler.
		D3D12_DESCRIPTOR_RANGE one{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
		D3D12_ROOT_PARAMETER mipParam{};
		mipParam.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		mipParam.DescriptorTable = {1, &one};
		mipParam.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
		D3D12_STATIC_SAMPLER_DESC sampler{};
		sampler.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
		sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
		sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
		sampler.MaxLOD = D3D12_FLOAT32_MAX;
		sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
		D3D12_ROOT_SIGNATURE_DESC mip{};
		mip.NumParameters = 1;
		mip.pParameters = &mipParam;
		mip.NumStaticSamplers = 1;
		mip.pStaticSamplers = &sampler;
		return Serialize(mip, MipRootSignature);
	}

	bool Serialize(const D3D12_ROOT_SIGNATURE_DESC& inDesc, ComPtr<ID3D12RootSignature>& outSignature)
	{
		ComPtr<ID3DBlob> blob, errors;
		if (FAILED(D3D12SerializeRootSignature(&inDesc, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &errors))
		    || FAILED(Device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&outSignature))))
		{
			LogError("Direct3D 12: root signature: {}", errors ? static_cast<const char*>(errors->GetBufferPointer()) : "failed");
			return false;
		}
		return true;
	}

	bool CreateSwapChain()
	{
		Size = cr::Max(Window->GetFramebufferSize(), cr::Int2(1));
		DXGI_SWAP_CHAIN_DESC1 d{};
		d.Width = UINT(Size.x);
		d.Height = UINT(Size.y);
		d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
		d.SampleDesc = {1, 0};
		d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
		d.BufferCount = kFRAMES;
		d.Scaling = DXGI_SCALING_STRETCH;
		d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
		d.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
		d.Flags = Tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
		ComPtr<IDXGISwapChain1> sc;
		if (FAILED(Factory->CreateSwapChainForHwnd(Queue.Get(), Hwnd, &d, nullptr, nullptr, &sc)))
		{
			LogError("Direct3D 12: cannot create the swap chain");
			return false;
		}
		sc.As(&SwapChain);
		Factory->MakeWindowAssociation(Hwnd, DXGI_MWA_NO_ALT_ENTER);
		for (UINT i = 0; i < kFRAMES; ++i)
		{
			BackRtv[i] = RtvHeap.Allocate();
		}
		BackDsv = DsvHeap.Allocate();
		return CreateBackbufferViews();
	}

	bool CreateBackbufferViews()
	{
		for (UINT i = 0; i < kFRAMES; ++i)
		{
			if (FAILED(SwapChain->GetBuffer(i, IID_PPV_ARGS(&BackBuffers[i]))))
			{
				LogError("Direct3D 12: cannot get the back buffers");
				return false;
			}
			Device->CreateRenderTargetView(BackBuffers[i].Get(), nullptr, RtvHeap.Cpu(BackRtv[i]));
			BackState[i] = D3D12_RESOURCE_STATE_PRESENT;
		}
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = UINT64(Size.x);
		d.Height = UINT(Size.y);
		d.DepthOrArraySize = 1;
		d.MipLevels = 1;
		d.Format = DXGI_FORMAT_D32_FLOAT;
		d.SampleDesc = {1, 0};
		d.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		D3D12_CLEAR_VALUE clear{};
		clear.Format = DXGI_FORMAT_D32_FLOAT;
		clear.DepthStencil = {1.0f, 0};
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_DEFAULT), d, D3D12_RESOURCE_STATE_DEPTH_WRITE, &clear, BackDepth))
		{
			LogError("Direct3D 12: cannot create the back buffer depth");
			return false;
		}
		SetName(BackDepth.Get(), "back buffer depth");
		Device->CreateDepthStencilView(BackDepth.Get(), nullptr, DsvHeap.Cpu(BackDsv));
		return true;
	}

	void ResizeSwapChain(cr::Int2 inSize)
	{
		WaitIdle();
		for (auto& b : BackBuffers)
		{
			b.Reset();
		}
		BackDepth.Reset();
		Size = inSize;
		const HRESULT hr = SwapChain->ResizeBuffers(0,
		                                            UINT(inSize.x),
		                                            UINT(inSize.y),
		                                            DXGI_FORMAT_UNKNOWN,
		                                            Tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
		if (FAILED(hr))
		{
			LogError("Direct3D 12: ResizeBuffers failed (0x{:08x})", u32(hr));
			return;
		}
		CreateBackbufferViews();
	}

	// The command list of the current frame starts with the root signature and heaps set.
	void BeginCommandList()
	{
		ID3D12DescriptorHeap* heaps[] = {RingHeap.Get(), SamplerHeap.Get()};
		List->SetDescriptorHeaps(2, heaps);
		List->SetGraphicsRootSignature(RootSignature.Get());
		for (UINT i = 0; i < kUNIFORM_SLOTS; ++i)
		{
			UniformAddress[i] = DummyAddress;
		}
		UniformDirty = 0xff;
		TablesDirty = true;
		CurrentPso = nullptr;
		BoundTextures.fill(0);
		BoundSamplers.fill(0);
	}

	void WaitFor(UINT64 inValue)
	{
		if (Fence->GetCompletedValue() < inValue)
		{
			Fence->SetEventOnCompletion(inValue, FenceEvent);
			WaitForSingleObject(FenceEvent, INFINITE);
		}
	}

	void WaitIdle()
	{
		Queue->Signal(Fence.Get(), ++FenceValue);
		WaitFor(FenceValue);
	}

	// Runs what was recorded so far and waits for it.
	void Flush()
	{
		List->Close();
		ID3D12CommandList* lists[] = {List.Get()};
		Queue->ExecuteCommandLists(1, lists);
		WaitIdle();
		Frames[Frame].Allocator->Reset();
		List->Reset(Frames[Frame].Allocator.Get(), nullptr);
		BeginCommandList();
		StateDirty = true;
	}

	void RecycleFrame(FrameData& inoutFrame)
	{
		inoutFrame.Deferred.clear();
		inoutFrame.UploadOffset = 0;
		inoutFrame.RingUsed = 0;
	}

	void ReportDebugMessages()
	{
		if (!InfoQueue)
		{
			return;
		}
		const UINT64 count = InfoQueue->GetNumStoredMessages();
		UINT64 problems = 0;
		for (UINT64 i = 0; i < count; ++i)
		{
			SIZE_T length = 0;
			InfoQueue->GetMessage(i, nullptr, &length);
			cr::Array<u8> storage(length);
			auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
			if (SUCCEEDED(InfoQueue->GetMessage(i, message, &length)) && message->Severity <= D3D12_MESSAGE_SEVERITY_WARNING)
			{
				if (problems < 8)
				{
					LogWarning("Direct3D 12: {}", message->pDescription);
				}
				++problems;
			}
		}
		LogInfo("Direct3D 12 debug layer: {} errors or warnings", problems);
	}

	// Without the heap or its buffer there is simply no GPU time.
	void CreateTimer()
	{
		D3D12_QUERY_HEAP_DESC heap{};
		heap.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
		heap.Count = kFRAMES * 2;
		if (FAILED(Queue->GetTimestampFrequency(&TimerFrequency)) || FAILED(Device->CreateQueryHeap(&heap, IID_PPV_ARGS(&TimerHeap)))
		    || !CreateResource(HeapType(D3D12_HEAP_TYPE_READBACK),
		                       BufferResourceDesc(heap.Count * sizeof(u64)),
		                       D3D12_RESOURCE_STATE_COPY_DEST,
		                       nullptr,
		                       TimerReadback))
		{
			TimerHeap.Reset();
		}
	}

	// The timestamps of the current frame slot, once the fence said the GPU is done with it.
	void ReadTimer()
	{
		FrameData& f = Frames[Frame];
		if (!f.Timed)
		{
			return;
		}
		f.Timed = false;
		const D3D12_RANGE range{Frame * 2 * sizeof(u64), (Frame * 2 + 2) * sizeof(u64)};
		const D3D12_RANGE written{0, 0};
		void* mapped = nullptr;
		if (SUCCEEDED(TimerReadback->Map(0, &range, &mapped)))
		{
			const u64* ticks = static_cast<const u64*>(mapped) + Frame * 2;
			GpuMs = f32(f64(ticks[1] - ticks[0]) * 1000.0 / f64(TimerFrequency));
			TimerReadback->Unmap(0, &written);
		}
	}

	ComPtr<ID3D12QueryHeap> TimerHeap;
	ComPtr<ID3D12Resource> TimerReadback;
	UINT64 TimerFrequency = 0;
	f32 GpuMs = -1.0f;

	IWindow* Window = nullptr;
	HWND Hwnd = nullptr;
	bool Debug = false;
	bool Vsync = true;
	bool Tearing = false;
	bool Warned = false;
	bool WarnedSamplers = false;
	DeviceCaps CapsInfo;
	cr::Int2 Size{1, 1};

	ComPtr<IDXGIFactory6> Factory;
	ComPtr<ID3D12Device> Device;
	ComPtr<ID3D12InfoQueue> InfoQueue;
	ComPtr<ID3D12CommandQueue> Queue;
	ComPtr<ID3D12GraphicsCommandList> List;
	ComPtr<ID3D12Fence> Fence;
	HANDLE FenceEvent = nullptr;
	UINT64 FenceValue = 0;
	cr::StaticArray<FrameData, kFRAMES> Frames;
	UINT Frame = 0;

	ComPtr<IDXGISwapChain3> SwapChain;
	cr::StaticArray<ComPtr<ID3D12Resource>, kFRAMES> BackBuffers;
	cr::StaticArray<D3D12_RESOURCE_STATES, kFRAMES> BackState{};
	cr::StaticArray<UINT, kFRAMES> BackRtv{};
	UINT BackDsv = 0;
	ComPtr<ID3D12Resource> BackDepth;

	DescriptorHeap RtvHeap, DsvHeap, SrvHeap;
	UINT NullSrv = 0;
	ComPtr<ID3D12DescriptorHeap> RingHeap, SamplerHeap;
	UINT SrvIncrement = 0, SamplerIncrement = 0;
	ComPtr<ID3D12RootSignature> RootSignature, MipRootSignature;
	D3D12_SAMPLER_DESC DefaultSampler{};
	cr::Map<cr::StaticArray<u32, kTEXTURE_SLOTS>, UINT> SamplerSets;
	UINT SamplerBlocks = 0;
	cr::Map<DXGI_FORMAT, ComPtr<ID3D12PipelineState>> MipPso;
	ComPtr<ID3D12Resource> DummyConstants;
	D3D12_GPU_VIRTUAL_ADDRESS DummyAddress = 0;

	HandlePool<Dx12Buffer> Buffers;
	HandlePool<Dx12Texture> Textures;
	HandlePool<Dx12Sampler> Samplers;
	HandlePool<Dx12Shader> Shaders;
	HandlePool<Dx12Pipeline> Pipelines;
	HandlePool<Dx12Framebuffer> Framebuffers;

	// Current command state.
	bool Flipped = false; // the pass renders to an offscreen target
	i32 PassHeight = 0;
	bool StateDirty = false;
	bool TablesDirty = true;
	UINT UniformDirty = 0xff;
	DXGI_FORMAT PassColorFormat = DXGI_FORMAT_UNKNOWN;
	DXGI_FORMAT PassDepthFormat = DXGI_FORMAT_UNKNOWN;
	D3D12_VIEWPORT CurViewport{};
	D3D12_RECT Scissor{};
	ID3D12PipelineState* CurrentPso = nullptr;
	cr::StaticArray<D3D12_GPU_VIRTUAL_ADDRESS, kUNIFORM_SLOTS> UniformAddress{};
	cr::StaticArray<u32, kTEXTURE_SLOTS> BoundTextures{};
	cr::StaticArray<u32, kTEXTURE_SLOTS> BoundSamplers{};
	u32 PipelineId = 0;
	u32 VertexBuffer = 0;
	usize VertexOffset = 0;
};

} // namespace

CR_DECLARE_PLUGIN(eRENDER, "dx12", "Direct3D 12", Dx12Device)
