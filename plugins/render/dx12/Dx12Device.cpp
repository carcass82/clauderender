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

#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace
{

using namespace cr;
using Microsoft::WRL::ComPtr;

constexpr UINT kFrames = 2;
constexpr UINT kSlots = 8;                      // uniform buffers, textures and samplers
constexpr UINT kRingSets = 8192;                // SRV sets per frame
constexpr UINT kSamplerHeapSize = 2048;         // D3D12 maximum for a shader-visible sampler heap
constexpr UINT64 kUploadRingSize = 32ull << 20; // per frame; bigger requests get their own buffer
constexpr UINT kRtvCapacity = 256;
constexpr UINT kDsvCapacity = 64;
constexpr UINT kSrvCapacity = 4096;
constexpr D3D12_RESOURCE_STATES kSrvState = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                                            | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

template<typename T>
T AlignUp(T value, T alignment)
{
	return (value + alignment - 1) / alignment * alignment;
}

std::string Narrow(const wchar_t* text)
{
	const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
	std::string out(size > 1 ? size_t(size - 1) : 0, '\0');
	if (size > 1)
	{
		WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), size, nullptr, nullptr);
	}
	return out;
}

void SetName(ID3D12Object* object, const std::string& name)
{
	if (!object || name.empty())
	{
		return;
	}
	const int size = MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, nullptr, 0);
	std::wstring wide(size > 1 ? size_t(size - 1) : 0, L'\0');
	if (size > 1)
	{
		MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, wide.data(), size);
	}
	object->SetName(wide.c_str());
}

struct FormatInfo
{
	DXGI_FORMAT storage; // resource format (typeless for depth)
	DXGI_FORMAT view;    // shader resource / render target view
	DXGI_FORMAT dsv;
	UINT bytes; // per texel
};

FormatInfo GetFormat(Format f)
{
	switch (f)
	{
	case Format::R8:
		return {DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_UNKNOWN, 1};
	case Format::RG8:
		return {DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_UNKNOWN, 2};
	case Format::RGBA8:
		return {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, 4};
	case Format::RGBA8_sRGB:
		return {DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
		        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
		        DXGI_FORMAT_UNKNOWN,
		        4};
	case Format::R16F:
		return {DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_UNKNOWN, 2};
	case Format::RG16F:
		return {DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_UNKNOWN, 4};
	case Format::RGBA16F:
		return {DXGI_FORMAT_R16G16B16A16_FLOAT,
		        DXGI_FORMAT_R16G16B16A16_FLOAT,
		        DXGI_FORMAT_UNKNOWN,
		        8};
	case Format::R32F:
		return {DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_UNKNOWN, 4};
	case Format::RG32F:
		return {DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_UNKNOWN, 8};
	case Format::RGBA32F:
		return {DXGI_FORMAT_R32G32B32A32_FLOAT,
		        DXGI_FORMAT_R32G32B32A32_FLOAT,
		        DXGI_FORMAT_UNKNOWN,
		        16};
	case Format::R32UI:
		return {DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_UNKNOWN, 4};
	case Format::Depth32F:
		return {DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_D32_FLOAT, 4};
	case Format::Depth24Stencil8:
		return {DXGI_FORMAT_R24G8_TYPELESS,
		        DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
		        DXGI_FORMAT_D24_UNORM_S8_UINT,
		        4};
	default:
		return {DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, 0};
	}
}

D3D12_COMPARISON_FUNC ToD3D(CompareOp op)
{
	switch (op)
	{
	case CompareOp::Never:
		return D3D12_COMPARISON_FUNC_NEVER;
	case CompareOp::Less:
		return D3D12_COMPARISON_FUNC_LESS;
	case CompareOp::LessEqual:
		return D3D12_COMPARISON_FUNC_LESS_EQUAL;
	case CompareOp::Equal:
		return D3D12_COMPARISON_FUNC_EQUAL;
	case CompareOp::GreaterEqual:
		return D3D12_COMPARISON_FUNC_GREATER_EQUAL;
	case CompareOp::Greater:
		return D3D12_COMPARISON_FUNC_GREATER;
	case CompareOp::NotEqual:
		return D3D12_COMPARISON_FUNC_NOT_EQUAL;
	case CompareOp::Always:
		return D3D12_COMPARISON_FUNC_ALWAYS;
	}
	return D3D12_COMPARISON_FUNC_ALWAYS;
}

D3D12_TEXTURE_ADDRESS_MODE ToD3D(AddressMode mode)
{
	switch (mode)
	{
	case AddressMode::Repeat:
		return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
	case AddressMode::ClampToEdge:
		return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
	case AddressMode::ClampToBorder:
		return D3D12_TEXTURE_ADDRESS_MODE_BORDER;
	case AddressMode::MirroredRepeat:
		return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
	}
	return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
}

DXGI_FORMAT ToD3D(VertexFormat f)
{
	switch (f)
	{
	case VertexFormat::Float:
		return DXGI_FORMAT_R32_FLOAT;
	case VertexFormat::Float2:
		return DXGI_FORMAT_R32G32_FLOAT;
	case VertexFormat::Float3:
		return DXGI_FORMAT_R32G32B32_FLOAT;
	case VertexFormat::Float4:
		return DXGI_FORMAT_R32G32B32A32_FLOAT;
	}
	return DXGI_FORMAT_R32G32B32_FLOAT;
}

// --- Resources ---------------------------------------------------------------------------------

struct Dx12Buffer
{
	ComPtr<ID3D12Resource> resource;
	BufferType type = BufferType::Vertex;
	UINT64 size = 0; // allocated (constant buffers: multiple of 256)
	D3D12_RESOURCE_STATES useState = D3D12_RESOURCE_STATE_COMMON;
};

struct Dx12Texture
{
	ComPtr<ID3D12Resource> resource;
	TextureDesc desc;
	int mipLevels = 1;
	int layers = 1;
	D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
	UINT srv = UINT(-1); // slot in the CPU descriptor heap
	bool canMips = false;
};

struct Dx12Sampler
{
	D3D12_SAMPLER_DESC desc{};
};

struct ShaderData
{
	std::string vertexGlsl, fragmentGlsl, name;
	std::array<ComPtr<ID3DBlob>, 2> vs; // [flipped y], the second one compiled on first use
	ComPtr<ID3DBlob> ps;
};

struct Dx12Shader
{
	std::shared_ptr<ShaderData> data;
};

struct PsoKey
{
	bool flipped;
	DXGI_FORMAT color;
	DXGI_FORMAT depth;
	auto operator<=>(const PsoKey&) const = default;
};

struct Dx12Pipeline
{
	PipelineDesc desc;
	std::shared_ptr<ShaderData> shader;
	std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
	std::shared_ptr<std::map<PsoKey, ComPtr<ID3D12PipelineState>>> states;
};

struct Dx12Framebuffer
{
	std::vector<UINT> rtv; // slots of the CPU RTV heap
	std::vector<TextureHandle> colors;
	UINT dsv = UINT(-1);
	TextureHandle depth;
	int width = 0, height = 0;
};

// Free-list allocator of CPU-only descriptors.
class DescriptorHeap
{
public:
	bool Init(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, UINT capacity)
	{
		D3D12_DESCRIPTOR_HEAP_DESC d{};
		d.Type = type;
		d.NumDescriptors = capacity;
		if (FAILED(device->CreateDescriptorHeap(&d, IID_PPV_ARGS(&m_heap))))
		{
			return false;
		}
		m_increment = device->GetDescriptorHandleIncrementSize(type);
		m_capacity = capacity;
		return true;
	}
	UINT Allocate()
	{
		if (!m_free.empty())
		{
			const UINT i = m_free.back();
			m_free.pop_back();
			return i;
		}
		return m_next < m_capacity ? m_next++ : UINT(-1);
	}
	void Free(UINT index)
	{
		if (index != UINT(-1))
		{
			m_free.push_back(index);
		}
	}
	D3D12_CPU_DESCRIPTOR_HANDLE Cpu(UINT index) const
	{
		D3D12_CPU_DESCRIPTOR_HANDLE h = m_heap->GetCPUDescriptorHandleForHeapStart();
		h.ptr += SIZE_T(index) * m_increment;
		return h;
	}
	void Reset()
	{
		m_heap.Reset();
		m_free.clear();
		m_next = 0;
	}

private:
	ComPtr<ID3D12DescriptorHeap> m_heap;
	UINT m_increment = 0, m_capacity = 0, m_next = 0;
	std::vector<UINT> m_free;
};

// Shader code for mip generation: a fullscreen triangle that samples the previous mip.
const char* kMipShader = R"(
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
	ComPtr<ID3D12CommandAllocator> allocator;
	UINT64 fence = 0;
	ComPtr<ID3D12Resource> uploadRing;
	uint8_t* uploadMapped = nullptr;
	UINT64 uploadOffset = 0;
	UINT ringBase = 0; // first SRV set of this frame's ring segment
	UINT ringUsed = 0;
	std::vector<ComPtr<ID3D12Object>> deferred; // released once the GPU is done with the frame
};

class Dx12Device final : public IRenderDevice
{
public:
	~Dx12Device() override { Shutdown(); }

	GraphicsApi RequiredApi() const override { return GraphicsApi::Direct3D; }

	bool Init(IWindow& window, const DeviceOptions& options) override
	{
		m_window = &window;
		m_debug = options.debug;
		m_vsync = options.vsync;
		m_hwnd = static_cast<HWND>(window.GetNativeWindowHandle());
		if (!m_hwnd)
		{
			LogError("Direct3D 12: the window plugin gives no native window handle");
			return false;
		}
		if (!CreateDevice(options.gpuIndex) || !CreateObjects() || !CreateSwapChain())
		{
			return false;
		}
		m_caps.apiName = "Direct3D 12";
		m_caps.rasterization = true;
		m_caps.computeShaders = false;
		m_caps.maxTextureSize = 16384;
		LogInfo("Direct3D 12 device: {}", m_caps.deviceName);
		BeginCommandList();
		return true;
	}

	void Shutdown() override
	{
		if (!m_device)
		{
			return;
		}
		if (m_queue)
		{
			WaitIdle();
		}
		ReportDebugMessages();
		for (FrameData& f : m_frames)
		{
			f.deferred.clear();
		}
		m_buffers.Clear();
		m_textures.Clear();
		m_samplers.Clear();
		m_shaders.Clear();
		m_pipelines.Clear();
		m_framebuffers.Clear();
		m_mipPso.clear();
		m_dummyConstants.Reset();
		m_rootSignature.Reset();
		m_mipRootSignature.Reset();
		m_ringHeap.Reset();
		m_samplerHeap.Reset();
		m_rtvHeap.Reset();
		m_dsvHeap.Reset();
		m_srvHeap.Reset();
		for (auto& b : m_backBuffers)
		{
			b.Reset();
		}
		m_backDepth.Reset();
		m_swapChain.Reset();
		m_list.Reset();
		m_queue.Reset();
		m_infoQueue.Reset();
		m_device.Reset();
		m_factory.Reset();
		if (m_fenceEvent)
		{
			CloseHandle(m_fenceEvent);
			m_fenceEvent = nullptr;
		}
	}

	const DeviceCaps& Caps() const override { return m_caps; }
	std::string ShaderLanguage() const override { return "glsl"; }

	// --- Resources ---

	BufferHandle CreateBuffer(const BufferDesc& desc) override
	{
		if (desc.type == BufferType::Storage)
		{
			LogError("Direct3D 12 kernel: storage buffers are not supported");
			return {};
		}
		Dx12Buffer b;
		b.type = desc.type;
		b.size = desc.type == BufferType::Uniform
		             ? AlignUp<UINT64>(std::max<size_t>(desc.size, 1), 256)
		             : std::max<UINT64>(AlignUp<UINT64>(desc.size, 4), 4);
		b.useState = desc.type == BufferType::Index
		                 ? D3D12_RESOURCE_STATE_INDEX_BUFFER
		                 : D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
		// Buffers always start in COMMON; the state the draws read them in is set right away.
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_DEFAULT),
		                    BufferResourceDesc(b.size),
		                    D3D12_RESOURCE_STATE_COMMON,
		                    nullptr,
		                    b.resource))
		{
			LogError("Direct3D 12: CreateBuffer '{}' failed", desc.debugName);
			return {};
		}
		SetName(b.resource.Get(), desc.debugName);
		ResourceBarrier(b.resource.Get(), D3D12_RESOURCE_STATE_COMMON, b.useState);
		const BufferHandle handle{m_buffers.Add(b)};
		if (desc.data)
		{
			UpdateBuffer(handle, desc.data, desc.size, 0);
		}
		return handle;
	}

	void UpdateBuffer(BufferHandle handle, const void* data, size_t size, size_t offset) override
	{
		Dx12Buffer* b = m_buffers.Get(handle.id);
		if (!b || !data || size == 0 || offset + size > b->size)
		{
			return;
		}
		ComPtr<ID3D12Resource> upload;
		UINT64 uploadOffset = 0;
		uint8_t* mapped = AllocateUpload(size, 16, upload, uploadOffset);
		if (!mapped)
		{
			return;
		}
		std::memcpy(mapped, data, size);
		ResourceBarrier(b->resource.Get(), b->useState, D3D12_RESOURCE_STATE_COPY_DEST);
		m_list->CopyBufferRegion(b->resource.Get(), offset, upload.Get(), uploadOffset, size);
		ResourceBarrier(b->resource.Get(), D3D12_RESOURCE_STATE_COPY_DEST, b->useState);
	}

	void DestroyBuffer(BufferHandle handle) override
	{
		if (Dx12Buffer* b = m_buffers.Get(handle.id))
		{
			Defer(b->resource);
			m_buffers.Remove(handle.id);
		}
	}

	TextureHandle CreateTexture(const TextureDesc& desc) override
	{
		const FormatInfo f = GetFormat(desc.format);
		if (f.storage == DXGI_FORMAT_UNKNOWN)
		{
			LogError("Direct3D 12: unsupported texture format for '{}'", desc.debugName);
			return {};
		}
		if (desc.usage & TextureUsage_Storage)
		{
			LogError("Direct3D 12 kernel: storage images are not supported");
			return {};
		}
		Dx12Texture t;
		t.desc = desc;
		const bool depth = IsDepthFormat(desc.format);
		t.layers = desc.type == TextureType::Cube ? 6 : std::max(desc.layers, 1);
		t.mipLevels = desc.mipLevels > 0
		                  ? desc.mipLevels
		                  : int(std::bit_width(unsigned(std::max(desc.width, desc.height))));
		t.desc.mipLevels = t.mipLevels;

		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = UINT64(desc.width);
		d.Height = UINT(desc.height);
		d.DepthOrArraySize = UINT16(desc.type == TextureType::Tex2D ? 1 : t.layers);
		d.MipLevels = UINT16(t.mipLevels);
		d.Format = f.storage;
		d.SampleDesc = {1, 0};
		d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
		if (desc.usage & TextureUsage_RenderTarget)
		{
			d.Flags |= depth ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
			                 : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
		}
		if (!depth && t.mipLevels > 1 && desc.type == TextureType::Tex2D
		    && (desc.usage & TextureUsage_Sampled))
		{
			d.Flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET; // GenerateMips renders into the mips
			t.canMips = true;
		}
		D3D12_CLEAR_VALUE clear{};
		const D3D12_CLEAR_VALUE* clearPtr = nullptr;
		if (desc.usage & TextureUsage_RenderTarget)
		{
			clear.Format = depth ? f.dsv : f.view;
			if (depth)
			{
				clear.DepthStencil = {1.0f, 0};
			}
			clearPtr = &clear;
		}
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_DEFAULT),
		                    d,
		                    D3D12_RESOURCE_STATE_COMMON,
		                    clearPtr,
		                    t.resource))
		{
			LogError("Direct3D 12: CreateTexture '{}' failed", desc.debugName);
			return {};
		}
		SetName(t.resource.Get(), desc.debugName);

		if (desc.usage & TextureUsage_Sampled)
		{
			t.srv = m_srvHeap.Allocate();
			if (t.srv == UINT(-1))
			{
				LogError("Direct3D 12: out of texture descriptors");
				return {};
			}
			CreateSrv(t, 0, t.mipLevels, m_srvHeap.Cpu(t.srv));
		}
		const TextureHandle handle{m_textures.Add(t)};
		if (desc.data)
		{
			UpdateTexture(handle, desc.data, 0, 0);
		}
		return handle;
	}

	void UpdateTexture(TextureHandle handle, const void* data, int mip, int layer) override
	{
		Dx12Texture* t = m_textures.Get(handle.id);
		if (!t || !data || mip < 0 || mip >= t->mipLevels || layer < 0
		    || layer >= (t->desc.type == TextureType::Tex2D ? 1 : t->layers))
		{
			return;
		}
		const FormatInfo f = GetFormat(t->desc.format);
		const UINT subresource = UINT(mip + layer * t->mipLevels);
		const D3D12_RESOURCE_DESC rd = t->resource->GetDesc();
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
		UINT rows = 0;
		UINT64 rowSize = 0, total = 0;
		m_device->GetCopyableFootprints(&rd, subresource, 1, 0, &footprint, &rows, &rowSize, &total);

		ComPtr<ID3D12Resource> upload;
		UINT64 uploadOffset = 0;
		uint8_t* mapped = AllocateUpload(total,
		                                 D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
		                                 upload,
		                                 uploadOffset);
		if (!mapped)
		{
			return;
		}
		const UINT width = UINT(std::max(t->desc.width >> mip, 1));
		const size_t srcPitch = size_t(width) * f.bytes;
		for (UINT y = 0; y < rows; ++y)
		{
			std::memcpy(mapped + size_t(y) * footprint.Footprint.RowPitch,
			            static_cast<const uint8_t*>(data) + size_t(y) * srcPitch,
			            srcPitch);
		}
		footprint.Offset = uploadOffset;
		ResourceBarrier(t->resource.Get(), t->state, D3D12_RESOURCE_STATE_COPY_DEST);
		t->state = D3D12_RESOURCE_STATE_COPY_DEST;
		D3D12_TEXTURE_COPY_LOCATION dst{};
		dst.pResource = t->resource.Get();
		dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		dst.SubresourceIndex = subresource;
		D3D12_TEXTURE_COPY_LOCATION src{};
		src.pResource = upload.Get();
		src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		src.PlacedFootprint = footprint;
		m_list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
	}

	void GenerateMips(TextureHandle handle) override
	{
		Dx12Texture* t = m_textures.Get(handle.id);
		if (!t || !t->canMips)
		{
			return;
		}
		const FormatInfo f = GetFormat(t->desc.format);
		ID3D12PipelineState* pso = MipPipeline(f.view);
		if (!pso)
		{
			return;
		}
		Transition(*t, kSrvState);
		const UINT mips = UINT(t->mipLevels);
		const D3D12_VIEWPORT savedViewport = m_viewport;
		const D3D12_RECT savedScissor = m_scissor;
		m_list->SetGraphicsRootSignature(m_mipRootSignature.Get());
		m_list->SetPipelineState(pso);
		m_list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		for (UINT mip = 1; mip < mips; ++mip)
		{
			const UINT w = UINT(std::max(t->desc.width >> mip, 1));
			const UINT h = UINT(std::max(t->desc.height >> mip, 1));
			ResourceBarrierSub(t->resource.Get(),
			                   mip,
			                   kSrvState,
			                   D3D12_RESOURCE_STATE_RENDER_TARGET);

			const UINT rtv = m_rtvHeap.Allocate();
			D3D12_RENDER_TARGET_VIEW_DESC rv{};
			rv.Format = f.view;
			rv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
			rv.Texture2D.MipSlice = mip;
			m_device->CreateRenderTargetView(t->resource.Get(), &rv, m_rtvHeap.Cpu(rtv));

			D3D12_CPU_DESCRIPTOR_HANDLE srvCpu;
			D3D12_GPU_DESCRIPTOR_HANDLE srvGpu;
			AllocateRingSet(srvCpu, srvGpu);
			D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
			sv.Format = f.view;
			sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			sv.Texture2D.MostDetailedMip = mip - 1;
			sv.Texture2D.MipLevels = 1;
			m_device->CreateShaderResourceView(t->resource.Get(), &sv, srvCpu);

			D3D12_CPU_DESCRIPTOR_HANDLE rtvCpu = m_rtvHeap.Cpu(rtv);
			m_list->OMSetRenderTargets(1, &rtvCpu, FALSE, nullptr);
			D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
			D3D12_RECT sc{0, 0, LONG(w), LONG(h)};
			m_list->RSSetViewports(1, &vp);
			m_list->RSSetScissorRects(1, &sc);
			m_list->SetGraphicsRootDescriptorTable(0, srvGpu);
			m_list->DrawInstanced(3, 1, 0, 0);
			ResourceBarrierSub(t->resource.Get(),
			                   mip,
			                   D3D12_RESOURCE_STATE_RENDER_TARGET,
			                   kSrvState);
			m_rtvHeap.Free(rtv);
		}
		t->state = kSrvState;
		// Back to the state the draws expect.
		m_list->SetGraphicsRootSignature(m_rootSignature.Get());
		m_viewport = savedViewport;
		m_scissor = savedScissor;
		m_currentPso = nullptr;
		m_stateDirty = true;
	}

	void DestroyTexture(TextureHandle handle) override
	{
		if (Dx12Texture* t = m_textures.Get(handle.id))
		{
			m_srvHeap.Free(t->srv);
			Defer(t->resource);
			m_textures.Remove(handle.id);
		}
	}

	SamplerHandle CreateSampler(const SamplerDesc& desc) override
	{
		const bool linearMin = desc.minFilter == Filter::Linear;
		const bool linearMag = desc.magFilter == Filter::Linear;
		const bool linearMip = linearMin && desc.mipmaps;
		const bool aniso = desc.maxAnisotropy > 1.0f && linearMin && linearMag;
		UINT filter = aniso ? 0x55u
		                    : (linearMin ? 0x10u : 0u) | (linearMag ? 0x04u : 0u)
		                          | (linearMip ? 0x01u : 0u);
		if (desc.compare)
		{
			filter |= 0x80u;
		}
		Dx12Sampler s;
		D3D12_SAMPLER_DESC& d = s.desc;
		d.Filter = D3D12_FILTER(filter);
		d.AddressU = d.AddressV = d.AddressW = ToD3D(desc.address);
		d.MaxAnisotropy = aniso ? UINT(std::clamp(desc.maxAnisotropy, 1.0f, 16.0f)) : 1;
		d.ComparisonFunc = desc.compare ? ToD3D(desc.compareOp) : D3D12_COMPARISON_FUNC_NEVER;
		for (int i = 0; i < 4; ++i)
		{
			d.BorderColor[i] = desc.borderColor[i];
		}
		d.MinLOD = 0.0f;
		d.MaxLOD = desc.mipmaps ? D3D12_FLOAT32_MAX : 0.0f;
		return SamplerHandle{m_samplers.Add(s)};
	}

	void DestroySampler(SamplerHandle handle) override
	{
		// Cached descriptor sets that contain it must not be found again (the id can be reused).
		for (auto it = m_samplerSets.begin(); it != m_samplerSets.end();)
		{
			if (std::find(it->first.begin(), it->first.end(), handle.id) != it->first.end())
			{
				it = m_samplerSets.erase(it);
			}
			else
			{
				++it;
			}
		}
		m_samplers.Remove(handle.id);
	}

	ShaderHandle CreateShader(const ShaderDesc& desc) override
	{
		if (!desc.compute.empty())
		{
			LogError("Direct3D 12 kernel: compute shaders are not supported ('{}')", desc.debugName);
			return {};
		}
		auto data = std::make_shared<ShaderData>();
		data->vertexGlsl = desc.vertex;
		data->fragmentGlsl = desc.fragment;
		data->name = desc.debugName;
		data->vs[0] = CompileStage(*data, ShaderStage::Vertex, false);
		data->ps = CompileStage(*data, ShaderStage::Fragment, false);
		if (!data->vs[0] || !data->ps)
		{
			return {};
		}
		return ShaderHandle{m_shaders.Add(Dx12Shader{data})};
	}

	void DestroyShader(ShaderHandle handle) override { m_shaders.Remove(handle.id); }

	PipelineHandle CreatePipeline(const PipelineDesc& desc) override
	{
		Dx12Shader* shader = m_shaders.Get(desc.shader.id);
		if (!shader)
		{
			LogError("Direct3D 12: pipeline '{}' without a valid shader", desc.debugName);
			return {};
		}
		Dx12Pipeline p;
		p.desc = desc;
		p.shader = shader->data;
		p.states = std::make_shared<std::map<PsoKey, ComPtr<ID3D12PipelineState>>>();
		for (const VertexAttribute& a : desc.vertexLayout.attributes)
		{
			D3D12_INPUT_ELEMENT_DESC e{};
			e.SemanticName = "TEXCOORD";
			e.SemanticIndex = a.location;
			e.Format = ToD3D(a.format);
			e.AlignedByteOffset = a.offset;
			e.InputSlotClass = D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
			p.elements.push_back(e);
		}
		return PipelineHandle{m_pipelines.Add(p)};
	}

	void DestroyPipeline(PipelineHandle handle) override
	{
		if (Dx12Pipeline* p = m_pipelines.Get(handle.id))
		{
			for (auto& [key, pso] : *p->states)
			{
				Defer(pso);
			}
			m_pipelines.Remove(handle.id);
			m_currentPso = nullptr; // the address may be reused
		}
	}

	FramebufferHandle CreateFramebuffer(const FramebufferDesc& desc) override
	{
		Dx12Framebuffer fb;
		fb.colors = desc.colors;
		fb.depth = desc.depth;
		for (TextureHandle h : desc.colors)
		{
			Dx12Texture* t = m_textures.Get(h.id);
			if (!t)
			{
				return {};
			}
			D3D12_RENDER_TARGET_VIEW_DESC v{};
			v.Format = GetFormat(t->desc.format).view;
			if (t->desc.type == TextureType::Tex2D)
			{
				v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
			}
			else
			{
				v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
				v.Texture2DArray.ArraySize = UINT(t->layers);
			}
			const UINT slot = m_rtvHeap.Allocate();
			m_device->CreateRenderTargetView(t->resource.Get(), &v, m_rtvHeap.Cpu(slot));
			fb.rtv.push_back(slot);
			fb.width = t->desc.width;
			fb.height = t->desc.height;
		}
		if (Dx12Texture* t = m_textures.Get(desc.depth.id))
		{
			D3D12_DEPTH_STENCIL_VIEW_DESC v{};
			v.Format = GetFormat(t->desc.format).dsv;
			if (t->desc.type == TextureType::Tex2D)
			{
				v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
			}
			else
			{
				v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
				v.Texture2DArray.FirstArraySlice = desc.depthLayer >= 0 ? UINT(desc.depthLayer) : 0;
				v.Texture2DArray.ArraySize = desc.depthLayer >= 0 ? 1u : UINT(t->layers);
			}
			fb.dsv = m_dsvHeap.Allocate();
			m_device->CreateDepthStencilView(t->resource.Get(), &v, m_dsvHeap.Cpu(fb.dsv));
			fb.width = t->desc.width;
			fb.height = t->desc.height;
		}
		return FramebufferHandle{m_framebuffers.Add(fb)};
	}

	void DestroyFramebuffer(FramebufferHandle handle) override
	{
		if (Dx12Framebuffer* fb = m_framebuffers.Get(handle.id))
		{
			for (UINT slot : fb->rtv)
			{
				m_rtvHeap.Free(slot);
			}
			m_dsvHeap.Free(fb->dsv);
			m_framebuffers.Remove(handle.id);
		}
	}

	// --- Frame ---

	void BeginFrame() override
	{
		const glm::ivec2 size = m_window->GetFramebufferSize();
		if (size.x > 0 && size.y > 0 && size != m_size)
		{
			ResizeSwapChain(size);
		}
	}

	void EndFrame() override
	{
		const UINT index = m_swapChain->GetCurrentBackBufferIndex();
		ResourceBarrier(m_backBuffers[index].Get(),
		                m_backState[index],
		                D3D12_RESOURCE_STATE_PRESENT);
		m_backState[index] = D3D12_RESOURCE_STATE_PRESENT;
		m_list->Close();
		ID3D12CommandList* lists[] = {m_list.Get()};
		m_queue->ExecuteCommandLists(1, lists);

		const UINT flags = !m_vsync && m_tearing ? DXGI_PRESENT_ALLOW_TEARING : 0;
		const HRESULT hr = m_swapChain->Present(m_vsync ? 1 : 0, flags);
		if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
		{
			LogError("Direct3D 12: device lost (0x{:08x}, reason 0x{:08x})",
			         unsigned(hr),
			         unsigned(m_device->GetDeviceRemovedReason()));
		}
		m_frames[m_frame].fence = ++m_fenceValue;
		m_queue->Signal(m_fence.Get(), m_fenceValue);

		m_frame = (m_frame + 1) % kFrames;
		WaitFor(m_frames[m_frame].fence);
		RecycleFrame(m_frames[m_frame]);
		m_frames[m_frame].allocator->Reset();
		m_list->Reset(m_frames[m_frame].allocator.Get(), nullptr);
		BeginCommandList();
	}

	glm::ivec2 BackbufferSize() const override { return m_size; }

	void BeginPass(const PassDesc& pass) override
	{
		// Textures sampled by earlier passes may be this pass' targets.
		m_boundTextures.fill(0);
		m_boundSamplers.fill(0);
		m_tablesDirty = true;

		Dx12Framebuffer* fb = m_framebuffers.Get(pass.framebuffer.id);
		m_flipped = fb != nullptr;
		std::array<D3D12_CPU_DESCRIPTOR_HANDLE, 8> rtvs{};
		UINT rtvCount = 0;
		D3D12_CPU_DESCRIPTOR_HANDLE dsv{};
		bool hasDepth = false;
		int width = m_size.x, height = m_size.y;
		m_passColorFormat = DXGI_FORMAT_UNKNOWN;
		m_passDepthFormat = DXGI_FORMAT_UNKNOWN;
		if (fb)
		{
			for (size_t i = 0; i < fb->rtv.size() && rtvCount < rtvs.size(); ++i)
			{
				if (Dx12Texture* t = m_textures.Get(fb->colors[i].id))
				{
					Transition(*t, D3D12_RESOURCE_STATE_RENDER_TARGET);
					if (i == 0)
					{
						m_passColorFormat = GetFormat(t->desc.format).view;
					}
				}
				rtvs[rtvCount++] = m_rtvHeap.Cpu(fb->rtv[i]);
			}
			if (fb->dsv != UINT(-1))
			{
				if (Dx12Texture* t = m_textures.Get(fb->depth.id))
				{
					Transition(*t, D3D12_RESOURCE_STATE_DEPTH_WRITE);
					m_passDepthFormat = GetFormat(t->desc.format).dsv;
				}
				dsv = m_dsvHeap.Cpu(fb->dsv);
				hasDepth = true;
			}
			width = fb->width;
			height = fb->height;
		}
		else
		{
			const UINT index = m_swapChain->GetCurrentBackBufferIndex();
			ResourceBarrier(m_backBuffers[index].Get(),
			                m_backState[index],
			                D3D12_RESOURCE_STATE_RENDER_TARGET);
			m_backState[index] = D3D12_RESOURCE_STATE_RENDER_TARGET;
			rtvs[rtvCount++] = m_rtvHeap.Cpu(m_backRtv[index]);
			dsv = m_dsvHeap.Cpu(m_backDsv);
			hasDepth = true;
			m_passColorFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
			m_passDepthFormat = DXGI_FORMAT_D32_FLOAT;
		}
		m_list->OMSetRenderTargets(rtvCount, rtvs.data(), FALSE, hasDepth ? &dsv : nullptr);
		if (pass.clearColor)
		{
			for (UINT i = 0; i < rtvCount; ++i)
			{
				m_list->ClearRenderTargetView(rtvs[i], &pass.color.x, 0, nullptr);
			}
		}
		if (pass.clearDepth && hasDepth)
		{
			m_list->ClearDepthStencilView(dsv,
			                              D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
			                              pass.depth,
			                              0,
			                              0,
			                              nullptr);
		}

		const Viewport& vp = pass.viewport;
		const int w = vp.width > 0 ? vp.width : width;
		const int h = vp.height > 0 ? vp.height : height;
		m_viewport
		    = {float(vp.x), float(fb ? vp.y : height - (vp.y + h)), float(w), float(h), 0.0f, 1.0f};
		m_scissor = {0, 0, LONG(width), LONG(height)};
		m_list->RSSetViewports(1, &m_viewport);
		m_list->RSSetScissorRects(1, &m_scissor);
		m_currentPso = nullptr;
	}

	void EndPass() override {}

	// --- Commands ---

	void SetPipeline(PipelineHandle handle) override { m_pipelineId = handle.id; }

	void SetVertexBuffer(BufferHandle handle, size_t offset) override
	{
		m_vertexBuffer = handle.id;
		m_vertexOffset = offset;
	}

	void SetIndexBuffer(BufferHandle handle, IndexType type, size_t offset) override
	{
		if (Dx12Buffer* b = m_buffers.Get(handle.id))
		{
			D3D12_INDEX_BUFFER_VIEW v{};
			v.BufferLocation = b->resource->GetGPUVirtualAddress() + offset;
			v.SizeInBytes = UINT(b->size - offset);
			v.Format = type == IndexType::UInt16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
			m_list->IASetIndexBuffer(&v);
		}
	}

	void BindUniformBuffer(uint32_t slot,
	                       BufferHandle handle,
	                       size_t offset,
	                       size_t /*size*/) override
	{
		Dx12Buffer* b = m_buffers.Get(handle.id);
		if (!b || slot >= kSlots)
		{
			return;
		}
		m_uniformAddress[slot] = b->resource->GetGPUVirtualAddress() + offset;
		m_uniformDirty |= 1u << slot;
	}

	void BindStorageBuffer(uint32_t, BufferHandle, size_t, size_t) override
	{
		Unsupported("storage buffers");
	}

	void BindTexture(uint32_t slot, TextureHandle texture, SamplerHandle sampler) override
	{
		if (slot >= kSlots)
		{
			return;
		}
		m_boundTextures[slot] = texture.id;
		m_boundSamplers[slot] = sampler.id;
		m_tablesDirty = true;
	}

	void BindImage(uint32_t, TextureHandle, int, bool) override { Unsupported("storage images"); }

	void Draw(uint32_t vertexCount, uint32_t firstVertex, uint32_t instanceCount) override
	{
		if (PrepareDraw())
		{
			m_list->DrawInstanced(vertexCount, instanceCount, firstVertex, 0);
		}
	}

	void DrawIndexed(uint32_t indexCount,
	                 uint32_t firstIndex,
	                 int32_t baseVertex,
	                 uint32_t instanceCount) override
	{
		if (PrepareDraw())
		{
			m_list->DrawIndexedInstanced(indexCount, instanceCount, firstIndex, baseVertex, 0);
		}
	}

	void SetComputePipeline(ShaderHandle) override { Unsupported("compute shaders"); }
	void Dispatch(uint32_t, uint32_t, uint32_t) override { Unsupported("compute shaders"); }
	void Barrier() override {}

	bool ReadBackbuffer(std::vector<uint8_t>& rgba, int& width, int& height) override
	{
		const UINT index = m_swapChain->GetCurrentBackBufferIndex();
		ID3D12Resource* back = m_backBuffers[index].Get();
		const D3D12_RESOURCE_DESC rd = back->GetDesc();
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
		UINT rows = 0;
		UINT64 rowSize = 0, total = 0;
		m_device->GetCopyableFootprints(&rd, 0, 1, 0, &footprint, &rows, &rowSize, &total);

		ComPtr<ID3D12Resource> readback;
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_READBACK),
		                    BufferResourceDesc(total),
		                    D3D12_RESOURCE_STATE_COPY_DEST,
		                    nullptr,
		                    readback))
		{
			return false;
		}
		const D3D12_RESOURCE_STATES before = m_backState[index];
		ResourceBarrier(back, before, D3D12_RESOURCE_STATE_COPY_SOURCE);
		D3D12_TEXTURE_COPY_LOCATION dst{};
		dst.pResource = readback.Get();
		dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		dst.PlacedFootprint = footprint;
		D3D12_TEXTURE_COPY_LOCATION src{};
		src.pResource = back;
		src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		m_list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
		ResourceBarrier(back, D3D12_RESOURCE_STATE_COPY_SOURCE, before);
		Flush();

		void* mapped = nullptr;
		const D3D12_RANGE range{0, size_t(total)};
		if (FAILED(readback->Map(0, &range, &mapped)))
		{
			return false;
		}
		width = int(rd.Width);
		height = int(rd.Height);
		rgba.resize(size_t(width) * size_t(height) * 4);
		for (int y = 0; y < height; ++y)
		{
			std::memcpy(rgba.data() + size_t(y) * size_t(width) * 4,
			            static_cast<const uint8_t*>(mapped)
			                + size_t(y) * footprint.Footprint.RowPitch,
			            size_t(width) * 4);
		}
		readback->Unmap(0, nullptr);
		return true;
	}

private:
	void Unsupported(const char* what)
	{
		if (!m_warned)
		{
			LogError("Direct3D 12 kernel: {} are not supported", what);
			m_warned = true;
		}
	}

	// --- Helpers for resources and barriers ---

	static D3D12_HEAP_PROPERTIES HeapType(D3D12_HEAP_TYPE type)
	{
		D3D12_HEAP_PROPERTIES p{};
		p.Type = type;
		return p;
	}

	static D3D12_RESOURCE_DESC BufferResourceDesc(UINT64 size)
	{
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Width = size;
		d.Height = 1;
		d.DepthOrArraySize = 1;
		d.MipLevels = 1;
		d.Format = DXGI_FORMAT_UNKNOWN;
		d.SampleDesc = {1, 0};
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		return d;
	}

	bool CreateResource(const D3D12_HEAP_PROPERTIES& heap,
	                    const D3D12_RESOURCE_DESC& desc,
	                    D3D12_RESOURCE_STATES state,
	                    const D3D12_CLEAR_VALUE* clear,
	                    ComPtr<ID3D12Resource>& out)
	{
		return SUCCEEDED(m_device->CreateCommittedResource(&heap,
		                                                   D3D12_HEAP_FLAG_NONE,
		                                                   &desc,
		                                                   state,
		                                                   clear,
		                                                   IID_PPV_ARGS(&out)));
	}

	void ResourceBarrier(ID3D12Resource* resource,
	                     D3D12_RESOURCE_STATES from,
	                     D3D12_RESOURCE_STATES to)
	{
		ResourceBarrierSub(resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to);
	}

	void ResourceBarrierSub(ID3D12Resource* resource,
	                        UINT subresource,
	                        D3D12_RESOURCE_STATES from,
	                        D3D12_RESOURCE_STATES to)
	{
		if (from == to)
		{
			return;
		}
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = resource;
		b.Transition.Subresource = subresource;
		b.Transition.StateBefore = from;
		b.Transition.StateAfter = to;
		m_list->ResourceBarrier(1, &b);
	}

	void Transition(Dx12Texture& t, D3D12_RESOURCE_STATES to)
	{
		ResourceBarrier(t.resource.Get(), t.state, to);
		t.state = to;
	}

	template<typename T>
	void Defer(const ComPtr<T>& object)
	{
		ComPtr<ID3D12Object> base;
		if (object && SUCCEEDED(object.As(&base)))
		{
			m_frames[m_frame].deferred.push_back(std::move(base));
		}
	}

	// Space in the upload ring of the current frame, or a buffer of its own for big requests.
	uint8_t* AllocateUpload(UINT64 size,
	                        UINT64 alignment,
	                        ComPtr<ID3D12Resource>& resource,
	                        UINT64& offset)
	{
		FrameData& f = m_frames[m_frame];
		const UINT64 start = AlignUp<UINT64>(f.uploadOffset, alignment);
		if (start + size <= kUploadRingSize)
		{
			f.uploadOffset = start + size;
			resource = f.uploadRing;
			offset = start;
			return f.uploadMapped + start;
		}
		ComPtr<ID3D12Resource> own;
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_UPLOAD),
		                    BufferResourceDesc(size),
		                    D3D12_RESOURCE_STATE_GENERIC_READ,
		                    nullptr,
		                    own))
		{
			LogError("Direct3D 12: out of upload memory ({} bytes)", size);
			return nullptr;
		}
		void* mapped = nullptr;
		own->Map(0, nullptr, &mapped);
		resource = own;
		offset = 0;
		Defer(own);
		return static_cast<uint8_t*>(mapped);
	}

	void CreateSrv(const Dx12Texture& t, UINT firstMip, int mips, D3D12_CPU_DESCRIPTOR_HANDLE dest)
	{
		D3D12_SHADER_RESOURCE_VIEW_DESC v{};
		v.Format = GetFormat(t.desc.format).view;
		v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		switch (t.desc.type)
		{
		case TextureType::Tex2D:
			v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			v.Texture2D.MostDetailedMip = firstMip;
			v.Texture2D.MipLevels = UINT(mips);
			break;
		case TextureType::Tex2DArray:
			v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
			v.Texture2DArray.MostDetailedMip = firstMip;
			v.Texture2DArray.MipLevels = UINT(mips);
			v.Texture2DArray.ArraySize = UINT(t.layers);
			break;
		case TextureType::Cube:
			v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
			v.TextureCube.MostDetailedMip = firstMip;
			v.TextureCube.MipLevels = UINT(mips);
			break;
		}
		m_device->CreateShaderResourceView(t.resource.Get(), &v, dest);
	}

	// One SRV in the shader-visible ring of the current frame.
	void AllocateRingSet(D3D12_CPU_DESCRIPTOR_HANDLE& cpu, D3D12_GPU_DESCRIPTOR_HANDLE& gpu)
	{
		FrameData& f = m_frames[m_frame];
		if (f.ringUsed >= kRingSets)
		{
			LogError(
				"Direct3D 12: out of shader-visible descriptors, reusing the frame's first ones");
			f.ringUsed = 0;
		}
		const UINT index = f.ringBase + f.ringUsed++ * kSlots;
		cpu = m_ringHeap->GetCPUDescriptorHandleForHeapStart();
		cpu.ptr += SIZE_T(index) * m_srvIncrement;
		gpu = m_ringHeap->GetGPUDescriptorHandleForHeapStart();
		gpu.ptr += UINT64(index) * m_srvIncrement;
	}

	// --- Drawing ---

	bool PrepareDraw()
	{
		Dx12Pipeline* p = m_pipelines.Get(m_pipelineId);
		if (!p)
		{
			return false;
		}
		const PsoKey key{m_flipped, m_passColorFormat, m_passDepthFormat};
		ID3D12PipelineState* pso = nullptr;
		if (auto it = p->states->find(key); it != p->states->end())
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
			(*p->states)[key] = std::move(created);
		}
		if (pso != m_currentPso)
		{
			m_list->SetPipelineState(pso);
			m_currentPso = pso;
		}
		m_list->IASetPrimitiveTopology(
			p->desc.primitive == PrimitiveType::Triangles ? D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
			: p->desc.primitive == PrimitiveType::Lines   ? D3D_PRIMITIVE_TOPOLOGY_LINELIST
			                                              : D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
		if (m_stateDirty)
		{
			m_list->RSSetViewports(1, &m_viewport);
			m_list->RSSetScissorRects(1, &m_scissor);
			m_uniformDirty = 0xff;
			m_tablesDirty = true;
			m_stateDirty = false;
		}
		for (UINT i = 0; i < kSlots; ++i)
		{
			if (m_uniformDirty & (1u << i))
			{
				m_list->SetGraphicsRootConstantBufferView(i, m_uniformAddress[i]);
			}
		}
		m_uniformDirty = 0;
		if (m_tablesDirty)
		{
			BindTables();
			m_tablesDirty = false;
		}
		if (Dx12Buffer* b = m_buffers.Get(m_vertexBuffer))
		{
			D3D12_VERTEX_BUFFER_VIEW v{};
			v.BufferLocation = b->resource->GetGPUVirtualAddress() + m_vertexOffset;
			v.SizeInBytes = UINT(b->size - m_vertexOffset);
			v.StrideInBytes = p->desc.vertexLayout.stride;
			m_list->IASetVertexBuffers(0, 1, &v);
		}
		return true;
	}

	void BindTables()
	{
		D3D12_CPU_DESCRIPTOR_HANDLE srvCpu;
		D3D12_GPU_DESCRIPTOR_HANDLE srvGpu;
		AllocateRingSet(srvCpu, srvGpu);
		std::array<D3D12_CPU_DESCRIPTOR_HANDLE, kSlots> sources{};
		for (UINT i = 0; i < kSlots; ++i)
		{
			Dx12Texture* t = m_textures.Get(m_boundTextures[i]);
			if (t && t->srv != UINT(-1))
			{
				Transition(*t, kSrvState);
				sources[i] = m_srvHeap.Cpu(t->srv);
			}
			else
			{
				sources[i] = m_srvHeap.Cpu(m_nullSrv);
			}
		}
		const UINT sizes[kSlots] = {1, 1, 1, 1, 1, 1, 1, 1};
		const UINT destSize = kSlots;
		m_device->CopyDescriptors(1,
		                          &srvCpu,
		                          &destSize,
		                          kSlots,
		                          sources.data(),
		                          sizes,
		                          D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		m_list->SetGraphicsRootDescriptorTable(8, srvGpu);
		m_list->SetGraphicsRootDescriptorTable(9, SamplerSet());
	}

	// Descriptors of the bound samplers: one block of 8 per distinct combination, kept for good.
	D3D12_GPU_DESCRIPTOR_HANDLE SamplerSet()
	{
		auto found = m_samplerSets.find(m_boundSamplers);
		UINT block = 0;
		if (found != m_samplerSets.end())
		{
			block = found->second;
		}
		else
		{
			if (m_samplerBlocks >= kSamplerHeapSize / kSlots)
			{
				if (!m_warnedSamplers)
				{
					LogError("Direct3D 12: out of sampler descriptors");
					m_warnedSamplers = true;
				}
				block = 0;
			}
			else
			{
				block = m_samplerBlocks++;
				for (UINT i = 0; i < kSlots; ++i)
				{
					const Dx12Sampler* s = m_samplers.Get(m_boundSamplers[i]);
					D3D12_CPU_DESCRIPTOR_HANDLE h = m_samplerHeap
					                                    ->GetCPUDescriptorHandleForHeapStart();
					h.ptr += SIZE_T(block * kSlots + i) * m_samplerIncrement;
					m_device->CreateSampler(s ? &s->desc : &m_defaultSampler, h);
				}
				m_samplerSets[m_boundSamplers] = block;
			}
		}
		D3D12_GPU_DESCRIPTOR_HANDLE h = m_samplerHeap->GetGPUDescriptorHandleForHeapStart();
		h.ptr += UINT64(block * kSlots) * m_samplerIncrement;
		return h;
	}

	ComPtr<ID3D12PipelineState> CreatePso(Dx12Pipeline& p, const PsoKey& key)
	{
		ShaderData& s = *p.shader;
		ComPtr<ID3DBlob>& vs = s.vs[key.flipped ? 1 : 0];
		if (!vs)
		{
			vs = CompileStage(s, ShaderStage::Vertex, true);
			if (!vs)
			{
				return {};
			}
		}
		const PipelineDesc& d = p.desc;
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
		pd.pRootSignature = m_rootSignature.Get();
		pd.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
		pd.PS = {s.ps->GetBufferPointer(), s.ps->GetBufferSize()};
		pd.SampleMask = UINT_MAX;
		pd.InputLayout = {p.elements.data(), UINT(p.elements.size())};
		pd.PrimitiveTopologyType = d.primitive == PrimitiveType::Triangles
		                               ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
		                           : d.primitive == PrimitiveType::Lines
		                               ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
		                               : D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
		if (key.color != DXGI_FORMAT_UNKNOWN)
		{
			pd.NumRenderTargets = 1;
			pd.RTVFormats[0] = key.color;
		}
		pd.DSVFormat = key.depth;
		pd.SampleDesc = {1, 0};

		D3D12_RENDER_TARGET_BLEND_DESC& rt = pd.BlendState.RenderTarget[0];
		rt.RenderTargetWriteMask = d.colorWrite ? D3D12_COLOR_WRITE_ENABLE_ALL : 0;
		rt.SrcBlend = rt.SrcBlendAlpha = D3D12_BLEND_ONE;
		rt.DestBlend = rt.DestBlendAlpha = D3D12_BLEND_ZERO;
		rt.BlendOp = rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
		rt.LogicOp = D3D12_LOGIC_OP_NOOP;
		if (d.blend != BlendMode::Opaque)
		{
			const bool alpha = d.blend == BlendMode::Alpha;
			rt.BlendEnable = TRUE;
			rt.SrcBlend = rt.SrcBlendAlpha = alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_ONE;
			rt.DestBlend = rt.DestBlendAlpha = alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_ONE;
		}
		D3D12_RASTERIZER_DESC& r = pd.RasterizerState;
		r.FillMode = D3D12_FILL_MODE_SOLID;
		r.CullMode = d.cull == CullMode::None   ? D3D12_CULL_MODE_NONE
		             : d.cull == CullMode::Back ? D3D12_CULL_MODE_BACK
		                                        : D3D12_CULL_MODE_FRONT;
		r.FrontCounterClockwise = key.flipped ? FALSE : TRUE;
		r.DepthBias = INT(std::lround(d.depthBiasConstant));
		r.SlopeScaledDepthBias = d.depthBiasSlope;
		r.DepthClipEnable = TRUE;
		D3D12_DEPTH_STENCIL_DESC& ds = pd.DepthStencilState;
		ds.DepthEnable = d.depthTest ? TRUE : FALSE;
		ds.DepthWriteMask = d.depthTest && d.depthWrite ? D3D12_DEPTH_WRITE_MASK_ALL
		                                                : D3D12_DEPTH_WRITE_MASK_ZERO;
		ds.DepthFunc = d.depthTest ? ToD3D(d.depthCompare) : D3D12_COMPARISON_FUNC_ALWAYS;

		ComPtr<ID3D12PipelineState> pso;
		if (FAILED(m_device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso))))
		{
			LogError("Direct3D 12: creating pipeline '{}' failed", d.debugName);
			return {};
		}
		SetName(pso.Get(), d.debugName);
		return pso;
	}

	ID3D12PipelineState* MipPipeline(DXGI_FORMAT format)
	{
		if (auto it = m_mipPso.find(format); it != m_mipPso.end())
		{
			return it->second.Get();
		}
		ComPtr<ID3DBlob> vs, ps, errors;
		const UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
		if (FAILED(D3DCompile(kMipShader,
		                      std::strlen(kMipShader),
		                      "mips",
		                      nullptr,
		                      nullptr,
		                      "VSMain",
		                      "vs_5_1",
		                      flags,
		                      0,
		                      &vs,
		                      &errors))
		    || FAILED(D3DCompile(kMipShader,
		                         std::strlen(kMipShader),
		                         "mips",
		                         nullptr,
		                         nullptr,
		                         "PSMain",
		                         "ps_5_1",
		                         flags,
		                         0,
		                         &ps,
		                         &errors)))
		{
			LogError("Direct3D 12: mip shader: {}",
			         errors ? static_cast<const char*>(errors->GetBufferPointer()) : "?");
			return nullptr;
		}
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
		pd.pRootSignature = m_mipRootSignature.Get();
		pd.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
		pd.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
		pd.SampleMask = UINT_MAX;
		pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
		pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
		pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
		pd.RasterizerState.DepthClipEnable = TRUE;
		pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		pd.NumRenderTargets = 1;
		pd.RTVFormats[0] = format;
		pd.SampleDesc = {1, 0};
		ComPtr<ID3D12PipelineState> pso;
		if (FAILED(m_device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso))))
		{
			LogError("Direct3D 12: mip pipeline failed");
			return nullptr;
		}
		m_mipPso[format] = pso;
		return pso.Get();
	}

	// GLSL -> HLSL -> bytecode (shader model 5.1).
	ComPtr<ID3DBlob> CompileStage(const ShaderData& data, ShaderStage stage, bool flipY)
	{
		const bool vertex = stage == ShaderStage::Vertex;
		std::string hlsl;
		const std::string name = data.name + (vertex ? ".vert" : ".frag")
		                         + (flipY ? " (flipY)" : "");
		if (!TranslateGlslToHlsl(vertex ? data.vertexGlsl : data.fragmentGlsl,
		                         stage,
		                         name,
		                         {.shaderModel = 51, .flipY = flipY},
		                         hlsl))
		{
			return {};
		}
		const UINT flags = m_debug ? D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION
		                           : D3DCOMPILE_OPTIMIZATION_LEVEL3;
		ComPtr<ID3DBlob> code, errors;
		if (FAILED(D3DCompile(hlsl.data(),
		                      hlsl.size(),
		                      name.c_str(),
		                      nullptr,
		                      nullptr,
		                      "main",
		                      vertex ? "vs_5_1" : "ps_5_1",
		                      flags,
		                      0,
		                      &code,
		                      &errors)))
		{
			LogError("Direct3D 12: compiling '{}' failed: {}",
			         name,
			         errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no message");
			return {};
		}
		return code;
	}

	// --- Device, swap chain, synchronization ---

	bool CreateDevice(int gpuIndex)
	{
		if (m_debug)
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
		if (FAILED(CreateDXGIFactory2(m_debug ? DXGI_CREATE_FACTORY_DEBUG : 0,
		                              IID_PPV_ARGS(&m_factory))))
		{
			m_factory.Reset();
			if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&m_factory))))
			{
				LogError("Direct3D 12: cannot create the DXGI factory");
				return false;
			}
		}
		ComPtr<IDXGIAdapter1> adapter;
		for (UINT i = 0;; ++i)
		{
			ComPtr<IDXGIAdapter1> a;
			if (m_factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND)
			{
				break;
			}
			DXGI_ADAPTER_DESC1 ad{};
			a->GetDesc1(&ad);
			LogInfo("GPU {}: {}{}",
			        i,
			        Narrow(ad.Description),
			        (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ? " (software)" : "");
			if (int(i) == gpuIndex)
			{
				adapter = a;
			}
		}
		if (gpuIndex >= 0 && !adapter)
		{
			LogError("Direct3D 12: --gpu {} is out of range", gpuIndex);
			return false;
		}
		if (!adapter)
		{
			m_factory->EnumAdapterByGpuPreference(0,
			                                      DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
			                                      IID_PPV_ARGS(&adapter));
		}
		if (adapter)
		{
			DXGI_ADAPTER_DESC1 ad{};
			adapter->GetDesc1(&ad);
			m_caps.deviceName = Narrow(ad.Description);
		}
		if (FAILED(
				D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&m_device))))
		{
			LogError("Direct3D 12: cannot create the device");
			return false;
		}
		if (m_debug && SUCCEEDED(m_device.As(&m_infoQueue)))
		{
			// Performance hints only: the scene clears with its own colour, not the one given at creation.
			D3D12_MESSAGE_ID hidden[]
			    = {D3D12_MESSAGE_ID_CLEARRENDERTARGETVIEW_MISMATCHINGCLEARVALUE,
			       D3D12_MESSAGE_ID_CLEARDEPTHSTENCILVIEW_MISMATCHINGCLEARVALUE};
			D3D12_INFO_QUEUE_FILTER filter{};
			filter.DenyList.NumIDs = UINT(std::size(hidden));
			filter.DenyList.pIDList = hidden;
			m_infoQueue->AddStorageFilterEntries(&filter);
		}
		D3D12_COMMAND_QUEUE_DESC q{};
		q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		if (FAILED(m_device->CreateCommandQueue(&q, IID_PPV_ARGS(&m_queue))))
		{
			LogError("Direct3D 12: cannot create the command queue");
			return false;
		}
		ComPtr<IDXGIFactory5> factory5;
		BOOL tearing = FALSE;
		if (SUCCEEDED(m_factory.As(&factory5)))
		{
			factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING,
			                              &tearing,
			                              sizeof(tearing));
		}
		m_tearing = tearing != FALSE;
		return true;
	}

	bool CreateObjects()
	{
		if (!m_rtvHeap.Init(m_device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kRtvCapacity)
		    || !m_dsvHeap.Init(m_device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kDsvCapacity)
		    || !m_srvHeap.Init(m_device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSrvCapacity))
		{
			LogError("Direct3D 12: cannot create descriptor heaps");
			return false;
		}
		m_srvIncrement = m_device->GetDescriptorHandleIncrementSize(
			D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		m_samplerIncrement = m_device->GetDescriptorHandleIncrementSize(
			D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

		D3D12_DESCRIPTOR_HEAP_DESC ring{};
		ring.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		ring.NumDescriptors = kFrames * kRingSets * kSlots;
		ring.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		D3D12_DESCRIPTOR_HEAP_DESC samplers{};
		samplers.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
		samplers.NumDescriptors = kSamplerHeapSize;
		samplers.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		if (FAILED(m_device->CreateDescriptorHeap(&ring, IID_PPV_ARGS(&m_ringHeap)))
		    || FAILED(m_device->CreateDescriptorHeap(&samplers, IID_PPV_ARGS(&m_samplerHeap))))
		{
			LogError("Direct3D 12: cannot create shader-visible descriptor heaps");
			return false;
		}
		m_defaultSampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
		m_defaultSampler.AddressU = m_defaultSampler.AddressV = m_defaultSampler.AddressW
		    = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
		m_defaultSampler.MaxAnisotropy = 1;
		m_defaultSampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
		m_defaultSampler.MaxLOD = D3D12_FLOAT32_MAX;

		// Empty SRV for texture slots that are not bound.
		m_nullSrv = m_srvHeap.Allocate();
		D3D12_SHADER_RESOURCE_VIEW_DESC nv{};
		nv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
		nv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		nv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		nv.Texture2D.MipLevels = 1;
		m_device->CreateShaderResourceView(nullptr, &nv, m_srvHeap.Cpu(m_nullSrv));

		if (!CreateRootSignatures())
		{
			return false;
		}

		for (UINT i = 0; i < kFrames; ++i)
		{
			FrameData& f = m_frames[i];
			if (FAILED(m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
			                                            IID_PPV_ARGS(&f.allocator)))
			    || !CreateResource(HeapType(D3D12_HEAP_TYPE_UPLOAD),
			                       BufferResourceDesc(kUploadRingSize),
			                       D3D12_RESOURCE_STATE_GENERIC_READ,
			                       nullptr,
			                       f.uploadRing))
			{
				LogError("Direct3D 12: cannot create frame resources");
				return false;
			}
			void* mapped = nullptr;
			f.uploadRing->Map(0, nullptr, &mapped);
			f.uploadMapped = static_cast<uint8_t*>(mapped);
			f.ringBase = i * kRingSets * kSlots;
		}
		if (FAILED(m_device->CreateCommandList(0,
		                                       D3D12_COMMAND_LIST_TYPE_DIRECT,
		                                       m_frames[0].allocator.Get(),
		                                       nullptr,
		                                       IID_PPV_ARGS(&m_list)))
		    || FAILED(m_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence))))
		{
			LogError("Direct3D 12: cannot create the command list");
			return false;
		}
		m_fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		// A buffer for root CBVs that no draw has set.
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_DEFAULT),
		                    BufferResourceDesc(65536),
		                    D3D12_RESOURCE_STATE_COMMON,
		                    nullptr,
		                    m_dummyConstants))
		{
			return false;
		}
		m_dummyAddress = m_dummyConstants->GetGPUVirtualAddress();
		return true;
	}

	bool CreateRootSignatures()
	{
		// Main: 8 root CBVs, a table of 8 SRVs, a table of 8 samplers.
		std::array<D3D12_ROOT_PARAMETER, 10> params{};
		for (UINT i = 0; i < kSlots; ++i)
		{
			params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
			params[i].Descriptor.ShaderRegister = i;
			params[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
		}
		D3D12_DESCRIPTOR_RANGE srvRange{D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
		                                kSlots,
		                                0,
		                                0,
		                                D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
		D3D12_DESCRIPTOR_RANGE samplerRange{D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
		                                    kSlots,
		                                    0,
		                                    0,
		                                    D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
		params[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[8].DescriptorTable = {1, &srvRange};
		params[8].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
		params[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[9].DescriptorTable = {1, &samplerRange};
		params[9].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
		D3D12_ROOT_SIGNATURE_DESC rs{};
		rs.NumParameters = UINT(params.size());
		rs.pParameters = params.data();
		rs.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
		if (!Serialize(rs, m_rootSignature))
		{
			return false;
		}

		// Mip generation: one SRV and a linear clamp sampler.
		D3D12_DESCRIPTOR_RANGE one{D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
		                           1,
		                           0,
		                           0,
		                           D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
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
		return Serialize(mip, m_mipRootSignature);
	}

	bool Serialize(const D3D12_ROOT_SIGNATURE_DESC& desc, ComPtr<ID3D12RootSignature>& out)
	{
		ComPtr<ID3DBlob> blob, errors;
		if (FAILED(
				D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &errors))
		    || FAILED(m_device->CreateRootSignature(0,
		                                            blob->GetBufferPointer(),
		                                            blob->GetBufferSize(),
		                                            IID_PPV_ARGS(&out))))
		{
			LogError("Direct3D 12: root signature: {}",
			         errors ? static_cast<const char*>(errors->GetBufferPointer()) : "failed");
			return false;
		}
		return true;
	}

	bool CreateSwapChain()
	{
		m_size = glm::max(m_window->GetFramebufferSize(), glm::ivec2(1));
		DXGI_SWAP_CHAIN_DESC1 d{};
		d.Width = UINT(m_size.x);
		d.Height = UINT(m_size.y);
		d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
		d.SampleDesc = {1, 0};
		d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
		d.BufferCount = kFrames;
		d.Scaling = DXGI_SCALING_STRETCH;
		d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
		d.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
		d.Flags = m_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
		ComPtr<IDXGISwapChain1> sc;
		if (FAILED(
				m_factory->CreateSwapChainForHwnd(m_queue.Get(), m_hwnd, &d, nullptr, nullptr, &sc)))
		{
			LogError("Direct3D 12: cannot create the swap chain");
			return false;
		}
		sc.As(&m_swapChain);
		m_factory->MakeWindowAssociation(m_hwnd, DXGI_MWA_NO_ALT_ENTER);
		for (UINT i = 0; i < kFrames; ++i)
		{
			m_backRtv[i] = m_rtvHeap.Allocate();
		}
		m_backDsv = m_dsvHeap.Allocate();
		return CreateBackbufferViews();
	}

	bool CreateBackbufferViews()
	{
		for (UINT i = 0; i < kFrames; ++i)
		{
			if (FAILED(m_swapChain->GetBuffer(i, IID_PPV_ARGS(&m_backBuffers[i]))))
			{
				LogError("Direct3D 12: cannot get the back buffers");
				return false;
			}
			m_device->CreateRenderTargetView(m_backBuffers[i].Get(),
			                                 nullptr,
			                                 m_rtvHeap.Cpu(m_backRtv[i]));
			m_backState[i] = D3D12_RESOURCE_STATE_PRESENT;
		}
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = UINT64(m_size.x);
		d.Height = UINT(m_size.y);
		d.DepthOrArraySize = 1;
		d.MipLevels = 1;
		d.Format = DXGI_FORMAT_D32_FLOAT;
		d.SampleDesc = {1, 0};
		d.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		D3D12_CLEAR_VALUE clear{};
		clear.Format = DXGI_FORMAT_D32_FLOAT;
		clear.DepthStencil = {1.0f, 0};
		if (!CreateResource(HeapType(D3D12_HEAP_TYPE_DEFAULT),
		                    d,
		                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
		                    &clear,
		                    m_backDepth))
		{
			LogError("Direct3D 12: cannot create the back buffer depth");
			return false;
		}
		SetName(m_backDepth.Get(), "back buffer depth");
		m_device->CreateDepthStencilView(m_backDepth.Get(), nullptr, m_dsvHeap.Cpu(m_backDsv));
		return true;
	}

	void ResizeSwapChain(glm::ivec2 size)
	{
		WaitIdle();
		for (auto& b : m_backBuffers)
		{
			b.Reset();
		}
		m_backDepth.Reset();
		m_size = size;
		const HRESULT hr = m_swapChain->ResizeBuffers(0,
		                                              UINT(size.x),
		                                              UINT(size.y),
		                                              DXGI_FORMAT_UNKNOWN,
		                                              m_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
		                                                        : 0);
		if (FAILED(hr))
		{
			LogError("Direct3D 12: ResizeBuffers failed (0x{:08x})", unsigned(hr));
			return;
		}
		CreateBackbufferViews();
	}

	// The command list of the current frame starts with the root signature and heaps set.
	void BeginCommandList()
	{
		ID3D12DescriptorHeap* heaps[] = {m_ringHeap.Get(), m_samplerHeap.Get()};
		m_list->SetDescriptorHeaps(2, heaps);
		m_list->SetGraphicsRootSignature(m_rootSignature.Get());
		for (UINT i = 0; i < kSlots; ++i)
		{
			m_uniformAddress[i] = m_dummyAddress;
		}
		m_uniformDirty = 0xff;
		m_tablesDirty = true;
		m_currentPso = nullptr;
		m_boundTextures.fill(0);
		m_boundSamplers.fill(0);
	}

	void WaitFor(UINT64 value)
	{
		if (m_fence->GetCompletedValue() < value)
		{
			m_fence->SetEventOnCompletion(value, m_fenceEvent);
			WaitForSingleObject(m_fenceEvent, INFINITE);
		}
	}

	void WaitIdle()
	{
		m_queue->Signal(m_fence.Get(), ++m_fenceValue);
		WaitFor(m_fenceValue);
	}

	// Runs what was recorded so far and waits for it.
	void Flush()
	{
		m_list->Close();
		ID3D12CommandList* lists[] = {m_list.Get()};
		m_queue->ExecuteCommandLists(1, lists);
		WaitIdle();
		m_frames[m_frame].allocator->Reset();
		m_list->Reset(m_frames[m_frame].allocator.Get(), nullptr);
		BeginCommandList();
		m_stateDirty = true;
	}

	void RecycleFrame(FrameData& f)
	{
		f.deferred.clear();
		f.uploadOffset = 0;
		f.ringUsed = 0;
	}

	void ReportDebugMessages()
	{
		if (!m_infoQueue)
		{
			return;
		}
		const UINT64 count = m_infoQueue->GetNumStoredMessages();
		UINT64 problems = 0;
		for (UINT64 i = 0; i < count; ++i)
		{
			SIZE_T length = 0;
			m_infoQueue->GetMessage(i, nullptr, &length);
			std::vector<uint8_t> storage(length);
			auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
			if (SUCCEEDED(m_infoQueue->GetMessage(i, message, &length))
			    && message->Severity <= D3D12_MESSAGE_SEVERITY_WARNING)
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

	IWindow* m_window = nullptr;
	HWND m_hwnd = nullptr;
	bool m_debug = false;
	bool m_vsync = true;
	bool m_tearing = false;
	bool m_warned = false;
	bool m_warnedSamplers = false;
	DeviceCaps m_caps;
	glm::ivec2 m_size{1, 1};

	ComPtr<IDXGIFactory6> m_factory;
	ComPtr<ID3D12Device> m_device;
	ComPtr<ID3D12InfoQueue> m_infoQueue;
	ComPtr<ID3D12CommandQueue> m_queue;
	ComPtr<ID3D12GraphicsCommandList> m_list;
	ComPtr<ID3D12Fence> m_fence;
	HANDLE m_fenceEvent = nullptr;
	UINT64 m_fenceValue = 0;
	std::array<FrameData, kFrames> m_frames;
	UINT m_frame = 0;

	ComPtr<IDXGISwapChain3> m_swapChain;
	std::array<ComPtr<ID3D12Resource>, kFrames> m_backBuffers;
	std::array<D3D12_RESOURCE_STATES, kFrames> m_backState{};
	std::array<UINT, kFrames> m_backRtv{};
	UINT m_backDsv = 0;
	ComPtr<ID3D12Resource> m_backDepth;

	DescriptorHeap m_rtvHeap, m_dsvHeap, m_srvHeap;
	UINT m_nullSrv = 0;
	ComPtr<ID3D12DescriptorHeap> m_ringHeap, m_samplerHeap;
	UINT m_srvIncrement = 0, m_samplerIncrement = 0;
	ComPtr<ID3D12RootSignature> m_rootSignature, m_mipRootSignature;
	D3D12_SAMPLER_DESC m_defaultSampler{};
	std::map<std::array<uint32_t, kSlots>, UINT> m_samplerSets;
	UINT m_samplerBlocks = 0;
	std::map<DXGI_FORMAT, ComPtr<ID3D12PipelineState>> m_mipPso;
	ComPtr<ID3D12Resource> m_dummyConstants;
	D3D12_GPU_VIRTUAL_ADDRESS m_dummyAddress = 0;

	HandlePool<Dx12Buffer> m_buffers;
	HandlePool<Dx12Texture> m_textures;
	HandlePool<Dx12Sampler> m_samplers;
	HandlePool<Dx12Shader> m_shaders;
	HandlePool<Dx12Pipeline> m_pipelines;
	HandlePool<Dx12Framebuffer> m_framebuffers;

	// Current command state.
	bool m_flipped = false; // the pass renders to an offscreen target
	bool m_stateDirty = false;
	bool m_tablesDirty = true;
	UINT m_uniformDirty = 0xff;
	DXGI_FORMAT m_passColorFormat = DXGI_FORMAT_UNKNOWN;
	DXGI_FORMAT m_passDepthFormat = DXGI_FORMAT_UNKNOWN;
	D3D12_VIEWPORT m_viewport{};
	D3D12_RECT m_scissor{};
	ID3D12PipelineState* m_currentPso = nullptr;
	std::array<D3D12_GPU_VIRTUAL_ADDRESS, kSlots> m_uniformAddress{};
	std::array<uint32_t, kSlots> m_boundTextures{};
	std::array<uint32_t, kSlots> m_boundSamplers{};
	uint32_t m_pipelineId = 0;
	uint32_t m_vertexBuffer = 0;
	size_t m_vertexOffset = 0;
};

} // namespace

CR_DECLARE_PLUGIN(Render, "dx12", Dx12Device)
