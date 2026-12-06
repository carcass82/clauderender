// Direct3D 11 render kernel ("--render dx11").
//
// Runs the same GLSL shaders as the GL, Vulkan and software kernels: glslang compiles them to SPIR-V,
// SPIRV-Cross (plugins/common_d3d) turns that into HLSL and FXC compiles it to shader model 5.0.
// Keeps the framework's OpenGL conventions so images match the GL kernel:
//   - clip depth -1..1 is remapped to 0..1 in the vertex shader;
//   - offscreen render targets store rows bottom-up: their vertex shaders negate clip y (a second
//     variant, compiled on first use) and the front face flips with it; the back buffer needs neither;
//   - the back buffer is a linear UNORM target (the shaders apply gamma), rows top first.

#include "HlslTranslator.h"

#include <cr/HandlePool.h>
#include <cr/Log.h>
#include <cr/Plugin.h>
#include <cr/RenderDevice.h>

#include <d3d11_1.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <vector>

namespace
{

using namespace cr;
using Microsoft::WRL::ComPtr;

constexpr UINT kMaxSlots = 16; // texture / sampler slots cleared between passes
constexpr UINT kMaxUniformSlots = 8;
constexpr UINT kMaxConstants = 4096; // constants (16 bytes each) one constant buffer view can address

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

void SetDebugName(ID3D11DeviceChild* object, const std::string& name)
{
	if (object && !name.empty())
	{
		object->SetPrivateData(WKPDID_D3DDebugObjectName, UINT(name.size()), name.c_str());
	}
}

void SetDebugName(ID3D11Resource* object, const std::string& name)
{
	if (object && !name.empty())
	{
		object->SetPrivateData(WKPDID_D3DDebugObjectName, UINT(name.size()), name.c_str());
	}
}

struct FormatInfo
{
	DXGI_FORMAT storage; // resource format (typeless for depth)
	DXGI_FORMAT srv;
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

D3D11_COMPARISON_FUNC ToD3D(CompareOp op)
{
	switch (op)
	{
	case CompareOp::Never:
		return D3D11_COMPARISON_NEVER;
	case CompareOp::Less:
		return D3D11_COMPARISON_LESS;
	case CompareOp::LessEqual:
		return D3D11_COMPARISON_LESS_EQUAL;
	case CompareOp::Equal:
		return D3D11_COMPARISON_EQUAL;
	case CompareOp::GreaterEqual:
		return D3D11_COMPARISON_GREATER_EQUAL;
	case CompareOp::Greater:
		return D3D11_COMPARISON_GREATER;
	case CompareOp::NotEqual:
		return D3D11_COMPARISON_NOT_EQUAL;
	case CompareOp::Always:
		return D3D11_COMPARISON_ALWAYS;
	}
	return D3D11_COMPARISON_ALWAYS;
}

D3D11_TEXTURE_ADDRESS_MODE ToD3D(AddressMode mode)
{
	switch (mode)
	{
	case AddressMode::Repeat:
		return D3D11_TEXTURE_ADDRESS_WRAP;
	case AddressMode::ClampToEdge:
		return D3D11_TEXTURE_ADDRESS_CLAMP;
	case AddressMode::ClampToBorder:
		return D3D11_TEXTURE_ADDRESS_BORDER;
	case AddressMode::MirroredRepeat:
		return D3D11_TEXTURE_ADDRESS_MIRROR;
	}
	return D3D11_TEXTURE_ADDRESS_WRAP;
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

D3D11_PRIMITIVE_TOPOLOGY ToD3D(PrimitiveType p)
{
	switch (p)
	{
	case PrimitiveType::Triangles:
		return D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
	case PrimitiveType::Lines:
		return D3D11_PRIMITIVE_TOPOLOGY_LINELIST;
	case PrimitiveType::Points:
		return D3D11_PRIMITIVE_TOPOLOGY_POINTLIST;
	}
	return D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
}

// --- Resources ---------------------------------------------------------------------------------

struct Dx11Buffer
{
	ComPtr<ID3D11Buffer> buffer;
	BufferType type = BufferType::Vertex;
	size_t size = 0;                              // requested size
	UINT width = 0;                               // allocated size
	std::shared_ptr<std::vector<uint8_t>> shadow; // uniform buffers without partial updates
};

struct Dx11Texture
{
	ComPtr<ID3D11Texture2D> texture;
	ComPtr<ID3D11ShaderResourceView> srv;
	TextureDesc desc;
	int mipLevels = 1;
	bool generateMips = false;
};

struct Dx11Sampler
{
	ComPtr<ID3D11SamplerState> state;
};

// GLSL sources and compiled stages. The vertex shader exists in two variants: the second one
// (flipped clip y, for offscreen targets) is compiled the first time it is needed.
struct ShaderData
{
	std::string vertexGlsl, fragmentGlsl, name;
	std::array<ComPtr<ID3D11VertexShader>, 2> vs;
	ComPtr<ID3D11PixelShader> ps;
	ComPtr<ID3DBlob> vsCode; // variant 0: input signature for input layouts
};

struct Dx11Shader
{
	std::shared_ptr<ShaderData> data;
};

struct Dx11Pipeline
{
	PipelineDesc desc;
	std::shared_ptr<ShaderData> shader;
	ComPtr<ID3D11InputLayout> inputLayout;
	ComPtr<ID3D11BlendState> blend;
	ComPtr<ID3D11DepthStencilState> depthStencil;
	std::array<ComPtr<ID3D11RasterizerState>, 2> rasterizer; // [flipped]
	D3D11_PRIMITIVE_TOPOLOGY topology = D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
};

struct Dx11Framebuffer
{
	std::vector<ComPtr<ID3D11RenderTargetView>> colors;
	ComPtr<ID3D11DepthStencilView> depth;
	Format depthFormat = Format::Unknown;
	int width = 0, height = 0;
};

class Dx11Device final : public IRenderDevice
{
public:
	~Dx11Device() override { Shutdown(); }

	GraphicsApi RequiredApi() const override { return GraphicsApi::Direct3D; }

	bool Init(IWindow& window, const DeviceOptions& options) override
	{
		m_window = &window;
		m_debug = options.debug;
		m_vsync = options.vsync;
		m_hwnd = static_cast<HWND>(window.GetNativeWindowHandle());
		if (!m_hwnd)
		{
			LogError("Direct3D 11: the window plugin gives no native window handle");
			return false;
		}
		if (!CreateDevice(options.gpuIndex))
		{
			return false;
		}
		if (!CreateSwapChain())
		{
			return false;
		}
		m_caps.apiName = "Direct3D 11";
		m_caps.rasterization = true;
		m_caps.computeShaders = false;
		m_caps.maxTextureSize = 16384;
		LogInfo("Direct3D 11 device: {} (feature level {}.{})",
		        m_caps.deviceName,
		        int(m_featureLevel) >> 12,
		        (int(m_featureLevel) >> 8) & 0xf);
		return true;
	}

	void Shutdown() override
	{
		if (!m_device)
		{
			return;
		}
		if (m_context)
		{
			m_context->ClearState();
			m_context->Flush();
		}
		ReportDebugMessages();
		m_buffers.Clear();
		m_textures.Clear();
		m_samplers.Clear();
		m_shaders.Clear();
		m_pipelines.Clear();
		m_framebuffers.Clear();
		m_backRtv.Reset();
		m_backDsv.Reset();
		m_backDepth.Reset();
		m_swapChain.Reset();
		m_context1.Reset();
		m_context.Reset();
		m_device1.Reset();
		m_device.Reset();
		m_infoQueue.Reset();
		m_factory.Reset();
	}

	const DeviceCaps& Caps() const override { return m_caps; }
	std::string ShaderLanguage() const override { return "glsl"; }

	// --- Resources ---

	BufferHandle CreateBuffer(const BufferDesc& desc) override
	{
		Dx11Buffer b;
		b.type = desc.type;
		b.size = desc.size;
		if (desc.type == BufferType::Storage)
		{
			LogError("Direct3D 11 kernel: storage buffers are not supported");
			return {};
		}
		D3D11_BUFFER_DESC d{};
		d.Usage = D3D11_USAGE_DEFAULT;
		switch (desc.type)
		{
		case BufferType::Vertex:
			d.BindFlags = D3D11_BIND_VERTEX_BUFFER;
			break;
		case BufferType::Index:
			d.BindFlags = D3D11_BIND_INDEX_BUFFER;
			break;
		default:
			d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
			break;
		}
		// Constant buffers: whole 256-byte blocks, so views with an offset can round their size up.
		b.width = desc.type == BufferType::Uniform
		              ? UINT((std::max<size_t>(desc.size, 1) + 255) & ~size_t(255))
		              : UINT(std::max<size_t>(desc.size, 4));
		d.ByteWidth = b.width;
		std::vector<uint8_t> padded;
		D3D11_SUBRESOURCE_DATA init{};
		if (desc.data)
		{
			padded.assign(b.width, 0);
			std::memcpy(padded.data(), desc.data, desc.size);
			init.pSysMem = padded.data();
		}
		if (FAILED(m_device->CreateBuffer(&d, desc.data ? &init : nullptr, &b.buffer)))
		{
			LogError("Direct3D 11: CreateBuffer '{}' failed", desc.debugName);
			return {};
		}
		if (desc.type == BufferType::Uniform && !m_partialConstantUpdate)
		{
			b.shadow = std::make_shared<std::vector<uint8_t>>(b.width, uint8_t(0));
			if (desc.data)
			{
				std::memcpy(b.shadow->data(), desc.data, desc.size);
			}
		}
		SetDebugName(b.buffer.Get(), desc.debugName);
		return BufferHandle{m_buffers.Add(b)};
	}

	void UpdateBuffer(BufferHandle handle, const void* data, size_t size, size_t offset) override
	{
		Dx11Buffer* b = m_buffers.Get(handle.id);
		if (!b || !data || offset + size > b->width)
		{
			return;
		}
		if (b->shadow)
		{
			// Constant buffers cannot be updated in part on this device: keep a copy, upload all of it.
			std::memcpy(b->shadow->data() + offset, data, size);
			m_context->UpdateSubresource(b->buffer.Get(), 0, nullptr, b->shadow->data(), 0, 0);
			return;
		}
		if (offset == 0 && size == b->width)
		{
			m_context->UpdateSubresource(b->buffer.Get(), 0, nullptr, data, 0, 0);
			return;
		}
		D3D11_BOX box{UINT(offset), 0, 0, UINT(offset + size), 1, 1};
		if (b->type == BufferType::Uniform)
		{
			m_context1
				->UpdateSubresource1(b->buffer.Get(), 0, &box, data, 0, 0, D3D11_COPY_NO_OVERWRITE);
		}
		else
		{
			m_context->UpdateSubresource(b->buffer.Get(), 0, &box, data, 0, 0);
		}
	}

	void DestroyBuffer(BufferHandle handle) override { m_buffers.Remove(handle.id); }

	TextureHandle CreateTexture(const TextureDesc& desc) override
	{
		const FormatInfo f = GetFormat(desc.format);
		if (f.storage == DXGI_FORMAT_UNKNOWN)
		{
			LogError("Direct3D 11: unsupported texture format for '{}'", desc.debugName);
			return {};
		}
		if (desc.usage & TextureUsage_Storage)
		{
			LogError("Direct3D 11 kernel: storage images are not supported");
			return {};
		}
		Dx11Texture t;
		t.desc = desc;
		const bool depth = IsDepthFormat(desc.format);
		const int layers = desc.type == TextureType::Cube ? 6 : std::max(desc.layers, 1);
		t.mipLevels = desc.mipLevels > 0
		                  ? desc.mipLevels
		                  : int(std::bit_width(unsigned(std::max(desc.width, desc.height))));
		t.desc.mipLevels = t.mipLevels;

		D3D11_TEXTURE2D_DESC d{};
		d.Width = UINT(desc.width);
		d.Height = UINT(desc.height);
		d.MipLevels = UINT(t.mipLevels);
		d.ArraySize = UINT(desc.type == TextureType::Tex2D ? 1 : layers);
		d.Format = f.storage;
		d.SampleDesc = {1, 0};
		d.Usage = D3D11_USAGE_DEFAULT;
		if (desc.usage & TextureUsage_Sampled)
		{
			d.BindFlags |= D3D11_BIND_SHADER_RESOURCE;
		}
		if (desc.usage & TextureUsage_RenderTarget)
		{
			d.BindFlags |= depth ? D3D11_BIND_DEPTH_STENCIL : D3D11_BIND_RENDER_TARGET;
		}
		// GenerateMips needs a render target view on the texture.
		if (!depth && t.mipLevels > 1 && (desc.usage & TextureUsage_Sampled))
		{
			d.BindFlags |= D3D11_BIND_RENDER_TARGET;
			d.MiscFlags |= D3D11_RESOURCE_MISC_GENERATE_MIPS;
			t.generateMips = true;
		}
		if (desc.type == TextureType::Cube)
		{
			d.MiscFlags |= D3D11_RESOURCE_MISC_TEXTURECUBE;
		}
		if (FAILED(m_device->CreateTexture2D(&d, nullptr, &t.texture)))
		{
			LogError("Direct3D 11: CreateTexture2D '{}' failed", desc.debugName);
			return {};
		}
		SetDebugName(t.texture.Get(), desc.debugName);

		if (desc.usage & TextureUsage_Sampled)
		{
			D3D11_SHADER_RESOURCE_VIEW_DESC v{};
			v.Format = f.srv;
			switch (desc.type)
			{
			case TextureType::Tex2D:
				v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
				v.Texture2D = {0, UINT(t.mipLevels)};
				break;
			case TextureType::Tex2DArray:
				v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
				v.Texture2DArray = {0, UINT(t.mipLevels), 0, UINT(layers)};
				break;
			case TextureType::Cube:
				v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
				v.TextureCube = {0, UINT(t.mipLevels)};
				break;
			}
			if (FAILED(m_device->CreateShaderResourceView(t.texture.Get(), &v, &t.srv)))
			{
				LogError("Direct3D 11: CreateShaderResourceView '{}' failed", desc.debugName);
				return {};
			}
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
		Dx11Texture* t = m_textures.Get(handle.id);
		if (!t || !data || mip < 0 || mip >= t->mipLevels || layer < 0)
		{
			return;
		}
		const int layers = t->desc.type == TextureType::Cube ? 6 : std::max(t->desc.layers, 1);
		if (layer >= (t->desc.type == TextureType::Tex2D ? 1 : layers))
		{
			return;
		}
		const FormatInfo f = GetFormat(t->desc.format);
		const UINT width = UINT(std::max(t->desc.width >> mip, 1));
		const UINT subresource = UINT(mip + layer * t->mipLevels);
		m_context
			->UpdateSubresource(t->texture.Get(), subresource, nullptr, data, width * f.bytes, 0);
	}

	void GenerateMips(TextureHandle handle) override
	{
		Dx11Texture* t = m_textures.Get(handle.id);
		if (t && t->generateMips && t->srv)
		{
			m_context->GenerateMips(t->srv.Get());
		}
	}

	void DestroyTexture(TextureHandle handle) override { m_textures.Remove(handle.id); }

	SamplerHandle CreateSampler(const SamplerDesc& desc) override
	{
		const bool linearMin = desc.minFilter == Filter::Linear;
		const bool linearMag = desc.magFilter == Filter::Linear;
		const bool linearMip = linearMin
		                       && desc.mipmaps; // GL_LINEAR_MIPMAP_LINEAR / NEAREST_MIPMAP_NEAREST
		const bool aniso = desc.maxAnisotropy > 1.0f && linearMin && linearMag;
		UINT filter = aniso ? 0x55u
		                    : (linearMin ? 0x10u : 0u) | (linearMag ? 0x04u : 0u)
		                          | (linearMip ? 0x01u : 0u);
		if (desc.compare)
		{
			filter |= 0x80u;
		}
		D3D11_SAMPLER_DESC d{};
		d.Filter = D3D11_FILTER(filter);
		d.AddressU = d.AddressV = d.AddressW = ToD3D(desc.address);
		d.MaxAnisotropy = aniso ? UINT(std::clamp(desc.maxAnisotropy, 1.0f, 16.0f)) : 1;
		d.ComparisonFunc = desc.compare ? ToD3D(desc.compareOp) : D3D11_COMPARISON_NEVER;
		for (int i = 0; i < 4; ++i)
		{
			d.BorderColor[i] = desc.borderColor[i];
		}
		d.MinLOD = 0.0f;
		d.MaxLOD = desc.mipmaps ? D3D11_FLOAT32_MAX : 0.0f;
		Dx11Sampler s;
		if (FAILED(m_device->CreateSamplerState(&d, &s.state)))
		{
			LogError("Direct3D 11: CreateSamplerState failed");
			return {};
		}
		return SamplerHandle{m_samplers.Add(s)};
	}

	void DestroySampler(SamplerHandle handle) override { m_samplers.Remove(handle.id); }

	ShaderHandle CreateShader(const ShaderDesc& desc) override
	{
		if (!desc.compute.empty())
		{
			LogError("Direct3D 11 kernel: compute shaders are not supported ('{}')", desc.debugName);
			return {};
		}
		auto data = std::make_shared<ShaderData>();
		data->vertexGlsl = desc.vertex;
		data->fragmentGlsl = desc.fragment;
		data->name = desc.debugName;
		ComPtr<ID3DBlob> vsCode = CompileStage(*data, ShaderStage::Vertex, false);
		ComPtr<ID3DBlob> psCode = CompileStage(*data, ShaderStage::Fragment, false);
		if (!vsCode || !psCode)
		{
			return {};
		}
		if (FAILED(m_device->CreateVertexShader(vsCode->GetBufferPointer(),
		                                        vsCode->GetBufferSize(),
		                                        nullptr,
		                                        &data->vs[0]))
		    || FAILED(m_device->CreatePixelShader(psCode->GetBufferPointer(),
		                                          psCode->GetBufferSize(),
		                                          nullptr,
		                                          &data->ps)))
		{
			LogError("Direct3D 11: creating the shader objects of '{}' failed", desc.debugName);
			return {};
		}
		SetDebugName(data->vs[0].Get(), desc.debugName + " (vs)");
		SetDebugName(data->ps.Get(), desc.debugName + " (ps)");
		data->vsCode = vsCode;
		return ShaderHandle{m_shaders.Add(Dx11Shader{data})};
	}

	void DestroyShader(ShaderHandle handle) override { m_shaders.Remove(handle.id); }

	PipelineHandle CreatePipeline(const PipelineDesc& desc) override
	{
		Dx11Shader* shader = m_shaders.Get(desc.shader.id);
		if (!shader)
		{
			LogError("Direct3D 11: pipeline '{}' without a valid shader", desc.debugName);
			return {};
		}
		Dx11Pipeline p;
		p.desc = desc;
		p.shader = shader->data;
		p.topology = ToD3D(desc.primitive);

		std::vector<D3D11_INPUT_ELEMENT_DESC> elements;
		for (const VertexAttribute& a : desc.vertexLayout.attributes)
		{
			D3D11_INPUT_ELEMENT_DESC e{};
			e.SemanticName = "TEXCOORD";
			e.SemanticIndex = a.location;
			e.Format = ToD3D(a.format);
			e.AlignedByteOffset = a.offset;
			e.InputSlotClass = D3D11_INPUT_PER_VERTEX_DATA;
			elements.push_back(e);
		}
		if (!elements.empty()
		    && FAILED(m_device->CreateInputLayout(elements.data(),
		                                          UINT(elements.size()),
		                                          p.shader->vsCode->GetBufferPointer(),
		                                          p.shader->vsCode->GetBufferSize(),
		                                          &p.inputLayout)))
		{
			LogError("Direct3D 11: input layout of pipeline '{}' does not fit the vertex shader",
			         desc.debugName);
			return {};
		}

		D3D11_BLEND_DESC b{};
		D3D11_RENDER_TARGET_BLEND_DESC& rt = b.RenderTarget[0];
		rt.RenderTargetWriteMask = desc.colorWrite ? D3D11_COLOR_WRITE_ENABLE_ALL : 0;
		if (desc.blend != BlendMode::Opaque)
		{
			const bool alpha = desc.blend == BlendMode::Alpha;
			rt.BlendEnable = TRUE;
			rt.SrcBlend = rt.SrcBlendAlpha = alpha ? D3D11_BLEND_SRC_ALPHA : D3D11_BLEND_ONE;
			rt.DestBlend = rt.DestBlendAlpha = alpha ? D3D11_BLEND_INV_SRC_ALPHA : D3D11_BLEND_ONE;
			rt.BlendOp = rt.BlendOpAlpha = D3D11_BLEND_OP_ADD;
		}
		D3D11_DEPTH_STENCIL_DESC ds{};
		ds.DepthEnable = desc.depthTest ? TRUE : FALSE;
		ds.DepthWriteMask = desc.depthWrite ? D3D11_DEPTH_WRITE_MASK_ALL
		                                    : D3D11_DEPTH_WRITE_MASK_ZERO;
		ds.DepthFunc = ToD3D(desc.depthCompare);
		if (!desc.depthTest)
		{
			// GL: no depth test also means no depth write.
			ds.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
			ds.DepthFunc = D3D11_COMPARISON_ALWAYS;
		}
		if (FAILED(m_device->CreateBlendState(&b, &p.blend))
		    || FAILED(m_device->CreateDepthStencilState(&ds, &p.depthStencil)))
		{
			LogError("Direct3D 11: state objects of pipeline '{}' failed", desc.debugName);
			return {};
		}
		for (int flipped = 0; flipped < 2; ++flipped)
		{
			D3D11_RASTERIZER_DESC r{};
			r.FillMode = D3D11_FILL_SOLID;
			r.CullMode = desc.cull == CullMode::None   ? D3D11_CULL_NONE
			             : desc.cull == CullMode::Back ? D3D11_CULL_BACK
			                                           : D3D11_CULL_FRONT;
			// Flipping clip y reverses the winding: counter-clockwise stays the front face of the GL image.
			r.FrontCounterClockwise = flipped ? FALSE : TRUE;
			r.DepthBias = INT(std::lround(desc.depthBiasConstant));
			r.SlopeScaledDepthBias = desc.depthBiasSlope;
			r.DepthClipEnable = TRUE;
			if (FAILED(m_device->CreateRasterizerState(&r, &p.rasterizer[flipped])))
			{
				LogError("Direct3D 11: rasterizer state of pipeline '{}' failed", desc.debugName);
				return {};
			}
		}
		return PipelineHandle{m_pipelines.Add(p)};
	}

	void DestroyPipeline(PipelineHandle handle) override { m_pipelines.Remove(handle.id); }

	FramebufferHandle CreateFramebuffer(const FramebufferDesc& desc) override
	{
		Dx11Framebuffer fb;
		for (TextureHandle h : desc.colors)
		{
			Dx11Texture* t = m_textures.Get(h.id);
			if (!t)
			{
				return {};
			}
			D3D11_RENDER_TARGET_VIEW_DESC v{};
			v.Format = GetFormat(t->desc.format).srv;
			if (t->desc.type == TextureType::Tex2D)
			{
				v.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
			}
			else
			{
				v.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
				v.Texture2DArray = {0,
				                    0,
				                    UINT(t->desc.type == TextureType::Cube ? 6 : t->desc.layers)};
			}
			ComPtr<ID3D11RenderTargetView> rtv;
			if (FAILED(m_device->CreateRenderTargetView(t->texture.Get(), &v, &rtv)))
			{
				LogError("Direct3D 11: render target view of '{}' failed", desc.debugName);
				return {};
			}
			fb.colors.push_back(rtv);
			fb.width = t->desc.width;
			fb.height = t->desc.height;
		}
		if (Dx11Texture* t = m_textures.Get(desc.depth.id))
		{
			const FormatInfo f = GetFormat(t->desc.format);
			D3D11_DEPTH_STENCIL_VIEW_DESC v{};
			v.Format = f.dsv;
			if (t->desc.type == TextureType::Tex2D)
			{
				v.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
			}
			else
			{
				v.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DARRAY;
				const UINT layers = UINT(t->desc.type == TextureType::Cube ? 6 : t->desc.layers);
				v.Texture2DArray = desc.depthLayer >= 0
				                       ? D3D11_TEX2D_ARRAY_DSV{0, UINT(desc.depthLayer), 1}
				                       : D3D11_TEX2D_ARRAY_DSV{0, 0, layers};
			}
			if (FAILED(m_device->CreateDepthStencilView(t->texture.Get(), &v, &fb.depth)))
			{
				LogError("Direct3D 11: depth view of '{}' failed", desc.debugName);
				return {};
			}
			fb.depthFormat = t->desc.format;
			fb.width = t->desc.width;
			fb.height = t->desc.height;
		}
		return FramebufferHandle{m_framebuffers.Add(fb)};
	}

	void DestroyFramebuffer(FramebufferHandle handle) override { m_framebuffers.Remove(handle.id); }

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
		// Unbind the back buffer so ResizeBuffers (next frame) finds no references.
		m_context->OMSetRenderTargets(0, nullptr, nullptr);
		const UINT flags = !m_vsync && m_tearing ? DXGI_PRESENT_ALLOW_TEARING : 0;
		const HRESULT hr = m_swapChain->Present(m_vsync ? 1 : 0, flags);
		if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
		{
			LogError("Direct3D 11: device lost (0x{:08x}, reason 0x{:08x})",
			         unsigned(hr),
			         unsigned(m_device->GetDeviceRemovedReason()));
		}
	}

	glm::ivec2 BackbufferSize() const override { return m_size; }

	void BeginPass(const PassDesc& pass) override
	{
		// Textures sampled by earlier passes may be this pass' targets.
		std::array<ID3D11ShaderResourceView*, kMaxSlots> noSrv{};
		m_context->PSSetShaderResources(0, kMaxSlots, noSrv.data());
		m_context->VSSetShaderResources(0, kMaxSlots, noSrv.data());

		Dx11Framebuffer* fb = m_framebuffers.Get(pass.framebuffer.id);
		m_flipped = fb != nullptr;
		std::array<ID3D11RenderTargetView*, 8> rtvs{};
		UINT rtvCount = 0;
		ID3D11DepthStencilView* dsv = nullptr;
		bool stencil = false;
		int width = m_size.x, height = m_size.y;
		if (fb)
		{
			for (auto& c : fb->colors)
			{
				if (rtvCount < rtvs.size())
				{
					rtvs[rtvCount++] = c.Get();
				}
			}
			dsv = fb->depth.Get();
			width = fb->width;
			height = fb->height;
			stencil = fb->depthFormat == Format::Depth24Stencil8;
		}
		else
		{
			rtvs[rtvCount++] = m_backRtv.Get();
			dsv = m_backDsv.Get();
		}
		m_context->OMSetRenderTargets(rtvCount, rtvs.data(), dsv);

		if (pass.clearColor)
		{
			for (UINT i = 0; i < rtvCount; ++i)
			{
				m_context->ClearRenderTargetView(rtvs[i], &pass.color.x);
			}
		}
		if (pass.clearDepth && dsv)
		{
			m_context->ClearDepthStencilView(dsv,
			                                 D3D11_CLEAR_DEPTH | (stencil ? D3D11_CLEAR_STENCIL : 0),
			                                 pass.depth,
			                                 0);
		}

		// GL viewports start at the bottom left. Offscreen targets store rows bottom-up, so their y is
		// the row; the back buffer is stored top first.
		const Viewport& vp = pass.viewport;
		const int w = vp.width > 0 ? vp.width : width;
		const int h = vp.height > 0 ? vp.height : height;
		D3D11_VIEWPORT viewport{};
		viewport.TopLeftX = float(vp.x);
		viewport.TopLeftY = float(fb ? vp.y : height - (vp.y + h));
		viewport.Width = float(w);
		viewport.Height = float(h);
		viewport.MaxDepth = 1.0f;
		m_context->RSSetViewports(1, &viewport);
	}

	void EndPass() override {}

	// --- Commands ---

	void SetPipeline(PipelineHandle handle) override
	{
		Dx11Pipeline* p = m_pipelines.Get(handle.id);
		if (!p)
		{
			return;
		}
		m_pipelineId = handle.id;
		ShaderData& s = *p->shader;
		const int variant = m_flipped ? 1 : 0;
		if (!s.vs[variant])
		{
			ComPtr<ID3DBlob> code = CompileStage(s, ShaderStage::Vertex, true);
			if (!code
			    || FAILED(m_device->CreateVertexShader(code->GetBufferPointer(),
			                                           code->GetBufferSize(),
			                                           nullptr,
			                                           &s.vs[variant])))
			{
				return;
			}
			SetDebugName(s.vs[variant].Get(), s.name + " (vs, flipped)");
		}
		m_context->IASetInputLayout(p->inputLayout.Get());
		m_context->IASetPrimitiveTopology(p->topology);
		m_context->VSSetShader(s.vs[variant].Get(), nullptr, 0);
		m_context->PSSetShader(s.ps.Get(), nullptr, 0);
		const float blendFactor[4] = {1, 1, 1, 1};
		m_context->OMSetBlendState(p->blend.Get(), blendFactor, 0xffffffffu);
		m_context->OMSetDepthStencilState(p->depthStencil.Get(), 0);
		m_context->RSSetState(p->rasterizer[variant].Get());
	}

	void SetVertexBuffer(BufferHandle handle, size_t offset) override
	{
		m_vertexBuffer = handle.id;
		m_vertexOffset = offset;
	}

	void SetIndexBuffer(BufferHandle handle, IndexType type, size_t offset) override
	{
		Dx11Buffer* b = m_buffers.Get(handle.id);
		if (b)
		{
			m_context->IASetIndexBuffer(b->buffer.Get(),
			                            type == IndexType::UInt16 ? DXGI_FORMAT_R16_UINT
			                                                      : DXGI_FORMAT_R32_UINT,
			                            UINT(offset));
		}
	}

	void BindUniformBuffer(uint32_t slot, BufferHandle handle, size_t offset, size_t size) override
	{
		Dx11Buffer* b = m_buffers.Get(handle.id);
		if (!b || slot >= kMaxUniformSlots)
		{
			return;
		}
		ID3D11Buffer* buffer = b->buffer.Get();
		if (!m_constantOffsetting)
		{
			m_context->VSSetConstantBuffers(slot, 1, &buffer);
			m_context->PSSetConstantBuffers(slot, 1, &buffer);
			return;
		}
		// Views are in 16-byte constants; offsets and sizes in blocks of 16 constants (256 bytes).
		const size_t first = std::min<size_t>(offset, b->width) & ~size_t(255);
		const size_t remaining = b->width - first;
		size_t bytes = size ? size + (offset - first) : remaining;
		bytes = std::min<size_t>((bytes + 255) & ~size_t(255), remaining);
		const UINT firstConstant = UINT(first / 16);
		const UINT numConstants = UINT(std::min<size_t>(bytes / 16, kMaxConstants));
		m_context1->VSSetConstantBuffers1(slot, 1, &buffer, &firstConstant, &numConstants);
		m_context1->PSSetConstantBuffers1(slot, 1, &buffer, &firstConstant, &numConstants);
	}

	void BindStorageBuffer(uint32_t, BufferHandle, size_t, size_t) override
	{
		Unsupported("storage buffers");
	}

	void BindTexture(uint32_t slot, TextureHandle texture, SamplerHandle sampler) override
	{
		if (slot >= kMaxSlots)
		{
			return;
		}
		Dx11Texture* t = m_textures.Get(texture.id);
		Dx11Sampler* s = m_samplers.Get(sampler.id);
		ID3D11ShaderResourceView* srv = t ? t->srv.Get() : nullptr;
		ID3D11SamplerState* state = s ? s->state.Get() : nullptr;
		m_context->PSSetShaderResources(slot, 1, &srv);
		m_context->PSSetSamplers(slot, 1, &state);
		m_context->VSSetShaderResources(slot, 1, &srv);
		m_context->VSSetSamplers(slot, 1, &state);
	}

	void BindImage(uint32_t, TextureHandle, int, bool) override { Unsupported("storage images"); }

	void Draw(uint32_t vertexCount, uint32_t firstVertex, uint32_t instanceCount) override
	{
		if (ApplyVertexBuffer())
		{
			m_context->DrawInstanced(vertexCount, instanceCount, firstVertex, 0);
		}
	}

	void DrawIndexed(uint32_t indexCount,
	                 uint32_t firstIndex,
	                 int32_t baseVertex,
	                 uint32_t instanceCount) override
	{
		if (ApplyVertexBuffer())
		{
			m_context->DrawIndexedInstanced(indexCount, instanceCount, firstIndex, baseVertex, 0);
		}
	}

	void SetComputePipeline(ShaderHandle) override { Unsupported("compute shaders"); }
	void Dispatch(uint32_t, uint32_t, uint32_t) override { Unsupported("compute shaders"); }
	void Barrier() override {}

	bool ReadBackbuffer(std::vector<uint8_t>& rgba, int& width, int& height) override
	{
		ComPtr<ID3D11Texture2D> back;
		if (FAILED(m_swapChain->GetBuffer(0, IID_PPV_ARGS(&back))))
		{
			return false;
		}
		D3D11_TEXTURE2D_DESC d{};
		back->GetDesc(&d);
		d.Usage = D3D11_USAGE_STAGING;
		d.BindFlags = 0;
		d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
		d.MiscFlags = 0;
		ComPtr<ID3D11Texture2D> staging;
		if (FAILED(m_device->CreateTexture2D(&d, nullptr, &staging)))
		{
			return false;
		}
		m_context->CopyResource(staging.Get(), back.Get());
		D3D11_MAPPED_SUBRESOURCE mapped{};
		if (FAILED(m_context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped)))
		{
			return false;
		}
		width = int(d.Width);
		height = int(d.Height);
		rgba.resize(size_t(width) * size_t(height) * 4);
		for (int y = 0; y < height; ++y)
		{
			std::memcpy(rgba.data() + size_t(y) * size_t(width) * 4,
			            static_cast<const uint8_t*>(mapped.pData) + size_t(y) * mapped.RowPitch,
			            size_t(width) * 4);
		}
		m_context->Unmap(staging.Get(), 0);
		return true;
	}

private:
	void Unsupported(const char* what)
	{
		if (!m_warned)
		{
			LogError("Direct3D 11 kernel: {} are not supported", what);
			m_warned = true;
		}
	}

	bool ApplyVertexBuffer()
	{
		Dx11Pipeline* p = m_pipelines.Get(m_pipelineId);
		if (!p)
		{
			return false;
		}
		if (Dx11Buffer* b = m_buffers.Get(m_vertexBuffer))
		{
			ID3D11Buffer* buffer = b->buffer.Get();
			const UINT stride = p->desc.vertexLayout.stride;
			const UINT offset = UINT(m_vertexOffset);
			m_context->IASetVertexBuffers(0, 1, &buffer, &stride, &offset);
		}
		return true;
	}

	// GLSL -> HLSL -> bytecode.
	ComPtr<ID3DBlob> CompileStage(const ShaderData& data, ShaderStage stage, bool flipY)
	{
		const bool vertex = stage == ShaderStage::Vertex;
		std::string hlsl;
		const std::string name = data.name + (vertex ? ".vert" : ".frag")
		                         + (flipY ? " (flipY)" : "");
		if (!TranslateGlslToHlsl(vertex ? data.vertexGlsl : data.fragmentGlsl,
		                         stage,
		                         name,
		                         {.shaderModel = 50, .flipY = flipY},
		                         hlsl))
		{
			return {};
		}
		const UINT flags = m_debug ? D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION
		                           : D3DCOMPILE_OPTIMIZATION_LEVEL3;
		ComPtr<ID3DBlob> code, errors;
		const HRESULT hr = D3DCompile(hlsl.data(),
		                              hlsl.size(),
		                              name.c_str(),
		                              nullptr,
		                              nullptr,
		                              "main",
		                              vertex ? "vs_5_0" : "ps_5_0",
		                              flags,
		                              0,
		                              &code,
		                              &errors);
		if (FAILED(hr))
		{
			LogError("Direct3D 11: compiling '{}' failed: {}",
			         name,
			         errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no message");
			return {};
		}
		return code;
	}

	bool CreateDevice(int gpuIndex)
	{
		if (FAILED(CreateDXGIFactory2(m_debug ? DXGI_CREATE_FACTORY_DEBUG : 0,
		                              IID_PPV_ARGS(&m_factory))))
		{
			m_factory.Reset();
			if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&m_factory))))
			{
				LogError("Direct3D 11: cannot create the DXGI factory");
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
			LogError("Direct3D 11: --gpu {} is out of range", gpuIndex);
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

		const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
		HRESULT hr = E_FAIL;
		for (int attempt = 0; attempt < 2 && FAILED(hr); ++attempt)
		{
			const bool withDebug = m_debug && attempt == 0;
			hr = D3D11CreateDevice(adapter.Get(),
			                       adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
			                       nullptr,
			                       withDebug ? D3D11_CREATE_DEVICE_DEBUG : 0u,
			                       levels,
			                       UINT(std::size(levels)),
			                       D3D11_SDK_VERSION,
			                       &m_device,
			                       &m_featureLevel,
			                       &m_context);
			if (FAILED(hr) && withDebug)
			{
				LogWarning("Direct3D 11: the debug layer is not installed, running without it");
			}
		}
		if (FAILED(hr))
		{
			LogError("Direct3D 11: cannot create the device (0x{:08x})", unsigned(hr));
			return false;
		}
		if (FAILED(m_device.As(&m_device1)) || FAILED(m_context.As(&m_context1)))
		{
			LogError("Direct3D 11: the Direct3D 11.1 runtime is required");
			return false;
		}
		D3D11_FEATURE_DATA_D3D11_OPTIONS options{};
		if (SUCCEEDED(m_device->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS,
		                                            &options,
		                                            sizeof(options))))
		{
			m_partialConstantUpdate = options.ConstantBufferPartialUpdate != FALSE;
			m_constantOffsetting = options.ConstantBufferOffsetting != FALSE;
		}
		if (!m_constantOffsetting)
		{
			LogWarning("Direct3D 11: constant buffer offsetting is not supported, objects will "
			           "share one transform");
		}
		if (m_debug)
		{
			m_device.As(&m_infoQueue);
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

	bool CreateSwapChain()
	{
		m_size = glm::max(m_window->GetFramebufferSize(), glm::ivec2(1));
		DXGI_SWAP_CHAIN_DESC1 d{};
		d.Width = UINT(m_size.x);
		d.Height = UINT(m_size.y);
		d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
		d.SampleDesc = {1, 0};
		d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
		d.BufferCount = 2;
		d.Scaling = DXGI_SCALING_STRETCH;
		d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
		d.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
		d.Flags = m_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
		ComPtr<IDXGISwapChain1> sc;
		if (FAILED(m_factory
		               ->CreateSwapChainForHwnd(m_device.Get(), m_hwnd, &d, nullptr, nullptr, &sc)))
		{
			LogError("Direct3D 11: cannot create the swap chain");
			return false;
		}
		sc.As(&m_swapChain);
		m_factory->MakeWindowAssociation(m_hwnd, DXGI_MWA_NO_ALT_ENTER);
		return CreateBackbufferViews();
	}

	bool CreateBackbufferViews()
	{
		ComPtr<ID3D11Texture2D> back;
		if (FAILED(m_swapChain->GetBuffer(0, IID_PPV_ARGS(&back)))
		    || FAILED(m_device->CreateRenderTargetView(back.Get(), nullptr, &m_backRtv)))
		{
			LogError("Direct3D 11: cannot create the back buffer view");
			return false;
		}
		D3D11_TEXTURE2D_DESC d{};
		d.Width = UINT(m_size.x);
		d.Height = UINT(m_size.y);
		d.MipLevels = 1;
		d.ArraySize = 1;
		d.Format = DXGI_FORMAT_D32_FLOAT;
		d.SampleDesc = {1, 0};
		d.BindFlags = D3D11_BIND_DEPTH_STENCIL;
		if (FAILED(m_device->CreateTexture2D(&d, nullptr, &m_backDepth))
		    || FAILED(m_device->CreateDepthStencilView(m_backDepth.Get(), nullptr, &m_backDsv)))
		{
			LogError("Direct3D 11: cannot create the back buffer depth");
			return false;
		}
		SetDebugName(m_backDepth.Get(), "back buffer depth");
		return true;
	}

	void ResizeSwapChain(glm::ivec2 size)
	{
		m_context->OMSetRenderTargets(0, nullptr, nullptr);
		m_backRtv.Reset();
		m_backDsv.Reset();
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
			LogError("Direct3D 11: ResizeBuffers failed (0x{:08x})", unsigned(hr));
			return;
		}
		CreateBackbufferViews();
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
			auto* message = reinterpret_cast<D3D11_MESSAGE*>(storage.data());
			if (SUCCEEDED(m_infoQueue->GetMessage(i, message, &length))
			    && message->Severity <= D3D11_MESSAGE_SEVERITY_WARNING)
			{
				++problems;
			}
		}
		LogInfo("Direct3D 11 debug layer: {} errors or warnings", problems);
	}

	IWindow* m_window = nullptr;
	HWND m_hwnd = nullptr;
	bool m_debug = false;
	bool m_vsync = true;
	bool m_tearing = false;
	bool m_partialConstantUpdate = false;
	bool m_constantOffsetting = false;
	bool m_warned = false;
	DeviceCaps m_caps;
	glm::ivec2 m_size{1, 1};
	D3D_FEATURE_LEVEL m_featureLevel = D3D_FEATURE_LEVEL_11_0;

	ComPtr<IDXGIFactory6> m_factory;
	ComPtr<ID3D11Device> m_device;
	ComPtr<ID3D11Device1> m_device1;
	ComPtr<ID3D11DeviceContext> m_context;
	ComPtr<ID3D11DeviceContext1> m_context1;
	ComPtr<ID3D11InfoQueue> m_infoQueue;
	ComPtr<IDXGISwapChain3> m_swapChain;
	ComPtr<ID3D11RenderTargetView> m_backRtv;
	ComPtr<ID3D11Texture2D> m_backDepth;
	ComPtr<ID3D11DepthStencilView> m_backDsv;

	HandlePool<Dx11Buffer> m_buffers;
	HandlePool<Dx11Texture> m_textures;
	HandlePool<Dx11Sampler> m_samplers;
	HandlePool<Dx11Shader> m_shaders;
	HandlePool<Dx11Pipeline> m_pipelines;
	HandlePool<Dx11Framebuffer> m_framebuffers;

	bool m_flipped = false; // the current pass renders to an offscreen target
	uint32_t m_pipelineId = 0;
	uint32_t m_vertexBuffer = 0;
	size_t m_vertexOffset = 0;
};

} // namespace

CR_DECLARE_PLUGIN(Render, "dx11", Dx11Device)
