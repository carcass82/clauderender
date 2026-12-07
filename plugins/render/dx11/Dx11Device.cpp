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
#include <cr/Types.h>
#include <cr/base/Algorithm.h>
#include <cr/base/Containers.h>
#include <cr/base/Math.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>

#include <d3d11_1.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

namespace
{

using namespace cr;
using Microsoft::WRL::ComPtr;

constexpr UINT kMAX_SLOTS = 16; // texture / sampler slots cleared between passes
constexpr UINT kMAX_UNIFORM_SLOTS = 8;
constexpr UINT kMAX_CONSTANTS = 4096; // constants (16 bytes each) one constant buffer view can address

cr::String Narrow(const wchar_t* inText)
{
	const int size = WideCharToMultiByte(CP_UTF8, 0, inText, -1, nullptr, 0, nullptr, nullptr);
	cr::String out(size > 1 ? usize(size - 1) : 0, '\0');
	if (size > 1)
	{
		WideCharToMultiByte(CP_UTF8, 0, inText, -1, out.data(), size, nullptr, nullptr);
	}
	return out;
}

void SetDebugName(ID3D11DeviceChild* inObject, const cr::String& inName)
{
	if (inObject && !inName.empty())
	{
		inObject->SetPrivateData(WKPDID_D3DDebugObjectName, UINT(inName.size()), inName.c_str());
	}
}

void SetDebugName(ID3D11Resource* inObject, const cr::String& inName)
{
	if (inObject && !inName.empty())
	{
		inObject->SetPrivateData(WKPDID_D3DDebugObjectName, UINT(inName.size()), inName.c_str());
	}
}

struct FormatInfo
{
	DXGI_FORMAT Storage; // resource format (typeless for depth)
	DXGI_FORMAT Srv;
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

D3D11_COMPARISON_FUNC ToD3D(CompareOp inOp)
{
	switch (inOp)
	{
	case CompareOp::eNEVER:
		return D3D11_COMPARISON_NEVER;
	case CompareOp::eLESS:
		return D3D11_COMPARISON_LESS;
	case CompareOp::eLESS_EQUAL:
		return D3D11_COMPARISON_LESS_EQUAL;
	case CompareOp::eEQUAL:
		return D3D11_COMPARISON_EQUAL;
	case CompareOp::eGREATER_EQUAL:
		return D3D11_COMPARISON_GREATER_EQUAL;
	case CompareOp::eGREATER:
		return D3D11_COMPARISON_GREATER;
	case CompareOp::eNOT_EQUAL:
		return D3D11_COMPARISON_NOT_EQUAL;
	case CompareOp::eALWAYS:
		return D3D11_COMPARISON_ALWAYS;
	}
	return D3D11_COMPARISON_ALWAYS;
}

D3D11_TEXTURE_ADDRESS_MODE ToD3D(AddressMode inMode)
{
	switch (inMode)
	{
	case AddressMode::eREPEAT:
		return D3D11_TEXTURE_ADDRESS_WRAP;
	case AddressMode::eCLAMP_TO_EDGE:
		return D3D11_TEXTURE_ADDRESS_CLAMP;
	case AddressMode::eCLAMP_TO_BORDER:
		return D3D11_TEXTURE_ADDRESS_BORDER;
	case AddressMode::eMIRRORED_REPEAT:
		return D3D11_TEXTURE_ADDRESS_MIRROR;
	}
	return D3D11_TEXTURE_ADDRESS_WRAP;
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

D3D11_PRIMITIVE_TOPOLOGY ToD3D(PrimitiveType inP)
{
	switch (inP)
	{
	case PrimitiveType::eTRIANGLES:
		return D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
	case PrimitiveType::eLINES:
		return D3D11_PRIMITIVE_TOPOLOGY_LINELIST;
	case PrimitiveType::ePOINTS:
		return D3D11_PRIMITIVE_TOPOLOGY_POINTLIST;
	}
	return D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
}

// --- Resources ---------------------------------------------------------------------------------

struct Dx11Buffer
{
	ComPtr<ID3D11Buffer> Buffer;
	BufferType Type = BufferType::eVERTEX;
	usize Size = 0;                      // requested size
	UINT Width = 0;                      // allocated size
	cr::SharedPtr<cr::Array<u8>> Shadow; // uniform buffers without partial updates
};

struct Dx11Texture
{
	ComPtr<ID3D11Texture2D> Texture;
	ComPtr<ID3D11ShaderResourceView> Srv;
	TextureDesc Desc;
	int MipLevels = 1;
	bool GenerateMips = false;
};

struct Dx11Sampler
{
	ComPtr<ID3D11SamplerState> State;
};

// GLSL sources and compiled stages. The vertex shader exists in two variants: the second one
// (flipped clip y, for offscreen targets) is compiled the first time it is needed.
struct ShaderData
{
	cr::String VertexGlsl, FragmentGlsl, Name;
	cr::StaticArray<ComPtr<ID3D11VertexShader>, 2> Vs;
	ComPtr<ID3D11PixelShader> Ps;
	ComPtr<ID3DBlob> VsCode; // variant 0: input signature for input layouts
};

struct Dx11Shader
{
	cr::SharedPtr<ShaderData> Data;
};

struct Dx11Pipeline
{
	PipelineDesc Desc;
	cr::SharedPtr<ShaderData> Shader;
	ComPtr<ID3D11InputLayout> InputLayout;
	ComPtr<ID3D11BlendState> Blend;
	ComPtr<ID3D11DepthStencilState> DepthStencil;
	cr::StaticArray<ComPtr<ID3D11RasterizerState>, 2> Rasterizer; // [flipped]
	D3D11_PRIMITIVE_TOPOLOGY Topology = D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
};

struct Dx11Framebuffer
{
	cr::Array<ComPtr<ID3D11RenderTargetView>> Colors;
	ComPtr<ID3D11DepthStencilView> Depth;
	PixelFormat DepthFormat = PixelFormat::eUNKNOWN;
	int Width = 0, Height = 0;
};

class Dx11Device final : public IRenderDevice
{
public:
	~Dx11Device() override { Shutdown(); }

	GraphicsApi RequiredApi() const override { return GraphicsApi::eDIRECT3_D; }

	bool Init(IWindow& inWindow, const DeviceOptions& inOptions) override
	{
		Window = &inWindow;
		Debug = inOptions.Debug;
		Vsync = inOptions.Vsync;
		Hwnd = static_cast<HWND>(inWindow.GetNativeWindowHandle());
		if (!Hwnd)
		{
			LogError("Direct3D 11: the window plugin gives no native window handle");
			return false;
		}
		if (!CreateDevice(inOptions.GpuIndex))
		{
			return false;
		}
		if (!CreateSwapChain())
		{
			return false;
		}
		CapsInfo.ApiName = "Direct3D 11";
		CapsInfo.Rasterization = true;
		CapsInfo.ComputeShaders = false;
		CapsInfo.MaxTextureSize = 16384;
		CreateTimers();
		LogInfo("Direct3D 11 device: {} (feature level {}.{})", CapsInfo.DeviceName, int(FeatureLevel) >> 12, (int(FeatureLevel) >> 8) & 0xf);
		return true;
	}

	void Shutdown() override
	{
		if (!Device)
		{
			return;
		}
		if (Context)
		{
			Context->ClearState();
			Context->Flush();
		}
		ReportDebugMessages();
		Buffers.Clear();
		Textures.Clear();
		Samplers.Clear();
		Shaders.Clear();
		Pipelines.Clear();
		Framebuffers.Clear();
		BackRtv.Reset();
		BackDsv.Reset();
		BackDepth.Reset();
		Timers = {};
		SwapChain.Reset();
		Context1.Reset();
		Context.Reset();
		Device1.Reset();
		Device.Reset();
		InfoQueue.Reset();
		Factory.Reset();
	}

	const DeviceCaps& Caps() const override { return CapsInfo; }
	cr::String ShaderLanguage() const override { return "glsl"; }

	// --- Resources ---

	BufferHandle CreateBuffer(const BufferDesc& inDesc) override
	{
		Dx11Buffer b;
		b.Type = inDesc.Type;
		b.Size = inDesc.Size;
		if (inDesc.Type == BufferType::eSTORAGE)
		{
			LogError("Direct3D 11 kernel: storage buffers are not supported");
			return {};
		}
		D3D11_BUFFER_DESC d{};
		d.Usage = D3D11_USAGE_DEFAULT;
		switch (inDesc.Type)
		{
		case BufferType::eVERTEX:
			d.BindFlags = D3D11_BIND_VERTEX_BUFFER;
			break;
		case BufferType::eINDEX:
			d.BindFlags = D3D11_BIND_INDEX_BUFFER;
			break;
		default:
			d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
			break;
		}
		// Constant buffers: whole 256-byte blocks, so views with an offset can round their size up.
		b.Width = inDesc.Type == BufferType::eUNIFORM ? UINT((cr::Max<usize>(inDesc.Size, 1) + 255) & ~usize(255))
		                                              : UINT(cr::Max<usize>(inDesc.Size, 4));
		d.ByteWidth = b.Width;
		cr::Array<u8> padded;
		D3D11_SUBRESOURCE_DATA init{};
		if (inDesc.Data)
		{
			padded.assign(b.Width, 0);
			cr::MemCopy(padded.data(), inDesc.Data, inDesc.Size);
			init.pSysMem = padded.data();
		}
		if (FAILED(Device->CreateBuffer(&d, inDesc.Data ? &init : nullptr, &b.Buffer)))
		{
			LogError("Direct3D 11: CreateBuffer '{}' failed", inDesc.DebugName);
			return {};
		}
		if (inDesc.Type == BufferType::eUNIFORM && !PartialConstantUpdate)
		{
			b.Shadow = cr::MakeShared<cr::Array<u8>>(b.Width, u8(0));
			if (inDesc.Data)
			{
				cr::MemCopy(b.Shadow->data(), inDesc.Data, inDesc.Size);
			}
		}
		SetDebugName(b.Buffer.Get(), inDesc.DebugName);
		return BufferHandle{Buffers.Add(b)};
	}

	void UpdateBuffer(BufferHandle inHandle, const void* inData, usize inSize, usize inOffset) override
	{
		Dx11Buffer* b = Buffers.Get(inHandle.Id);
		if (!b || !inData || inOffset + inSize > b->Width)
		{
			return;
		}
		if (b->Shadow)
		{
			// Constant buffers cannot be updated in part on this device: keep a copy, upload all of it.
			cr::MemCopy(b->Shadow->data() + inOffset, inData, inSize);
			Context->UpdateSubresource(b->Buffer.Get(), 0, nullptr, b->Shadow->data(), 0, 0);
			return;
		}
		if (inOffset == 0 && inSize == b->Width)
		{
			Context->UpdateSubresource(b->Buffer.Get(), 0, nullptr, inData, 0, 0);
			return;
		}
		D3D11_BOX box{UINT(inOffset), 0, 0, UINT(inOffset + inSize), 1, 1};
		if (b->Type == BufferType::eUNIFORM)
		{
			Context1->UpdateSubresource1(b->Buffer.Get(), 0, &box, inData, 0, 0, D3D11_COPY_NO_OVERWRITE);
		}
		else
		{
			Context->UpdateSubresource(b->Buffer.Get(), 0, &box, inData, 0, 0);
		}
	}

	void DestroyBuffer(BufferHandle inHandle) override { Buffers.Remove(inHandle.Id); }

	TextureHandle CreateTexture(const TextureDesc& inDesc) override
	{
		const FormatInfo f = GetFormat(inDesc.Format);
		if (f.Storage == DXGI_FORMAT_UNKNOWN)
		{
			LogError("Direct3D 11: unsupported texture format for '{}'", inDesc.DebugName);
			return {};
		}
		if (HasUsage(inDesc.Usage, TextureUsage::eSTORAGE))
		{
			LogError("Direct3D 11 kernel: storage images are not supported");
			return {};
		}
		Dx11Texture t;
		t.Desc = inDesc;
		const bool depth = IsDepthFormat(inDesc.Format);
		const int layers = inDesc.Type == TextureType::eCUBE ? 6 : cr::Max(inDesc.Layers, 1);
		t.MipLevels = inDesc.MipLevels > 0 ? inDesc.MipLevels : int(cr::BitWidth(unsigned(cr::Max(inDesc.Width, inDesc.Height))));
		t.Desc.MipLevels = t.MipLevels;

		D3D11_TEXTURE2D_DESC d{};
		d.Width = UINT(inDesc.Width);
		d.Height = UINT(inDesc.Height);
		d.MipLevels = UINT(t.MipLevels);
		d.ArraySize = UINT(inDesc.Type == TextureType::eTEX2_D ? 1 : layers);
		d.Format = f.Storage;
		d.SampleDesc = {1, 0};
		d.Usage = D3D11_USAGE_DEFAULT;
		if (HasUsage(inDesc.Usage, TextureUsage::eSAMPLED))
		{
			d.BindFlags |= D3D11_BIND_SHADER_RESOURCE;
		}
		if (HasUsage(inDesc.Usage, TextureUsage::eRENDER_TARGET))
		{
			d.BindFlags |= depth ? D3D11_BIND_DEPTH_STENCIL : D3D11_BIND_RENDER_TARGET;
		}
		// GenerateMips needs a render target view on the texture.
		if (!depth && t.MipLevels > 1 && (HasUsage(inDesc.Usage, TextureUsage::eSAMPLED)))
		{
			d.BindFlags |= D3D11_BIND_RENDER_TARGET;
			d.MiscFlags |= D3D11_RESOURCE_MISC_GENERATE_MIPS;
			t.GenerateMips = true;
		}
		if (inDesc.Type == TextureType::eCUBE)
		{
			d.MiscFlags |= D3D11_RESOURCE_MISC_TEXTURECUBE;
		}
		if (FAILED(Device->CreateTexture2D(&d, nullptr, &t.Texture)))
		{
			LogError("Direct3D 11: CreateTexture2D '{}' failed", inDesc.DebugName);
			return {};
		}
		SetDebugName(t.Texture.Get(), inDesc.DebugName);

		if (HasUsage(inDesc.Usage, TextureUsage::eSAMPLED))
		{
			D3D11_SHADER_RESOURCE_VIEW_DESC v{};
			v.Format = f.Srv;
			switch (inDesc.Type)
			{
			case TextureType::eTEX2_D:
				v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
				v.Texture2D = {0, UINT(t.MipLevels)};
				break;
			case TextureType::eTEX2_D_ARRAY:
				v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
				v.Texture2DArray = {0, UINT(t.MipLevels), 0, UINT(layers)};
				break;
			case TextureType::eCUBE:
				v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
				v.TextureCube = {0, UINT(t.MipLevels)};
				break;
			}
			if (FAILED(Device->CreateShaderResourceView(t.Texture.Get(), &v, &t.Srv)))
			{
				LogError("Direct3D 11: CreateShaderResourceView '{}' failed", inDesc.DebugName);
				return {};
			}
		}
		const TextureHandle handle{Textures.Add(t)};
		if (inDesc.Data)
		{
			UpdateTexture(handle, inDesc.Data, 0, 0);
		}
		return handle;
	}

	void UpdateTexture(TextureHandle inHandle, const void* inData, int inMip, int inLayer) override
	{
		Dx11Texture* t = Textures.Get(inHandle.Id);
		if (!t || !inData || inMip < 0 || inMip >= t->MipLevels || inLayer < 0)
		{
			return;
		}
		const int layers = t->Desc.Type == TextureType::eCUBE ? 6 : cr::Max(t->Desc.Layers, 1);
		if (inLayer >= (t->Desc.Type == TextureType::eTEX2_D ? 1 : layers))
		{
			return;
		}
		const FormatInfo f = GetFormat(t->Desc.Format);
		const UINT width = UINT(cr::Max(t->Desc.Width >> inMip, 1));
		const UINT subresource = UINT(inMip + inLayer * t->MipLevels);
		Context->UpdateSubresource(t->Texture.Get(), subresource, nullptr, inData, width * f.Bytes, 0);
	}

	void GenerateMips(TextureHandle inHandle) override
	{
		Dx11Texture* t = Textures.Get(inHandle.Id);
		if (t && t->GenerateMips && t->Srv)
		{
			Context->GenerateMips(t->Srv.Get());
		}
	}

	void DestroyTexture(TextureHandle inHandle) override { Textures.Remove(inHandle.Id); }

	SamplerHandle CreateSampler(const SamplerDesc& inDesc) override
	{
		const bool linearMin = inDesc.MinFilter == Filter::eLINEAR;
		const bool linearMag = inDesc.MagFilter == Filter::eLINEAR;
		const bool linearMip = linearMin && inDesc.Mipmaps; // GL_LINEAR_MIPMAP_LINEAR / NEAREST_MIPMAP_NEAREST
		const bool aniso = inDesc.MaxAnisotropy > 1.0f && linearMin && linearMag;
		UINT filter = aniso ? 0x55u : (linearMin ? 0x10u : 0u) | (linearMag ? 0x04u : 0u) | (linearMip ? 0x01u : 0u);
		if (inDesc.Compare)
		{
			filter |= 0x80u;
		}
		D3D11_SAMPLER_DESC d{};
		d.Filter = D3D11_FILTER(filter);
		d.AddressU = d.AddressV = d.AddressW = ToD3D(inDesc.Address);
		d.MaxAnisotropy = aniso ? UINT(cr::Clamp(inDesc.MaxAnisotropy, 1.0f, 16.0f)) : 1;
		d.ComparisonFunc = inDesc.Compare ? ToD3D(inDesc.CompareOp) : D3D11_COMPARISON_NEVER;
		for (int i = 0; i < 4; ++i)
		{
			d.BorderColor[i] = inDesc.BorderColor[i];
		}
		d.MinLOD = 0.0f;
		d.MaxLOD = inDesc.Mipmaps ? D3D11_FLOAT32_MAX : 0.0f;
		Dx11Sampler s;
		if (FAILED(Device->CreateSamplerState(&d, &s.State)))
		{
			LogError("Direct3D 11: CreateSamplerState failed");
			return {};
		}
		return SamplerHandle{Samplers.Add(s)};
	}

	void DestroySampler(SamplerHandle inHandle) override { Samplers.Remove(inHandle.Id); }

	ShaderHandle CreateShader(const ShaderDesc& inDesc) override
	{
		if (!inDesc.Compute.empty())
		{
			LogError("Direct3D 11 kernel: compute shaders are not supported ('{}')", inDesc.DebugName);
			return {};
		}
		auto data = cr::MakeShared<ShaderData>();
		data->VertexGlsl = inDesc.Vertex;
		data->FragmentGlsl = inDesc.Fragment;
		data->Name = inDesc.DebugName;
		ComPtr<ID3DBlob> vsCode = CompileStage(*data, ShaderStage::eVERTEX, false);
		ComPtr<ID3DBlob> psCode = CompileStage(*data, ShaderStage::eFRAGMENT, false);
		if (!vsCode || !psCode)
		{
			return {};
		}
		if (FAILED(Device->CreateVertexShader(vsCode->GetBufferPointer(), vsCode->GetBufferSize(), nullptr, &data->Vs[0]))
		    || FAILED(Device->CreatePixelShader(psCode->GetBufferPointer(), psCode->GetBufferSize(), nullptr, &data->Ps)))
		{
			LogError("Direct3D 11: creating the shader objects of '{}' failed", inDesc.DebugName);
			return {};
		}
		SetDebugName(data->Vs[0].Get(), inDesc.DebugName + " (vs)");
		SetDebugName(data->Ps.Get(), inDesc.DebugName + " (ps)");
		data->VsCode = vsCode;
		return ShaderHandle{Shaders.Add(Dx11Shader{data})};
	}

	void DestroyShader(ShaderHandle inHandle) override { Shaders.Remove(inHandle.Id); }

	PipelineHandle CreatePipeline(const PipelineDesc& inDesc) override
	{
		Dx11Shader* shader = Shaders.Get(inDesc.Shader.Id);
		if (!shader)
		{
			LogError("Direct3D 11: pipeline '{}' without a valid shader", inDesc.DebugName);
			return {};
		}
		Dx11Pipeline p;
		p.Desc = inDesc;
		p.Shader = shader->Data;
		p.Topology = ToD3D(inDesc.Primitive);

		cr::Array<D3D11_INPUT_ELEMENT_DESC> elements;
		for (const VertexAttribute& a : inDesc.VertexLayout.Attributes)
		{
			D3D11_INPUT_ELEMENT_DESC e{};
			e.SemanticName = "TEXCOORD";
			e.SemanticIndex = a.Location;
			e.Format = ToD3D(a.Format);
			e.AlignedByteOffset = a.Offset;
			e.InputSlotClass = D3D11_INPUT_PER_VERTEX_DATA;
			elements.push_back(e);
		}
		if (!elements.empty()
		    && FAILED(Device->CreateInputLayout(elements.data(),
		                                        UINT(elements.size()),
		                                        p.Shader->VsCode->GetBufferPointer(),
		                                        p.Shader->VsCode->GetBufferSize(),
		                                        &p.InputLayout)))
		{
			LogError("Direct3D 11: input layout of pipeline '{}' does not fit the vertex shader", inDesc.DebugName);
			return {};
		}

		D3D11_BLEND_DESC b{};
		D3D11_RENDER_TARGET_BLEND_DESC& rt = b.RenderTarget[0];
		rt.RenderTargetWriteMask = inDesc.ColorWrite ? D3D11_COLOR_WRITE_ENABLE_ALL : 0;
		if (inDesc.Blend != BlendMode::eOPAQUE)
		{
			const bool alpha = inDesc.Blend == BlendMode::eALPHA;
			rt.BlendEnable = TRUE;
			rt.SrcBlend = alpha ? D3D11_BLEND_SRC_ALPHA : D3D11_BLEND_ONE;
			rt.SrcBlendAlpha = D3D11_BLEND_ONE;
			rt.DestBlend = rt.DestBlendAlpha = alpha ? D3D11_BLEND_INV_SRC_ALPHA : D3D11_BLEND_ONE;
			rt.BlendOp = rt.BlendOpAlpha = D3D11_BLEND_OP_ADD;
		}
		D3D11_DEPTH_STENCIL_DESC ds{};
		ds.DepthEnable = inDesc.DepthTest ? TRUE : FALSE;
		ds.DepthWriteMask = inDesc.DepthWrite ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO;
		ds.DepthFunc = ToD3D(inDesc.DepthCompare);
		if (!inDesc.DepthTest)
		{
			// GL: no depth test also means no depth write.
			ds.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
			ds.DepthFunc = D3D11_COMPARISON_ALWAYS;
		}
		if (FAILED(Device->CreateBlendState(&b, &p.Blend)) || FAILED(Device->CreateDepthStencilState(&ds, &p.DepthStencil)))
		{
			LogError("Direct3D 11: state objects of pipeline '{}' failed", inDesc.DebugName);
			return {};
		}
		for (int flipped = 0; flipped < 2; ++flipped)
		{
			D3D11_RASTERIZER_DESC r{};
			r.FillMode = D3D11_FILL_SOLID;
			r.CullMode = inDesc.Cull == CullMode::eNONE ? D3D11_CULL_NONE : inDesc.Cull == CullMode::eBACK ? D3D11_CULL_BACK : D3D11_CULL_FRONT;
			// Flipping clip y reverses the winding: counter-clockwise stays the front face of the GL image.
			r.FrontCounterClockwise = flipped ? FALSE : TRUE;
			r.DepthBias = INT(cr::LRound(inDesc.DepthBiasConstant));
			r.SlopeScaledDepthBias = inDesc.DepthBiasSlope;
			r.DepthClipEnable = TRUE;
			r.ScissorEnable = TRUE; // the whole target unless SetScissor() narrows it
			if (FAILED(Device->CreateRasterizerState(&r, &p.Rasterizer[flipped])))
			{
				LogError("Direct3D 11: rasterizer state of pipeline '{}' failed", inDesc.DebugName);
				return {};
			}
		}
		return PipelineHandle{Pipelines.Add(p)};
	}

	void DestroyPipeline(PipelineHandle inHandle) override { Pipelines.Remove(inHandle.Id); }

	FramebufferHandle CreateFramebuffer(const FramebufferDesc& inDesc) override
	{
		Dx11Framebuffer fb;
		for (TextureHandle h : inDesc.Colors)
		{
			Dx11Texture* t = Textures.Get(h.Id);
			if (!t)
			{
				return {};
			}
			D3D11_RENDER_TARGET_VIEW_DESC v{};
			v.Format = GetFormat(t->Desc.Format).Srv;
			if (t->Desc.Type == TextureType::eTEX2_D)
			{
				v.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
			}
			else
			{
				v.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
				v.Texture2DArray = {0, 0, UINT(t->Desc.Type == TextureType::eCUBE ? 6 : t->Desc.Layers)};
			}
			ComPtr<ID3D11RenderTargetView> rtv;
			if (FAILED(Device->CreateRenderTargetView(t->Texture.Get(), &v, &rtv)))
			{
				LogError("Direct3D 11: render target view of '{}' failed", inDesc.DebugName);
				return {};
			}
			fb.Colors.push_back(rtv);
			fb.Width = t->Desc.Width;
			fb.Height = t->Desc.Height;
		}
		if (Dx11Texture* t = Textures.Get(inDesc.Depth.Id))
		{
			const FormatInfo f = GetFormat(t->Desc.Format);
			D3D11_DEPTH_STENCIL_VIEW_DESC v{};
			v.Format = f.Dsv;
			if (t->Desc.Type == TextureType::eTEX2_D)
			{
				v.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
			}
			else
			{
				v.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DARRAY;
				const UINT layers = UINT(t->Desc.Type == TextureType::eCUBE ? 6 : t->Desc.Layers);
				v.Texture2DArray = inDesc.DepthLayer >= 0 ? D3D11_TEX2D_ARRAY_DSV{0, UINT(inDesc.DepthLayer), 1}
				                                          : D3D11_TEX2D_ARRAY_DSV{0, 0, layers};
			}
			if (FAILED(Device->CreateDepthStencilView(t->Texture.Get(), &v, &fb.Depth)))
			{
				LogError("Direct3D 11: depth view of '{}' failed", inDesc.DebugName);
				return {};
			}
			fb.DepthFormat = t->Desc.Format;
			fb.Width = t->Desc.Width;
			fb.Height = t->Desc.Height;
		}
		return FramebufferHandle{Framebuffers.Add(fb)};
	}

	void DestroyFramebuffer(FramebufferHandle inHandle) override { Framebuffers.Remove(inHandle.Id); }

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
		// Unbind the back buffer so ResizeBuffers (next frame) finds no references.
		Context->OMSetRenderTargets(0, nullptr, nullptr);
		const UINT flags = !Vsync && Tearing ? DXGI_PRESENT_ALLOW_TEARING : 0;
		const HRESULT hr = SwapChain->Present(Vsync ? 1 : 0, flags);
		if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
		{
			LogError("Direct3D 11: device lost (0x{:08x}, reason 0x{:08x})", unsigned(hr), unsigned(Device->GetDeviceRemovedReason()));
		}
	}

	cr::Int2 BackbufferSize() const override { return Size; }

	// Query sets used in turn, so reading one never waits for the GPU.
	void BeginGpuTimer() override
	{
		for (int i = 0; i < kTIMERS; ++i)
		{
			CollectTimer((Timer + i) % kTIMERS); // oldest first: the newest result wins
		}
		TimerQueries& t = Timers[Timer];
		TimerOpen = t.Disjoint && !t.Pending;
		if (TimerOpen)
		{
			Context->Begin(t.Disjoint.Get());
			Context->End(t.Begin.Get());
		}
	}

	void EndGpuTimer() override
	{
		if (TimerOpen)
		{
			TimerQueries& t = Timers[Timer];
			Context->End(t.End.Get());
			Context->End(t.Disjoint.Get());
			t.Pending = true;
			Timer = (Timer + 1) % kTIMERS;
			TimerOpen = false;
		}
	}

	float GpuTimeMs() const override { return GpuMs; }

	void BeginPass(const PassDesc& inPass) override
	{
		// Textures sampled by earlier passes may be this pass' targets.
		cr::StaticArray<ID3D11ShaderResourceView*, kMAX_SLOTS> noSrv{};
		Context->PSSetShaderResources(0, kMAX_SLOTS, noSrv.data());
		Context->VSSetShaderResources(0, kMAX_SLOTS, noSrv.data());

		Dx11Framebuffer* fb = Framebuffers.Get(inPass.Framebuffer.Id);
		Flipped = fb != nullptr;
		cr::StaticArray<ID3D11RenderTargetView*, 8> rtvs{};
		UINT rtvCount = 0;
		ID3D11DepthStencilView* dsv = nullptr;
		bool stencil = false;
		int width = Size.x, height = Size.y;
		if (fb)
		{
			for (auto& c : fb->Colors)
			{
				if (rtvCount < rtvs.size())
				{
					rtvs[rtvCount++] = c.Get();
				}
			}
			dsv = fb->Depth.Get();
			width = fb->Width;
			height = fb->Height;
			stencil = fb->DepthFormat == PixelFormat::eDEPTH24_STENCIL8;
		}
		else
		{
			rtvs[rtvCount++] = BackRtv.Get();
			dsv = BackDsv.Get();
		}
		Context->OMSetRenderTargets(rtvCount, rtvs.data(), dsv);

		if (inPass.ClearColor)
		{
			for (UINT i = 0; i < rtvCount; ++i)
			{
				Context->ClearRenderTargetView(rtvs[i], &inPass.Color.x);
			}
		}
		if (inPass.ClearDepth && dsv)
		{
			Context->ClearDepthStencilView(dsv, D3D11_CLEAR_DEPTH | (stencil ? D3D11_CLEAR_STENCIL : 0), inPass.Depth, 0);
		}

		// GL viewports start at the bottom left. Offscreen targets store rows bottom-up, so their y is
		// the row; the back buffer is stored top first.
		const Viewport& vp = inPass.Viewport;
		const int w = vp.Width > 0 ? vp.Width : width;
		const int h = vp.Height > 0 ? vp.Height : height;
		D3D11_VIEWPORT viewport{};
		viewport.TopLeftX = float(vp.X);
		viewport.TopLeftY = float(fb ? vp.Y : height - (vp.Y + h));
		viewport.Width = float(w);
		viewport.Height = float(h);
		viewport.MaxDepth = 1.0f;
		Context->RSSetViewports(1, &viewport);
		PassHeight = height;
		const D3D11_RECT whole{0, 0, LONG(width), LONG(height)};
		Context->RSSetScissorRects(1, &whole);
	}

	void SetScissor(int inX, int inY, int inWidth, int inHeight) override
	{
		const int top = Flipped ? inY : PassHeight - (inY + inHeight); // rows as the viewport's
		const D3D11_RECT rect{inX, top, inX + inWidth, top + inHeight};
		Context->RSSetScissorRects(1, &rect);
	}

	void EndPass() override {}

	// --- Commands ---

	void SetPipeline(PipelineHandle inHandle) override
	{
		Dx11Pipeline* p = Pipelines.Get(inHandle.Id);
		if (!p)
		{
			return;
		}
		PipelineId = inHandle.Id;
		ShaderData& s = *p->Shader;
		const int variant = Flipped ? 1 : 0;
		if (!s.Vs[variant])
		{
			ComPtr<ID3DBlob> code = CompileStage(s, ShaderStage::eVERTEX, true);
			if (!code || FAILED(Device->CreateVertexShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &s.Vs[variant])))
			{
				return;
			}
			SetDebugName(s.Vs[variant].Get(), s.Name + " (vs, flipped)");
		}
		Context->IASetInputLayout(p->InputLayout.Get());
		Context->IASetPrimitiveTopology(p->Topology);
		Context->VSSetShader(s.Vs[variant].Get(), nullptr, 0);
		Context->PSSetShader(s.Ps.Get(), nullptr, 0);
		const float blendFactor[4] = {1, 1, 1, 1};
		Context->OMSetBlendState(p->Blend.Get(), blendFactor, 0xffffffffu);
		Context->OMSetDepthStencilState(p->DepthStencil.Get(), 0);
		Context->RSSetState(p->Rasterizer[variant].Get());
	}

	void SetVertexBuffer(BufferHandle inHandle, usize inOffset) override
	{
		VertexBuffer = inHandle.Id;
		VertexOffset = inOffset;
	}

	void SetIndexBuffer(BufferHandle inHandle, IndexType inType, usize inOffset) override
	{
		Dx11Buffer* b = Buffers.Get(inHandle.Id);
		if (b)
		{
			Context->IASetIndexBuffer(b->Buffer.Get(), inType == IndexType::eU_INT16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT, UINT(inOffset));
		}
	}

	void BindUniformBuffer(u32 inSlot, BufferHandle inHandle, usize inOffset, usize inSize) override
	{
		Dx11Buffer* b = Buffers.Get(inHandle.Id);
		if (!b || inSlot >= kMAX_UNIFORM_SLOTS)
		{
			return;
		}
		ID3D11Buffer* buffer = b->Buffer.Get();
		if (!ConstantOffsetting)
		{
			Context->VSSetConstantBuffers(inSlot, 1, &buffer);
			Context->PSSetConstantBuffers(inSlot, 1, &buffer);
			return;
		}
		// Views are in 16-byte constants; offsets and sizes in blocks of 16 constants (256 bytes).
		const usize first = cr::Min<usize>(inOffset, b->Width) & ~usize(255);
		const usize remaining = b->Width - first;
		usize bytes = inSize ? inSize + (inOffset - first) : remaining;
		bytes = cr::Min<usize>((bytes + 255) & ~usize(255), remaining);
		const UINT firstConstant = UINT(first / 16);
		const UINT numConstants = UINT(cr::Min<usize>(bytes / 16, kMAX_CONSTANTS));
		Context1->VSSetConstantBuffers1(inSlot, 1, &buffer, &firstConstant, &numConstants);
		Context1->PSSetConstantBuffers1(inSlot, 1, &buffer, &firstConstant, &numConstants);
	}

	void BindStorageBuffer(u32, BufferHandle, usize, usize) override { Unsupported("storage buffers"); }

	void BindTexture(u32 inSlot, TextureHandle inTexture, SamplerHandle inSampler) override
	{
		if (inSlot >= kMAX_SLOTS)
		{
			return;
		}
		Dx11Texture* t = Textures.Get(inTexture.Id);
		Dx11Sampler* s = Samplers.Get(inSampler.Id);
		ID3D11ShaderResourceView* srv = t ? t->Srv.Get() : nullptr;
		ID3D11SamplerState* state = s ? s->State.Get() : nullptr;
		Context->PSSetShaderResources(inSlot, 1, &srv);
		Context->PSSetSamplers(inSlot, 1, &state);
		Context->VSSetShaderResources(inSlot, 1, &srv);
		Context->VSSetSamplers(inSlot, 1, &state);
	}

	void BindImage(u32, TextureHandle, int, bool) override { Unsupported("storage images"); }

	void Draw(u32 inVertexCount, u32 inFirstVertex, u32 inInstanceCount) override
	{
		if (ApplyVertexBuffer())
		{
			Context->DrawInstanced(inVertexCount, inInstanceCount, inFirstVertex, 0);
		}
	}

	void DrawIndexed(u32 inIndexCount, u32 inFirstIndex, i32 inBaseVertex, u32 inInstanceCount) override
	{
		if (ApplyVertexBuffer())
		{
			Context->DrawIndexedInstanced(inIndexCount, inInstanceCount, inFirstIndex, inBaseVertex, 0);
		}
	}

	void SetComputePipeline(ShaderHandle) override { Unsupported("compute shaders"); }
	void Dispatch(u32, u32, u32) override { Unsupported("compute shaders"); }
	void Barrier() override {}

	bool ReadBackbuffer(cr::Array<u8>& outRgba, int& outWidth, int& outHeight) override
	{
		ComPtr<ID3D11Texture2D> back;
		if (FAILED(SwapChain->GetBuffer(0, IID_PPV_ARGS(&back))))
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
		if (FAILED(Device->CreateTexture2D(&d, nullptr, &staging)))
		{
			return false;
		}
		Context->CopyResource(staging.Get(), back.Get());
		D3D11_MAPPED_SUBRESOURCE mapped{};
		if (FAILED(Context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped)))
		{
			return false;
		}
		outWidth = int(d.Width);
		outHeight = int(d.Height);
		outRgba.resize(usize(outWidth) * usize(outHeight) * 4);
		for (int y = 0; y < outHeight; ++y)
		{
			cr::MemCopy(outRgba.data() + usize(y) * usize(outWidth) * 4,
			            static_cast<const u8*>(mapped.pData) + usize(y) * mapped.RowPitch,
			            usize(outWidth) * 4);
		}
		Context->Unmap(staging.Get(), 0);
		return true;
	}

private:
	void Unsupported(const char* inWhat)
	{
		if (!Warned)
		{
			LogError("Direct3D 11 kernel: {} are not supported", inWhat);
			Warned = true;
		}
	}

	bool ApplyVertexBuffer()
	{
		Dx11Pipeline* p = Pipelines.Get(PipelineId);
		if (!p)
		{
			return false;
		}
		if (Dx11Buffer* b = Buffers.Get(VertexBuffer))
		{
			ID3D11Buffer* buffer = b->Buffer.Get();
			const UINT stride = p->Desc.VertexLayout.Stride;
			const UINT offset = UINT(VertexOffset);
			Context->IASetVertexBuffers(0, 1, &buffer, &stride, &offset);
		}
		return true;
	}

	// GLSL -> HLSL -> bytecode.
	ComPtr<ID3DBlob> CompileStage(const ShaderData& inData, ShaderStage inStage, bool inFlipY)
	{
		const bool vertex = inStage == ShaderStage::eVERTEX;
		cr::String hlsl;
		const cr::String name = inData.Name + (vertex ? ".vert" : ".frag") + (inFlipY ? " (flipY)" : "");
		if (!TranslateGlslToHlsl(vertex ? inData.VertexGlsl : inData.FragmentGlsl, inStage, name, {.ShaderModel = 50, .FlipY = inFlipY}, hlsl))
		{
			return {};
		}
		const UINT flags = Debug ? D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION : D3DCOMPILE_OPTIMIZATION_LEVEL3;
		ComPtr<ID3DBlob> code, errors;
		const HRESULT hr
		    = D3DCompile(hlsl.data(), hlsl.size(), name.c_str(), nullptr, nullptr, "main", vertex ? "vs_5_0" : "ps_5_0", flags, 0, &code, &errors);
		if (FAILED(hr))
		{
			LogError("Direct3D 11: compiling '{}' failed: {}", name, errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no message");
			return {};
		}
		return code;
	}

	bool CreateDevice(int inGpuIndex)
	{
		if (FAILED(CreateDXGIFactory2(Debug ? DXGI_CREATE_FACTORY_DEBUG : 0, IID_PPV_ARGS(&Factory))))
		{
			Factory.Reset();
			if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&Factory))))
			{
				LogError("Direct3D 11: cannot create the DXGI factory");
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
			if (int(i) == inGpuIndex)
			{
				adapter = a;
			}
		}
		if (inGpuIndex >= 0 && !adapter)
		{
			LogError("Direct3D 11: --gpu {} is out of range", inGpuIndex);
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

		const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
		HRESULT hr = E_FAIL;
		for (int attempt = 0; attempt < 2 && FAILED(hr); ++attempt)
		{
			const bool withDebug = Debug && attempt == 0;
			hr = D3D11CreateDevice(adapter.Get(),
			                       adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
			                       nullptr,
			                       withDebug ? D3D11_CREATE_DEVICE_DEBUG : 0u,
			                       levels,
			                       UINT(cr::Size(levels)),
			                       D3D11_SDK_VERSION,
			                       &Device,
			                       &FeatureLevel,
			                       &Context);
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
		if (FAILED(Device.As(&Device1)) || FAILED(Context.As(&Context1)))
		{
			LogError("Direct3D 11: the Direct3D 11.1 runtime is required");
			return false;
		}
		D3D11_FEATURE_DATA_D3D11_OPTIONS options{};
		if (SUCCEEDED(Device->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS, &options, sizeof(options))))
		{
			PartialConstantUpdate = options.ConstantBufferPartialUpdate != FALSE;
			ConstantOffsetting = options.ConstantBufferOffsetting != FALSE;
		}
		if (!ConstantOffsetting)
		{
			LogWarning("Direct3D 11: constant buffer offsetting is not supported, objects will "
			           "share one transform");
		}
		if (Debug)
		{
			Device.As(&InfoQueue);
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

	bool CreateSwapChain()
	{
		Size = cr::Max(Window->GetFramebufferSize(), cr::Int2(1));
		DXGI_SWAP_CHAIN_DESC1 d{};
		d.Width = UINT(Size.x);
		d.Height = UINT(Size.y);
		d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
		d.SampleDesc = {1, 0};
		d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
		d.BufferCount = 2;
		d.Scaling = DXGI_SCALING_STRETCH;
		d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
		d.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
		d.Flags = Tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
		ComPtr<IDXGISwapChain1> sc;
		if (FAILED(Factory->CreateSwapChainForHwnd(Device.Get(), Hwnd, &d, nullptr, nullptr, &sc)))
		{
			LogError("Direct3D 11: cannot create the swap chain");
			return false;
		}
		sc.As(&SwapChain);
		Factory->MakeWindowAssociation(Hwnd, DXGI_MWA_NO_ALT_ENTER);
		return CreateBackbufferViews();
	}

	bool CreateBackbufferViews()
	{
		ComPtr<ID3D11Texture2D> back;
		if (FAILED(SwapChain->GetBuffer(0, IID_PPV_ARGS(&back))) || FAILED(Device->CreateRenderTargetView(back.Get(), nullptr, &BackRtv)))
		{
			LogError("Direct3D 11: cannot create the back buffer view");
			return false;
		}
		D3D11_TEXTURE2D_DESC d{};
		d.Width = UINT(Size.x);
		d.Height = UINT(Size.y);
		d.MipLevels = 1;
		d.ArraySize = 1;
		d.Format = DXGI_FORMAT_D32_FLOAT;
		d.SampleDesc = {1, 0};
		d.BindFlags = D3D11_BIND_DEPTH_STENCIL;
		if (FAILED(Device->CreateTexture2D(&d, nullptr, &BackDepth)) || FAILED(Device->CreateDepthStencilView(BackDepth.Get(), nullptr, &BackDsv)))
		{
			LogError("Direct3D 11: cannot create the back buffer depth");
			return false;
		}
		SetDebugName(BackDepth.Get(), "back buffer depth");
		return true;
	}

	void ResizeSwapChain(cr::Int2 inSize)
	{
		Context->OMSetRenderTargets(0, nullptr, nullptr);
		BackRtv.Reset();
		BackDsv.Reset();
		BackDepth.Reset();
		Size = inSize;
		const HRESULT hr = SwapChain->ResizeBuffers(0,
		                                            UINT(inSize.x),
		                                            UINT(inSize.y),
		                                            DXGI_FORMAT_UNKNOWN,
		                                            Tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
		if (FAILED(hr))
		{
			LogError("Direct3D 11: ResizeBuffers failed (0x{:08x})", unsigned(hr));
			return;
		}
		CreateBackbufferViews();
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
			auto* message = reinterpret_cast<D3D11_MESSAGE*>(storage.data());
			if (SUCCEEDED(InfoQueue->GetMessage(i, message, &length)) && message->Severity <= D3D11_MESSAGE_SEVERITY_WARNING)
			{
				++problems;
			}
		}
		LogInfo("Direct3D 11 debug layer: {} errors or warnings", problems);
	}

	static constexpr int kTIMERS = 4;
	struct TimerQueries
	{
		ComPtr<ID3D11Query> Disjoint, Begin, End;
		bool Pending = false;
	};

	void CreateTimers()
	{
		const D3D11_QUERY_DESC disjoint{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
		const D3D11_QUERY_DESC timestamp{D3D11_QUERY_TIMESTAMP, 0};
		for (TimerQueries& t : Timers)
		{
			if (FAILED(Device->CreateQuery(&disjoint, &t.Disjoint)) || FAILED(Device->CreateQuery(&timestamp, &t.Begin))
			    || FAILED(Device->CreateQuery(&timestamp, &t.End)))
			{
				t = {};
			}
		}
	}

	void CollectTimer(int inIndex)
	{
		TimerQueries& t = Timers[inIndex];
		D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjoint{};
		UINT64 begin = 0, end = 0;
		const UINT flags = D3D11_ASYNC_GETDATA_DONOTFLUSH;
		if (!t.Pending || Context->GetData(t.Disjoint.Get(), &disjoint, sizeof(disjoint), flags) != S_OK
		    || Context->GetData(t.Begin.Get(), &begin, sizeof(begin), flags) != S_OK
		    || Context->GetData(t.End.Get(), &end, sizeof(end), flags) != S_OK)
		{
			return;
		}
		t.Pending = false;
		if (!disjoint.Disjoint && disjoint.Frequency > 0)
		{
			GpuMs = float(double(end - begin) * 1000.0 / double(disjoint.Frequency));
		}
	}

	cr::StaticArray<TimerQueries, kTIMERS> Timers;
	int Timer = 0;
	bool TimerOpen = false;
	float GpuMs = -1.0f;

	IWindow* Window = nullptr;
	HWND Hwnd = nullptr;
	bool Debug = false;
	bool Vsync = true;
	bool Tearing = false;
	bool PartialConstantUpdate = false;
	bool ConstantOffsetting = false;
	bool Warned = false;
	DeviceCaps CapsInfo;
	cr::Int2 Size{1, 1};
	D3D_FEATURE_LEVEL FeatureLevel = D3D_FEATURE_LEVEL_11_0;

	ComPtr<IDXGIFactory6> Factory;
	ComPtr<ID3D11Device> Device;
	ComPtr<ID3D11Device1> Device1;
	ComPtr<ID3D11DeviceContext> Context;
	ComPtr<ID3D11DeviceContext1> Context1;
	ComPtr<ID3D11InfoQueue> InfoQueue;
	ComPtr<IDXGISwapChain3> SwapChain;
	ComPtr<ID3D11RenderTargetView> BackRtv;
	ComPtr<ID3D11Texture2D> BackDepth;
	ComPtr<ID3D11DepthStencilView> BackDsv;

	HandlePool<Dx11Buffer> Buffers;
	HandlePool<Dx11Texture> Textures;
	HandlePool<Dx11Sampler> Samplers;
	HandlePool<Dx11Shader> Shaders;
	HandlePool<Dx11Pipeline> Pipelines;
	HandlePool<Dx11Framebuffer> Framebuffers;

	bool Flipped = false; // the current pass renders to an offscreen target
	int PassHeight = 0;
	u32 PipelineId = 0;
	u32 VertexBuffer = 0;
	usize VertexOffset = 0;
};

} // namespace

CR_DECLARE_PLUGIN(eRENDER, "dx11", "Direct3D 11 Raster", Dx11Device)
