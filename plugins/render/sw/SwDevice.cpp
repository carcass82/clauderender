// Software rasterizer render kernel ("--render sw").
//
// Runs the same GLSL shaders as the GL and Vulkan kernels: glslang compiles them to SPIR-V and
// Spirv.cpp interprets it. Follows OpenGL conventions so images match the GL kernel:
// clip z in [-1, 1], window y up, counter-clockwise front faces, texture row 0 at v = 0.
//
// A pass is recorded, then rasterized at EndPass():
//   Draw*()  vertex shading (parallel), clipping, triangle setup, binning into 64x64 tiles
//   EndPass  tiles in parallel; each tile draws its triangles in submission order (deterministic)
// Fragments are shaded in 2x2 quads (derivatives for texture filtering). Depth is tested before
// shading (and written after, without the discarded lanes) unless the shader writes gl_FragDepth.

#include "GlslCompiler.h"
#include "Spirv.h"
#include "SwTexture.h"

#include <cr/HandlePool.h>
#include <cr/Log.h>
#include <cr/Plugin.h>
#include <cr/RenderDevice.h>
#include <cr/ThreadPool.h>
#include <cr/Types.h>
#include <cr/base/Containers.h>
#include <cr/base/Math.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>

namespace
{

using namespace cr;
using sw::Invocation;
using sw::Program;
using sw::SwSampler;
using sw::SwTexture;

constexpr i32 kTILE_SIZE = 64;
constexpr i32 kSUB_PIXEL_BITS = 8; // fixed-point vertex positions, as GPUs do
constexpr i32 kSUB_PIXEL = 1 << kSUB_PIXEL_BITS;
constexpr i32 kMAX_COLOR_TARGETS = 8;
constexpr f32 kGUARD_BAND = 16.0f; // x/y clipping happens only this far outside the viewport

using Bytes = cr::Array<u8>;

struct SwBuffer
{
	cr::SharedPtr<Bytes> Data; // copy-on-write: recorded draws keep the contents they saw
};

struct SwShader
{
	cr::SharedPtr<const Program> Vs, Fs;
};

struct SwPipeline
{
	PipelineDesc Desc;
	cr::SharedPtr<const Program> Vs, Fs;
	// Vertex attributes feeding the vertex shader inputs.
	struct Attribute
	{
		u32 MemOffset = 0, Scalars = 0;
		i32 Components = 0; // 0 = not in the vertex layout: (0, 0, 0, 1)
		u32 Offset = 0;
	};
	cr::Array<Attribute> Attributes;
	// Varyings: vertex shader outputs packed per vertex, and where each fragment input reads them.
	struct Output
	{
		u32 MemOffset = 0, Scalars = 0, Varying = 0;
		bool Flat = false;
	};
	cr::Array<Output> Outputs;
	struct Input
	{
		u32 MemOffset = 0, Scalars = 0;
		i32 Varying = -1; // -1: not written by the vertex shader (zeros)
		bool Flat = false, NoPerspective = false;
	};
	cr::Array<Input> Inputs;
	u32 VaryingScalars = 0;
	cr::StaticArray<u32, kMAX_COLOR_TARGETS> ColorOutput{}; // FS output memory offset per location, or UINT32_MAX
};

struct SwFramebuffer
{
	cr::Array<cr::SharedPtr<SwTexture>> Colors;
	cr::SharedPtr<SwTexture> Depth;
	i32 DepthLayer = -1;
	i32 BaseWidth = 0, BaseHeight = 0;
};

// Everything a fragment needs from the draw call that produced it.
struct DrawState
{
	cr::SharedPtr<const SwPipeline> Pipeline;
	sw::Resources Resources;
	cr::Array<cr::SharedPtr<const void>> KeepAlive; // buffers and textures referenced by `resources`
};

// Screen-space triangle after clipping, ready to rasterize.
struct Triangle
{
	i64 X[3], Y[3]; // window position, fixed point (kSUB_PIXEL_BITS)
	f32 Z[3];       // window depth, bias applied
	f32 InvW[3];    // 1 / clip w
	i64 Area;       // twice the signed area in fixed point (> 0: vertices reordered to CCW)
	u32 Draw;
	u32 Varyings;               // first float of the 3 vertices' varyings in Pass::varyings
	i32 MinX, MinY, MaxX, MaxY; // inclusive pixel bounds
	bool FrontFacing;
};

struct Target
{
	SwTexture* Colors[kMAX_COLOR_TARGETS] = {};
	i32 ColorCount = 0;
	SwTexture* Depth = nullptr;
	i32 ColorLayer = 0, DepthLayer = 0;
	i32 BaseWidth = 0, BaseHeight = 0;
	i32 VpX = 0, VpY = 0, VpW = 0, VpH = 0;
	i32 ScissorX = 0, ScissorY = 0, ScissorW = 0, ScissorH = 0;
};

// Polygon vertex during clipping: clip position + varyings.
struct ClipVertex
{
	cr::Float4 Position;
	u32 Varyings; // offset in the clip scratch buffer
};

f32 DepthBiasUnit(const SwTexture* inDepth, f32 inMaxDepth)
{
	if (!inDepth || inDepth->Format == PixelFormat::eDEPTH24_STENCIL8)
	{
		return 1.0f / f32(1 << 24);
	}
	i32 exponent = 0;
	cr::FrExp(cr::Max(cr::Abs(inMaxDepth), 1e-30f),
	          &exponent); // maxDepth = m * 2^exponent, m in [0.5, 1)
	return cr::LdExp(1.0f, exponent - 1 - 23);
}

bool DepthCompare(CompareOp inOp, f32 inComing, f32 inStored)
{
	switch (inOp)
	{
	case CompareOp::eNEVER:
		return false;
	case CompareOp::eLESS:
		return inComing < inStored;
	case CompareOp::eLESS_EQUAL:
		return inComing <= inStored;
	case CompareOp::eEQUAL:
		return inComing == inStored;
	case CompareOp::eGREATER_EQUAL:
		return inComing >= inStored;
	case CompareOp::eGREATER:
		return inComing > inStored;
	case CompareOp::eNOT_EQUAL:
		return inComing != inStored;
	case CompareOp::eALWAYS:
		return true;
	}
	return true;
}

class SwDevice final : public IRenderDevice
{
public:
	GraphicsApi RequiredApi() const override { return GraphicsApi::eNONE; }

	bool Init(IWindow& inWindow, const DeviceOptions& /*options*/) override
	{
		Window = &inWindow;
		CapsInfo.ApiName = "Software rasterizer";
		CapsInfo.DeviceName = cr::FormatString("CPU, {} threads", Pool.Size());
		CapsInfo.Rasterization = true;
		CapsInfo.ComputeShaders = false;
		CapsInfo.MaxTextureSize = 16384;
		ResizeBackbuffer();
		return true;
	}

	void Shutdown() override
	{
		Buffers.Clear();
		Textures.Clear();
		Samplers.Clear();
		Shaders.Clear();
		Pipelines.Clear();
		Framebuffers.Clear();
	}

	const DeviceCaps& Caps() const override { return CapsInfo; }
	cr::String ShaderLanguage() const override { return "glsl"; } // interpreted as SPIR-V
	cr::Int2 BackbufferSize() const override { return Window->GetFramebufferSize(); }

	// --- Buffers -----------------------------------------------------------------------------------
	BufferHandle CreateBuffer(const BufferDesc& inDesc) override
	{
		SwBuffer buffer{cr::MakeShared<Bytes>(inDesc.Size, u8(0))};
		if (inDesc.Data)
		{
			cr::MemCopy(buffer.Data->data(), inDesc.Data, inDesc.Size);
		}
		return {Buffers.Add(buffer)};
	}

	void UpdateBuffer(BufferHandle inHandle, const void* inData, usize inSize, usize inOffset) override
	{
		SwBuffer* buffer = Buffers.Get(inHandle.Id);
		if (!buffer || inOffset + inSize > buffer->Data->size())
		{
			LogError("Software rasterizer: UpdateBuffer out of range");
			return;
		}
		if (buffer->Data.use_count() > 1) // a recorded draw still reads the old contents
		{
			buffer->Data = cr::MakeShared<Bytes>(*buffer->Data);
		}
		cr::MemCopy(buffer->Data->data() + inOffset, inData, inSize);
	}

	void DestroyBuffer(BufferHandle inHandle) override { Buffers.Remove(inHandle.Id); }

	// --- Textures ----------------------------------------------------------------------------------
	TextureHandle CreateTexture(const TextureDesc& inDesc) override
	{
		auto texture = cr::MakeShared<SwTexture>();
		if (!texture->Create(inDesc))
		{
			LogError("Software rasterizer: invalid texture '{}'", inDesc.DebugName);
			return {};
		}
		TextureHandle handle{Textures.Add(texture)};
		if (inDesc.Data)
		{
			UpdateTexture(handle, inDesc.Data, 0, 0);
		}
		return handle;
	}

	void UpdateTexture(TextureHandle inHandle, const void* inData, i32 inMip, i32 inLayer) override
	{
		// shortcut: updates the texture in place, so draws already recorded in the open pass see the
		// new contents; copy-on-write like buffers if a renderer ever updates textures mid-pass.
		auto* texture = Textures.Get(inHandle.Id);
		if (!texture || inMip < 0 || inMip >= (*texture)->Mips || inLayer < 0 || inLayer >= (*texture)->Layers)
		{
			return;
		}
		SwTexture& t = **texture;
		if (t.Format == PixelFormat::eDEPTH24_STENCIL8)
		{
			LogError("Software rasterizer: uploads to Depth24Stencil8 textures are not supported");
			return;
		}
		const usize layerBytes = usize(t.Width(inMip)) * t.Height(inMip) * t.TexelBytes;
		cr::MemCopy(t.Levels[usize(inMip)].data() + layerBytes * usize(inLayer), inData, layerBytes);
	}

	void GenerateMips(TextureHandle inHandle) override
	{
		if (auto* texture = Textures.Get(inHandle.Id))
		{
			(*texture)->GenerateMips();
		}
	}

	void DestroyTexture(TextureHandle inHandle) override { Textures.Remove(inHandle.Id); }

	SamplerHandle CreateSampler(const SamplerDesc& inDesc) override { return {Samplers.Add(cr::MakeShared<SwSampler>(SwSampler{inDesc}))}; }
	void DestroySampler(SamplerHandle inHandle) override { Samplers.Remove(inHandle.Id); }

	// --- Shaders and pipelines ---------------------------------------------------------------------
	ShaderHandle CreateShader(const ShaderDesc& inDesc) override
	{
		if (!inDesc.Compute.empty())
		{
			LogError("Software rasterizer: compute shaders are not supported ('{}')", inDesc.DebugName);
			return {};
		}
		SwShader shader;
		shader.Vs = LoadStage(inDesc.Vertex, ShaderStage::eVERTEX, inDesc.DebugName);
		shader.Fs = LoadStage(inDesc.Fragment, ShaderStage::eFRAGMENT, inDesc.DebugName);
		if (!shader.Vs || !shader.Fs)
		{
			return {};
		}
		return {Shaders.Add(shader)};
	}

	void DestroyShader(ShaderHandle inHandle) override { Shaders.Remove(inHandle.Id); }

	PipelineHandle CreatePipeline(const PipelineDesc& inDesc) override
	{
		const SwShader* shader = Shaders.Get(inDesc.Shader.Id);
		if (!shader)
		{
			LogError("Software rasterizer: pipeline '{}' has no valid shader", inDesc.DebugName);
			return {};
		}
		auto pipeline = cr::MakeShared<SwPipeline>();
		pipeline->Desc = inDesc;
		pipeline->Vs = shader->Vs;
		pipeline->Fs = shader->Fs;

		for (const sw::Interface& in : shader->Vs->Inputs)
		{
			SwPipeline::Attribute a{.MemOffset = in.MemOffset, .Scalars = in.Scalars};
			for (const VertexAttribute& va : inDesc.VertexInput.Attributes)
			{
				if (va.Location == in.Location)
				{
					a.Components = i32(va.Format) + 1; // Float .. Float4
					a.Offset = va.Offset;
				}
			}
			pipeline->Attributes.push_back(a);
		}
		for (const sw::Interface& out : shader->Vs->Outputs)
		{
			pipeline->Outputs.push_back({out.MemOffset, out.Scalars, pipeline->VaryingScalars, out.Flat});
			pipeline->VaryingScalars += out.Scalars;
		}
		for (const sw::Interface& in : shader->Fs->Inputs)
		{
			SwPipeline::Input input{.MemOffset = in.MemOffset, .Scalars = in.Scalars, .Flat = in.Flat, .NoPerspective = in.NoPerspective};
			for (usize i = 0; i < shader->Vs->Outputs.size(); ++i)
			{
				if (shader->Vs->Outputs[i].Location == in.Location)
				{
					input.Varying = i32(pipeline->Outputs[i].Varying);
					input.Scalars = cr::Min(in.Scalars, pipeline->Outputs[i].Scalars);
				}
			}
			pipeline->Inputs.push_back(input);
		}
		pipeline->ColorOutput.fill(UINT32_MAX);
		for (const sw::Interface& out : shader->Fs->Outputs)
		{
			if (out.Location < kMAX_COLOR_TARGETS)
			{
				pipeline->ColorOutput[out.Location] = out.MemOffset;
			}
		}
		return {Pipelines.Add(pipeline)};
	}

	void DestroyPipeline(PipelineHandle inHandle) override { Pipelines.Remove(inHandle.Id); }

	FramebufferHandle CreateFramebuffer(const FramebufferDesc& inDesc) override
	{
		SwFramebuffer fb;
		for (TextureHandle c : inDesc.Colors)
		{
			if (auto* t = Textures.Get(c.Id))
			{
				fb.Colors.push_back(*t);
			}
		}
		if (auto* t = Textures.Get(inDesc.Depth.Id))
		{
			fb.Depth = *t;
		}
		fb.DepthLayer = inDesc.DepthLayer;
		const SwTexture* any = !fb.Colors.empty() ? fb.Colors[0].get() : fb.Depth.get();
		if (!any || fb.Colors.size() > kMAX_COLOR_TARGETS)
		{
			LogError("Software rasterizer: invalid framebuffer '{}'", inDesc.DebugName);
			return {};
		}
		fb.BaseWidth = any->BaseWidth;
		fb.BaseHeight = any->BaseHeight;
		return {Framebuffers.Add(fb)};
	}

	void DestroyFramebuffer(FramebufferHandle inHandle) override { Framebuffers.Remove(inHandle.Id); }

	// --- Frame -------------------------------------------------------------------------------------
	void BeginFrame() override { ResizeBackbuffer(); }

	void EndFrame() override
	{
		if (InPass)
		{
			EndPass();
		}
		// The back buffer is bottom row first (GL); the window wants top row first.
		const i32 w = BackColor.BaseWidth, h = BackColor.BaseHeight;
		Present.resize(usize(w) * h);
		for (i32 y = 0; y < h; ++y)
		{
			cr::MemCopy(&Present[usize(h - 1 - y) * w], BackColor.Texel(0, 0, 0, y), usize(w) * 4);
		}
		Window->PresentPixels(Present.data(), w, h);
	}

	void BeginPass(const PassDesc& inPass) override
	{
		if (InPass)
		{
			EndPass();
		}
		InPass = true;
		PassTarget = {};
		KeepTarget.clear();
		if (SwFramebuffer* fb = Framebuffers.Get(inPass.Framebuffer.Id))
		{
			for (auto& c : fb->Colors)
			{
				PassTarget.Colors[PassTarget.ColorCount++] = c.get();
				KeepTarget.push_back(c);
			}
			PassTarget.Depth = fb->Depth.get();
			if (fb->Depth)
			{
				KeepTarget.push_back(fb->Depth);
			}
			PassTarget.DepthLayer = cr::Max(fb->DepthLayer, 0);
			PassTarget.BaseWidth = fb->BaseWidth;
			PassTarget.BaseHeight = fb->BaseHeight;
		}
		else
		{
			PassTarget.Colors[0] = &BackColor;
			PassTarget.ColorCount = 1;
			PassTarget.Depth = &BackDepth;
			PassTarget.BaseWidth = BackColor.BaseWidth;
			PassTarget.BaseHeight = BackColor.BaseHeight;
		}
		PassTarget.VpX = inPass.ViewRect.X;
		PassTarget.VpY = inPass.ViewRect.Y;
		PassTarget.VpW = inPass.ViewRect.Width > 0 ? inPass.ViewRect.Width : PassTarget.BaseWidth;
		PassTarget.VpH = inPass.ViewRect.Height > 0 ? inPass.ViewRect.Height : PassTarget.BaseHeight;
		SetScissor(0, 0, PassTarget.BaseWidth, PassTarget.BaseHeight);

		// Clears (GL clears the whole attachment, not just the viewport). An attachment of all layers
		// (depthLayer < 0) is cleared in every layer.
		if (inPass.ClearColor)
		{
			for (i32 i = 0; i < PassTarget.ColorCount; ++i)
			{
				Fill(*PassTarget.Colors[i], -1, inPass.Color);
			}
		}
		if (inPass.ClearDepth && PassTarget.Depth)
		{
			SwFramebuffer* fb = Framebuffers.Get(inPass.Framebuffer.Id);
			Fill(*PassTarget.Depth, fb && fb->DepthLayer >= 0 ? fb->DepthLayer : -1, cr::Float4(inPass.Depth));
		}

		TilesX = (PassTarget.BaseWidth + kTILE_SIZE - 1) / kTILE_SIZE;
		TilesY = (PassTarget.BaseHeight + kTILE_SIZE - 1) / kTILE_SIZE;
		Bins.assign(usize(TilesX) * TilesY, {});
	}

	// Applied when triangles are set up, so it holds per draw.
	void SetScissor(i32 inX, i32 inY, i32 inWidth, i32 inHeight) override
	{
		PassTarget.ScissorX = inX;
		PassTarget.ScissorY = inY;
		PassTarget.ScissorW = inWidth;
		PassTarget.ScissorH = inHeight;
	}

	void EndPass() override
	{
		if (!InPass)
		{
			return;
		}
		InPass = false;
		if (!Triangles.empty())
		{
			Pool.ParallelFor(i32(Bins.size()), [&](i32 inTile) { RasterTile(inTile); });
		}
		Triangles.clear();
		Varyings.clear();
		Draws.clear();
		Bins.clear();
		KeepTarget.clear();
	}

	// --- State -------------------------------------------------------------------------------------
	void SetPipeline(PipelineHandle inHandle) override
	{
		auto* p = Pipelines.Get(inHandle.Id);
		Pipeline = p ? *p : nullptr;
	}
	void SetVertexBuffer(BufferHandle inBuffer, usize inOffset) override { VertexBuffer = {inBuffer, inOffset, 0}; }
	void SetIndexBuffer(BufferHandle inBuffer, IndexType inType, usize inOffset) override
	{
		IndexBuffer = {inBuffer, inOffset, 0};
		BoundIndexType = inType;
	}
	void BindUniformBuffer(u32 inSlot, BufferHandle inBuffer, usize inOffset, usize inSize) override
	{
		if (inSlot < cr::kUNIFORM_SLOTS)
		{
			Uniforms[inSlot] = {inBuffer, inOffset, inSize};
		}
	}
	void BindStorageBuffer(u32 inSlot, BufferHandle inBuffer, usize inOffset, usize inSize) override
	{
		if (inSlot < cr::kSTORAGE_BUFFER_SLOTS)
		{
			Storage[inSlot] = {inBuffer, inOffset, inSize};
		}
	}
	void BindTexture(u32 inSlot, TextureHandle inTexture, SamplerHandle inSampler) override
	{
		if (inSlot < cr::kTEXTURE_SLOTS)
		{
			Sampled[inSlot] = {inTexture, inSampler};
		}
	}
	void BindImage(u32, TextureHandle, i32, bool) override { Unsupported("storage images (BindImage)"); }

	void Draw(u32 inVertexCount, u32 inFirstVertex, u32 inInstanceCount) override
	{
		Submit(inVertexCount, [&](u32 inI) { return inFirstVertex + inI; }, inInstanceCount);
	}

	void DrawIndexed(u32 inIndexCount, u32 inFirstIndex, i32 inBaseVertex, u32 inInstanceCount) override
	{
		SwBuffer* ib = Buffers.Get(IndexBuffer.Buffer.Id);
		if (!ib)
		{
			LogError("Software rasterizer: DrawIndexed without an index buffer");
			return;
		}
		const usize indexSize = BoundIndexType == IndexType::eU_INT16 ? 2 : 4;
		const u8* base = ib->Data->data() + IndexBuffer.Offset + usize(inFirstIndex) * indexSize;
		if (IndexBuffer.Offset + (usize(inFirstIndex) + inIndexCount) * indexSize > ib->Data->size())
		{
			LogError("Software rasterizer: index buffer overrun");
			return;
		}
		Submit(
			inIndexCount,
			[&](u32 inI)
			{
				u32 index;
				if (indexSize == 2)
				{
					u16 v;
					cr::MemCopy(&v, base + 2 * usize(inI), 2);
					index = v;
				}
				else
				{
					cr::MemCopy(&index, base + 4 * usize(inI), 4);
				}
				return u32(i64(index) + inBaseVertex);
			},
			inInstanceCount);
	}

	void SetComputePipeline(ShaderHandle) override { Unsupported("compute shaders"); }
	void Dispatch(u32, u32, u32) override { Unsupported("compute shaders"); }
	void Barrier() override {}

	bool ReadBackbuffer(cr::Array<u8>& outRgba, i32& outWidth, i32& outHeight) override
	{
		if (InPass)
		{
			EndPass();
		}
		outWidth = BackColor.BaseWidth;
		outHeight = BackColor.BaseHeight;
		outRgba.resize(usize(outWidth) * outHeight * 4);
		for (i32 y = 0; y < outHeight; ++y)
		{
			cr::MemCopy(&outRgba[usize(outHeight - 1 - y) * outWidth * 4], BackColor.Texel(0, 0, 0, y), usize(outWidth) * 4);
		}
		return !outRgba.empty();
	}

private:
	struct BufferBinding
	{
		BufferHandle Buffer;
		usize Offset = 0, Size = 0;
	};
	struct TextureBinding
	{
		TextureHandle Texture;
		SamplerHandle Sampler;
	};

	void Unsupported(const char* inWhat)
	{
		if (Warned)
		{
			return;
		}
		Warned = true;
		LogError("Software rasterizer: {} not supported", inWhat);
	}

	cr::SharedPtr<const Program> LoadStage(const cr::String& inSource, ShaderStage inStage, const cr::String& inName)
	{
		cr::Array<u32> spirv = CompileGlsl(inSource, inStage, inName, nullptr, true);
		if (spirv.empty())
		{
			return nullptr;
		}
		cr::String error;
		auto program = Program::Load(spirv, error);
		if (!program)
		{
			LogError("Shader '{}' ({}): {}", inName, inStage == ShaderStage::eVERTEX ? "vertex" : "fragment", error);
		}
		return program;
	}

	void ResizeBackbuffer()
	{
		const cr::Int2 size = cr::Max(Window->GetFramebufferSize(), cr::Int2(1));
		if (size.x == BackColor.BaseWidth && size.y == BackColor.BaseHeight && !BackColor.Levels.empty())
		{
			return;
		}
		BackColor.Create({.Format = PixelFormat::eRGB_A8, .Width = size.x, .Height = size.y, .MipLevels = 1});
		BackDepth.Create({.Format = PixelFormat::eDEPTH32_F, .Width = size.x, .Height = size.y, .MipLevels = 1});
	}

	// Fills mip 0 of `layer` (-1: all layers) with an encoded value.
	void Fill(SwTexture& inT, i32 inLayer, const cr::Float4& inValue)
	{
		cr::Array<u8> texel(usize(inT.TexelBytes));
		{
			SwTexture one;
			one.Create({.Format = inT.Format, .Width = 1, .Height = 1, .MipLevels = 1});
			one.Store(0, 0, 0, 0, inValue);
			cr::MemCopy(texel.data(), one.Texel(0, 0, 0, 0), texel.size());
		}
		const i32 first = inLayer < 0 ? 0 : inLayer, last = inLayer < 0 ? inT.Layers - 1 : cr::Min(inLayer, inT.Layers - 1);
		for (i32 l = first; l <= last; ++l)
		{
			for (i32 y = 0; y < inT.BaseHeight; ++y)
			{
				u8* row = inT.Texel(0, l, 0, y);
				for (i32 x = 0; x < inT.BaseWidth; ++x)
				{
					cr::MemCopy(row + usize(x) * texel.size(), texel.data(), texel.size());
				}
			}
		}
	}

	// Snapshot of the bound resources for the fragments of this draw.
	u32 RecordDrawState()
	{
		DrawState state;
		state.Pipeline = Pipeline;
		auto bindBuffer = [&](const BufferBinding& inB, sw::Resources::Buffer& inOut)
		{
			SwBuffer* buffer = Buffers.Get(inB.Buffer.Id);
			if (!buffer || inB.Offset >= buffer->Data->size())
			{
				return;
			}
			inOut.Data = buffer->Data->data() + inB.Offset;
			inOut.Size = inB.Size ? cr::Min(inB.Size, buffer->Data->size() - inB.Offset) : buffer->Data->size() - inB.Offset;
			state.KeepAlive.push_back(buffer->Data);
		};
		for (u32 i = 0; i < cr::kUNIFORM_SLOTS; ++i)
		{
			bindBuffer(Uniforms[i], state.Resources.Uniforms[i]);
		}
		for (u32 i = 0; i < cr::kSTORAGE_BUFFER_SLOTS; ++i)
		{
			bindBuffer(Storage[i], state.Resources.Storage[i]);
		}
		for (u32 i = 0; i < cr::kTEXTURE_SLOTS; ++i)
		{
			auto* texture = Textures.Get(Sampled[i].Texture.Id);
			auto* sampler = Samplers.Get(Sampled[i].Sampler.Id);
			if (texture && sampler)
			{
				state.Resources.Textures[i] = texture->get();
				state.Resources.Samplers[i] = sampler->get();
				state.KeepAlive.push_back(*texture);
				state.KeepAlive.push_back(*sampler);
			}
		}
		Draws.push_back(cr::Move(state));
		return u32(Draws.size() - 1);
	}

	// Vertex shading + primitive assembly + clipping + setup + binning for one draw call.
	template<typename IndexFn>
	void Submit(u32 inCount, IndexFn&& inIndexOf, u32 inInstanceCount)
	{
		if (!InPass)
		{
			LogError("Software rasterizer: draw outside a pass");
			return;
		}
		if (!Pipeline || inCount == 0)
		{
			return;
		}
		const SwPipeline& pipe = *Pipeline;
		if (pipe.Desc.Primitive != PrimitiveType::eTRIANGLES)
		{
			Unsupported("line and point primitives");
			return;
		}
		SwBuffer* vb = Buffers.Get(VertexBuffer.Buffer.Id);
		if (!vb && !pipe.Attributes.empty())
		{
			bool needed = false;
			for (const auto& a : pipe.Attributes)
			{
				needed |= a.Components > 0;
			}
			if (needed)
			{
				LogError("Software rasterizer: draw without a vertex buffer");
				return;
			}
		}

		// Unique vertices of the draw (a post-transform cache).
		cr::Array<u32> indices(inCount);
		u32 minIndex = UINT32_MAX, maxIndex = 0;
		for (u32 i = 0; i < inCount; ++i)
		{
			indices[i] = inIndexOf(i);
			minIndex = cr::Min(minIndex, indices[i]);
			maxIndex = cr::Max(maxIndex, indices[i]);
		}
		cr::Array<u32> slot(usize(maxIndex - minIndex) + 1, UINT32_MAX);
		cr::Array<u32> unique;
		for (u32& index : indices)
		{
			u32& s = slot[index - minIndex];
			if (s == UINT32_MAX)
			{
				s = u32(unique.size());
				unique.push_back(index);
			}
			index = s;
		}

		const u32 drawIndex = RecordDrawState();
		const sw::Resources& resources = Draws[drawIndex].Resources;
		const u32 stride = 4 + pipe.VaryingScalars; // clip position + varyings
		const usize vertexBytes = vb ? vb->Data->size() : 0;
		const u8* vertexData = vb ? vb->Data->data() + VertexBuffer.Offset : nullptr;
		const u32 layoutStride = pipe.Desc.VertexInput.Stride;

		for (u32 instance = 0; instance < inInstanceCount; ++instance)
		{
			// Vertex shading, 4 vertices per interpreter run, chunks in parallel.
			cr::Array<f32> shaded(unique.size() * stride);
			constexpr u32 kCHUNK = 64;
			const i32 chunks = i32((unique.size() + kCHUNK - 1) / kCHUNK);
			Pool.ParallelFor(chunks,
			                 [&](i32 inChunk)
			                 {
								 Invocation inv(pipe.Vs);
								 const Program& vs = *pipe.Vs;
								 const u32 begin = u32(inChunk) * kCHUNK;
								 const u32 end = cr::Min<u32>(begin + kCHUNK, u32(unique.size()));
								 for (u32 first = begin; first < end; first += sw::kLANES)
								 {
									 u32 mask = 0;
									 for (i32 l = 0; l < sw::kLANES && first + u32(l) < end; ++l)
									 {
										 mask |= 1u << l;
										 const u32 vertex = unique[first + u32(l)];
										 for (const auto& a : pipe.Attributes)
										 {
											 f32 value[4] = {0.0f, 0.0f, 0.0f, 1.0f};
											 const usize at = VertexBuffer.Offset + usize(vertex) * layoutStride + a.Offset;
											 if (a.Components > 0 && vertexData && at + usize(a.Components) * 4 <= vertexBytes)
											 {
												 cr::MemCopy(value, vertexData + usize(vertex) * layoutStride + a.Offset, usize(a.Components) * 4);
											 }
											 for (u32 s = 0; s < a.Scalars && s < 4; ++s)
											 {
												 inv.At(a.MemOffset + s, l).F = value[s];
											 }
										 }
										 if (vs.VertexIndex != UINT32_MAX)
										 {
											 inv.At(vs.VertexIndex, l).U = vertex;
										 }
										 if (vs.InstanceIndex != UINT32_MAX)
										 {
											 inv.At(vs.InstanceIndex, l).U = instance;
										 }
									 }
									 inv.Run(resources, mask);
									 for (i32 l = 0; l < sw::kLANES && first + u32(l) < end; ++l)
									 {
										 f32* out = &shaded[usize(first + u32(l)) * stride];
										 for (i32 s = 0; s < 4; ++s)
										 {
											 out[s] = vs.Position != UINT32_MAX ? inv.At(vs.Position + u32(s), l).F : 0.0f;
										 }
										 for (const auto& o : pipe.Outputs)
										 {
											 for (u32 s = 0; s < o.Scalars; ++s)
											 {
												 out[4 + o.Varying + s] = inv.At(o.MemOffset + s, l).F;
											 }
										 }
									 }
								 }
							 });

			for (u32 i = 0; i + 2 < inCount; i += 3)
			{
				AssembleTriangle(pipe,
				                 drawIndex,
				                 &shaded[usize(indices[i]) * stride],
				                 &shaded[usize(indices[i + 1]) * stride],
				                 &shaded[usize(indices[i + 2]) * stride]);
			}
		}
	}

	void AssembleTriangle(const SwPipeline& inPipe, u32 inDrawIndex, const f32* inV0, const f32* inV1, const f32* inV2)
	{
		const u32 nv = inPipe.VaryingScalars, stride = 4 + nv;
		ClipScratch.resize(usize(stride) * 3);
		f32* scratch = ClipScratch.data();
		const f32* src[3] = {inV0, inV1, inV2};
		for (i32 k = 0; k < 3; ++k)
		{
			cr::MemCopy(scratch + usize(k) * stride, src[k], usize(stride) * 4);
		}
		// Flat varyings come from the provoking (last) vertex, as in GL.
		for (const auto& o : inPipe.Outputs)
		{
			if (o.Flat)
			{
				for (i32 k = 0; k < 2; ++k)
				{
					cr::MemCopy(scratch + usize(k) * stride + 4 + o.Varying, inV2 + 4 + o.Varying, usize(o.Scalars) * 4);
				}
			}
		}

		auto pos = [&](u32 inV) { return cr::Float4(scratch[inV], scratch[inV + 1], scratch[inV + 2], scratch[inV + 3]); };
		// Clip planes as dot(plane, position) >= 0: near/far exact, x/y with a guard band, w > 0.
		const cr::Float4 planes[7] = {{0, 0, 1, 1},
		                              {0, 0, -1, 1},
		                              {1, 0, 0, kGUARD_BAND},
		                              {-1, 0, 0, kGUARD_BAND},
		                              {0, 1, 0, kGUARD_BAND},
		                              {0, -1, 0, kGUARD_BAND},
		                              {0, 0, 0, 1}};
		u32 outside[3] = {};
		for (i32 k = 0; k < 3; ++k)
		{
			for (i32 p = 0; p < 7; ++p)
			{
				if (cr::Dot(planes[p], pos(u32(k) * stride)) < (p == 6 ? 1e-6f : 0.0f))
				{
					outside[k] |= 1u << p;
				}
			}
		}
		if (outside[0] & outside[1] & outside[2])
		{
			return; // all outside one plane
		}

		cr::Array<u32> polygon = {0, stride, 2 * stride}, next;
		if (outside[0] | outside[1] | outside[2])
		{
			for (i32 p = 0; p < 7 && polygon.size() >= 3; ++p)
			{
				if (!((outside[0] | outside[1] | outside[2]) & (1u << p)))
				{
					continue;
				}
				next.clear();
				const f32 bias = p == 6 ? 1e-6f : 0.0f;
				for (usize i = 0; i < polygon.size(); ++i)
				{
					const u32 a = polygon[i], b = polygon[(i + 1) % polygon.size()];
					const f32 da = cr::Dot(planes[p], pos(a)) - bias, db = cr::Dot(planes[p], pos(b)) - bias;
					if (da >= 0.0f)
					{
						next.push_back(a);
					}
					if ((da >= 0.0f) != (db >= 0.0f))
					{
						const f32 t = da / (da - db);
						const u32 at = u32(ClipScratch.size());
						ClipScratch.resize(ClipScratch.size() + stride);
						scratch = ClipScratch.data();
						for (u32 s = 0; s < stride; ++s)
						{
							scratch[at + s] = scratch[a + s] + (scratch[b + s] - scratch[a + s]) * t;
						}
						// Flat varyings are not interpolated.
						for (const auto& o : inPipe.Outputs)
						{
							if (o.Flat)
							{
								cr::MemCopy(scratch + at + 4 + o.Varying, scratch + a + 4 + o.Varying, usize(o.Scalars) * 4);
							}
						}
						next.push_back(at);
					}
				}
				polygon.swap(next);
			}
			if (polygon.size() < 3)
			{
				return;
			}
		}
		for (usize i = 1; i + 1 < polygon.size(); ++i)
		{
			SetupTriangle(inPipe, inDrawIndex, polygon[0], polygon[i], polygon[i + 1]);
		}
	}

	void SetupTriangle(const SwPipeline& inPipe, u32 inDrawIndex, u32 inA, u32 inB, u32 inC)
	{
		const u32 nv = inPipe.VaryingScalars;
		const f32* scratch = ClipScratch.data();
		const u32 verts[3] = {inA, inB, inC};
		Triangle t{};
		f32 wx[3], wy[3];
		for (i32 k = 0; k < 3; ++k)
		{
			const f32* v = scratch + verts[k];
			const f32 invW = 1.0f / v[3];
			wx[k] = f32(PassTarget.VpX) + (v[0] * invW + 1.0f) * 0.5f * f32(PassTarget.VpW);
			wy[k] = f32(PassTarget.VpY) + (v[1] * invW + 1.0f) * 0.5f * f32(PassTarget.VpH);
			t.Z[k] = (v[2] * invW + 1.0f) * 0.5f;
			t.InvW[k] = invW;
			t.X[k] = cr::LLRound(f64(wx[k]) * kSUB_PIXEL);
			t.Y[k] = cr::LLRound(f64(wy[k]) * kSUB_PIXEL);
		}
		i64 area = (t.X[1] - t.X[0]) * (t.Y[2] - t.Y[0]) - (t.X[2] - t.X[0]) * (t.Y[1] - t.Y[0]);
		if (area == 0)
		{
			return;
		}
		t.FrontFacing = area > 0; // counter-clockwise in window space (y up), GL default
		const CullMode cull = inPipe.Desc.Cull;
		if ((cull == CullMode::eBACK && !t.FrontFacing) || (cull == CullMode::eFRONT && t.FrontFacing))
		{
			return;
		}

		// Polygon offset: factor * max depth slope + units * r.
		if (inPipe.Desc.DepthBiasConstant != 0.0f || inPipe.Desc.DepthBiasSlope != 0.0f)
		{
			const f32 ax = wx[1] - wx[0], ay = wy[1] - wy[0], bx = wx[2] - wx[0], by = wy[2] - wy[0];
			const f32 az = t.Z[1] - t.Z[0], bz = t.Z[2] - t.Z[0];
			const f32 det = ax * by - bx * ay;
			const f32 dzdx = (az * by - bz * ay) / det, dzdy = (ax * bz - bx * az) / det;
			const f32 maxZ = cr::Max({cr::Abs(t.Z[0]), cr::Abs(t.Z[1]), cr::Abs(t.Z[2])});
			const f32 offset = inPipe.Desc.DepthBiasSlope * cr::Max(cr::Abs(dzdx), cr::Abs(dzdy))
			                   + inPipe.Desc.DepthBiasConstant * DepthBiasUnit(PassTarget.Depth, maxZ);
			for (f32& z : t.Z)
			{
				z += offset;
			}
		}

		// Rasterize counter-clockwise: swap two vertices of clockwise triangles.
		u32 order[3] = {0, 1, 2};
		if (area < 0)
		{
			cr::Swap(t.X[1], t.X[2]);
			cr::Swap(t.Y[1], t.Y[2]);
			cr::Swap(t.Z[1], t.Z[2]);
			cr::Swap(t.InvW[1], t.InvW[2]);
			cr::Swap(order[1], order[2]);
			area = -area;
		}
		t.Area = area;
		t.Draw = inDrawIndex;
		t.Varyings = u32(Varyings.size());
		for (i32 k = 0; k < 3; ++k)
		{
			const f32* v = scratch + verts[order[k]] + 4;
			Varyings.insert(Varyings.end(), v, v + nv);
		}

		// Pixel bounds: pixel centers (x + 0.5) inside the triangle's box, clamped to viewport, scissor and target.
		const i64 minX = cr::Min({t.X[0], t.X[1], t.X[2]}), maxX = cr::Max({t.X[0], t.X[1], t.X[2]});
		const i64 minY = cr::Min({t.Y[0], t.Y[1], t.Y[2]}), maxY = cr::Max({t.Y[0], t.Y[1], t.Y[2]});
		const i32 clipX0 = cr::Max({PassTarget.VpX, PassTarget.ScissorX, 0}), clipY0 = cr::Max({PassTarget.VpY, PassTarget.ScissorY, 0});
		const i32 clipX1 = cr::Min({PassTarget.VpX + PassTarget.VpW, PassTarget.ScissorX + PassTarget.ScissorW, PassTarget.BaseWidth}) - 1;
		const i32 clipY1 = cr::Min({PassTarget.VpY + PassTarget.VpH, PassTarget.ScissorY + PassTarget.ScissorH, PassTarget.BaseHeight}) - 1;
		auto toPixel = [](i64 inFixed) { return i32((inFixed - kSUB_PIXEL / 2) >> kSUB_PIXEL_BITS); };
		t.MinX = cr::Max(clipX0, toPixel(minX));
		t.MinY = cr::Max(clipY0, toPixel(minY));
		t.MaxX = cr::Min(clipX1, toPixel(maxX) + 1);
		t.MaxY = cr::Min(clipY1, toPixel(maxY) + 1);
		if (t.MinX > t.MaxX || t.MinY > t.MaxY)
		{
			Varyings.resize(t.Varyings);
			return;
		}

		const u32 index = u32(Triangles.size());
		Triangles.push_back(t);
		for (i32 ty = t.MinY / kTILE_SIZE; ty <= t.MaxY / kTILE_SIZE; ++ty)
		{
			for (i32 tx = t.MinX / kTILE_SIZE; tx <= t.MaxX / kTILE_SIZE; ++tx)
			{
				Bins[usize(ty) * TilesX + tx].push_back(index);
			}
		}
	}

	// Draws the binned triangles of one tile, in submission order.
	void RasterTile(i32 inTile)
	{
		const cr::Array<u32>& bin = Bins[usize(inTile)];
		if (bin.empty())
		{
			return;
		}
		const i32 tileX0 = (inTile % TilesX) * kTILE_SIZE, tileY0 = (inTile / TilesX) * kTILE_SIZE;
		const i32 tileX1 = cr::Min(tileX0 + kTILE_SIZE, PassTarget.BaseWidth) - 1;
		const i32 tileY1 = cr::Min(tileY0 + kTILE_SIZE, PassTarget.BaseHeight) - 1;

		// One interpreter state per fragment program used in this tile.
		cr::Array<cr::UniquePtr<Invocation>> invocations;
		auto invocationFor = [&](const cr::SharedPtr<const Program>& inProgram) -> Invocation&
		{
			for (auto& inv : invocations)
			{
				if (&inv->GetProgram() == inProgram.get())
				{
					return *inv;
				}
			}
			invocations.push_back(cr::MakeUnique<Invocation>(inProgram));
			return *invocations.back();
		};

		for (u32 index : bin)
		{
			const Triangle& t = Triangles[index];
			const DrawState& draw = Draws[t.Draw];
			const SwPipeline& pipe = *draw.Pipeline;
			const PipelineDesc& desc = pipe.Desc;
			const Program& fs = *pipe.Fs;
			Invocation& inv = invocationFor(pipe.Fs);
			const f32* varyings = Varyings.data() + t.Varyings;
			const u32 nv = pipe.VaryingScalars;
			const bool lateDepth = fs.FragDepth != UINT32_MAX;
			const bool depthTest = desc.DepthTest && PassTarget.Depth;
			const bool shade = !fs.IsEmpty || lateDepth;

			const i32 x0 = cr::Max(t.MinX, tileX0) & ~1, y0 = cr::Max(t.MinY, tileY0) & ~1;
			const i32 x1 = cr::Min(t.MaxX, tileX1), y1 = cr::Min(t.MaxY, tileY1);

			// Edge functions E_k(p) for the edge opposite to vertex k; inside when >= 0 (top-left rule).
			i64 ex[3], ey[3], ec[3], bias[3];
			for (i32 k = 0; k < 3; ++k)
			{
				const i32 i = (k + 1) % 3, j = (k + 2) % 3;
				ex[k] = t.Y[i] - t.Y[j]; // E = ex * px + ey * py + ec
				ey[k] = t.X[j] - t.X[i];
				ec[k] = t.X[i] * t.Y[j] - t.X[j] * t.Y[i];
				const i64 dx = t.X[j] - t.X[i], dy = t.Y[j] - t.Y[i];
				const bool topLeft = dy < 0 || (dy == 0 && dx < 0);
				bias[k] = topLeft ? 0 : -1;
			}
			const f64 invArea = 1.0 / f64(t.Area);

			for (i32 qy = y0; qy <= y1; qy += 2)
			{
				for (i32 qx = x0; qx <= x1; qx += 2)
				{
					u32 covered = 0;
					f32 bary[4][3];
					for (i32 l = 0; l < sw::kLANES; ++l)
					{
						const i32 px = qx + (l & 1), py = qy + (l >> 1);
						const i64 sx = i64(px) * kSUB_PIXEL + kSUB_PIXEL / 2;
						const i64 sy = i64(py) * kSUB_PIXEL + kSUB_PIXEL / 2;
						i64 e[3];
						for (i32 k = 0; k < 3; ++k)
						{
							e[k] = ex[k] * sx + ey[k] * sy + ec[k];
						}
						if (px >= t.MinX && px <= x1 && py >= t.MinY && py <= y1 && px >= tileX0 && py >= tileY0 && e[0] + bias[0] >= 0
						    && e[1] + bias[1] >= 0 && e[2] + bias[2] >= 0)
						{
							covered |= 1u << l;
						}
						for (i32 k = 0; k < 3; ++k)
						{
							bary[l][k] = f32(f64(e[k]) * invArea);
						}
					}
					if (!covered)
					{
						continue;
					}

					f32 depth[4];
					u32 pass = covered;
					for (i32 l = 0; l < sw::kLANES; ++l)
					{
						depth[l] = bary[l][0] * t.Z[0] + bary[l][1] * t.Z[1] + bary[l][2] * t.Z[2];
						if (!lateDepth && depthTest && (pass >> l & 1))
						{
							const i32 px = qx + (l & 1), py = qy + (l >> 1);
							if (!DepthCompare(desc.DepthCompare, depth[l], StoredDepth(px, py)))
							{
								pass &= ~(1u << l);
							}
						}
					}
					if (!pass)
					{
						continue;
					}

					u32 discarded = 0;
					if (shade)
					{
						for (i32 l = 0; l < sw::kLANES; ++l)
						{
							// Perspective-correct weights.
							f32 pw[3], sum = 0.0f;
							for (i32 k = 0; k < 3; ++k)
							{
								sum += pw[k] = bary[l][k] * t.InvW[k];
							}
							for (i32 k = 0; k < 3; ++k)
							{
								pw[k] /= sum;
							}
							for (const auto& in : pipe.Inputs)
							{
								if (in.Varying < 0)
								{
									for (u32 s = 0; s < in.Scalars; ++s)
									{
										inv.At(in.MemOffset + s, l).U = 0;
									}
									continue;
								}
								const f32* w = in.NoPerspective ? bary[l] : pw;
								for (u32 s = 0; s < in.Scalars; ++s)
								{
									const u32 v = u32(in.Varying) + s;
									if (in.Flat)
									{ // all three hold the provoking vertex's value
										cr::MemCopy(&inv.At(in.MemOffset + s, l), &varyings[v], 4);
									}
									else
									{
										inv.At(in.MemOffset + s, l).F = w[0] * varyings[v] + w[1] * varyings[nv + v] + w[2] * varyings[2 * nv + v];
									}
								}
							}
							if (fs.FragCoord != UINT32_MAX)
							{
								inv.At(fs.FragCoord, l).F = f32(qx + (l & 1)) + 0.5f;
								inv.At(fs.FragCoord + 1, l).F = f32(qy + (l >> 1)) + 0.5f;
								inv.At(fs.FragCoord + 2, l).F = depth[l];
								inv.At(fs.FragCoord + 3, l).F = sum; // 1 / w
							}
							if (fs.FrontFacing != UINT32_MAX)
							{
								inv.At(fs.FrontFacing, l).U = t.FrontFacing ? 1 : 0;
							}
						}
						discarded = inv.Run(draw.Resources, 0xF);
					}

					for (i32 l = 0; l < sw::kLANES; ++l)
					{
						if (!(pass >> l & 1) || (discarded >> l & 1))
						{
							continue;
						}
						const i32 px = qx + (l & 1), py = qy + (l >> 1);
						f32 z = depth[l];
						if (lateDepth)
						{
							z = inv.At(fs.FragDepth, l).F;
							if (depthTest && !DepthCompare(desc.DepthCompare, z, StoredDepth(px, py)))
							{
								continue;
							}
						}
						if (depthTest && desc.DepthWrite)
						{
							f32* stored = reinterpret_cast<f32*>(PassTarget.Depth->Texel(0, PassTarget.DepthLayer, px, py));
							*stored = z;
						}
						if (!desc.ColorWrite || !shade)
						{
							continue;
						}
						for (i32 c = 0; c < PassTarget.ColorCount; ++c)
						{
							const u32 at = pipe.ColorOutput[usize(c)];
							if (at == UINT32_MAX)
							{
								continue;
							}
							cr::Float4 color(inv.At(at, l).F, inv.At(at + 1, l).F, inv.At(at + 2, l).F, inv.At(at + 3, l).F);
							WriteColor(*PassTarget.Colors[c], px, py, color, desc.Blend);
						}
					}
				}
			}
		}
	}

	f32 StoredDepth(i32 inX, i32 inY) const
	{
		f32 z;
		cr::MemCopy(&z, PassTarget.Depth->Texel(0, PassTarget.DepthLayer, inX, inY), 4);
		return z;
	}

	void WriteColor(SwTexture& inoutTarget, i32 inX, i32 inY, cr::Float4 inColor, BlendMode inBlend)
	{
		if (inBlend != BlendMode::eOPAQUE)
		{
			const cr::Float4 dst = inoutTarget.Fetch(0, PassTarget.ColorLayer, inX, inY);
			if (inoutTarget.Format == PixelFormat::eRGB_A8 || inoutTarget.Format == PixelFormat::eRGB_A8_S_RGB)
			{
				inColor = cr::Clamp(inColor, 0.0f, 1.0f);
			}
			if (inBlend == BlendMode::eALPHA)
			{
				const f32 a = inColor.a;
				inColor = inColor * a + dst * (1.0f - a);
				inColor.a = a + dst.a * (1.0f - a);
			}
			else
			{
				inColor += dst;
			}
		}
		if (inoutTarget.Format == PixelFormat::eRGB_A8)
		{ // fast path: the back buffer
			u8* p = inoutTarget.Texel(0, PassTarget.ColorLayer, inX, inY);
			for (i32 i = 0; i < 4; ++i)
			{
				p[i] = u8(cr::LRound(cr::Clamp(inColor[i], 0.0f, 1.0f) * 255.0f));
			}
			return;
		}
		inoutTarget.Store(0, PassTarget.ColorLayer, inX, inY, inColor);
	}

	IWindow* Window = nullptr;
	DeviceCaps CapsInfo;
	ThreadPool Pool;
	bool Warned = false;

	HandlePool<SwBuffer> Buffers;
	HandlePool<cr::SharedPtr<SwTexture>> Textures;
	HandlePool<cr::SharedPtr<SwSampler>> Samplers;
	HandlePool<SwShader> Shaders;
	HandlePool<cr::SharedPtr<const SwPipeline>> Pipelines;
	HandlePool<SwFramebuffer> Framebuffers;

	SwTexture BackColor, BackDepth;
	cr::Array<u32> Present;

	// Bound state.
	cr::SharedPtr<const SwPipeline> Pipeline;
	BufferBinding VertexBuffer, IndexBuffer;
	IndexType BoundIndexType = IndexType::eU_INT32;
	cr::StaticArray<BufferBinding, cr::kUNIFORM_SLOTS> Uniforms{};
	cr::StaticArray<BufferBinding, cr::kSTORAGE_BUFFER_SLOTS> Storage{};
	cr::StaticArray<TextureBinding, cr::kTEXTURE_SLOTS> Sampled{};

	// Current pass.
	bool InPass = false;
	Target PassTarget;
	cr::Array<cr::SharedPtr<SwTexture>> KeepTarget;
	cr::Array<DrawState> Draws;
	cr::Array<Triangle> Triangles;
	cr::Array<f32> Varyings;
	cr::Array<cr::Array<u32>> Bins;
	i32 TilesX = 0, TilesY = 0;
	cr::Array<f32> ClipScratch;
};

} // namespace

CR_DECLARE_PLUGIN(eRENDER, "sw", "Software", SwDevice)
