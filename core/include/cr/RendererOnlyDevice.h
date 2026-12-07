#pragma once

#include "cr/Log.h"
#include "cr/RenderDevice.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

namespace cr
{

// CPU image a renderer writes and the device presents. RGBA8, top row first.
struct CpuFramebuffer
{
	int Width = 0;
	int Height = 0;
	cr::Array<u32> Pixels;
	float GpuMs = -1.0f; // GPU time of the renderer's last frame; negative: not measured
};

// Base for kernels that do not rasterize (path tracers): they provide their own IRenderer
// (CreateRenderer()), which fills framebuffer(); EndFrame() shows it with IWindow::PresentPixels().
// The raster API is stubbed out and reports an error once.
class RendererOnlyDevice : public IRenderDevice
{
public:
	GraphicsApi RequiredApi() const override { return GraphicsApi::eNONE; }

	bool Init(IWindow& inWindow, const DeviceOptions& /*options*/) override
	{
		Window = &inWindow;
		CapsInfo.Rasterization = false;
		return true;
	}

	void Shutdown() override {}
	const DeviceCaps& Caps() const override { return CapsInfo; }
	cr::String ShaderLanguage() const override { return "none"; }

	void BeginFrame() override {}

	void EndFrame() override
	{
		if (!CpuFrame.Pixels.empty())
		{
			Window->PresentPixels(CpuFrame.Pixels.data(), CpuFrame.Width, CpuFrame.Height);
		}
	}

	cr::Int2 BackbufferSize() const override { return Window->GetFramebufferSize(); }
	CpuFramebuffer* CpuTarget() override { return &CpuFrame; }
	float GpuTimeMs() const override { return CpuFrame.GpuMs; }

	bool ReadBackbuffer(cr::Array<u8>& outRgba, int& outWidth, int& outHeight) override
	{
		outWidth = CpuFrame.Width;
		outHeight = CpuFrame.Height;
		outRgba.resize(CpuFrame.Pixels.size() * 4);
		cr::MemCopy(outRgba.data(), CpuFrame.Pixels.data(), outRgba.size());
		return !outRgba.empty();
	}

	// --- Raster API: not supported. ---
	BufferHandle CreateBuffer(const BufferDesc&) override { return Unsupported<BufferHandle>(); }
	void UpdateBuffer(BufferHandle, const void*, usize, usize) override { Unsupported(); }
	void DestroyBuffer(BufferHandle) override {}
	TextureHandle CreateTexture(const TextureDesc&) override { return Unsupported<TextureHandle>(); }
	void UpdateTexture(TextureHandle, const void*, int, int) override { Unsupported(); }
	void GenerateMips(TextureHandle) override {}
	void DestroyTexture(TextureHandle) override {}
	SamplerHandle CreateSampler(const SamplerDesc&) override { return Unsupported<SamplerHandle>(); }
	void DestroySampler(SamplerHandle) override {}
	ShaderHandle CreateShader(const ShaderDesc&) override { return Unsupported<ShaderHandle>(); }
	void DestroyShader(ShaderHandle) override {}
	PipelineHandle CreatePipeline(const PipelineDesc&) override { return Unsupported<PipelineHandle>(); }
	void DestroyPipeline(PipelineHandle) override {}
	FramebufferHandle CreateFramebuffer(const FramebufferDesc&) override { return Unsupported<FramebufferHandle>(); }
	void DestroyFramebuffer(FramebufferHandle) override {}
	void BeginPass(const PassDesc&) override { Unsupported(); }
	void EndPass() override {}
	void SetScissor(int, int, int, int) override { Unsupported(); }
	void SetPipeline(PipelineHandle) override { Unsupported(); }
	void SetVertexBuffer(BufferHandle, usize) override { Unsupported(); }
	void SetIndexBuffer(BufferHandle, IndexType, usize) override { Unsupported(); }
	void BindUniformBuffer(u32, BufferHandle, usize, usize) override { Unsupported(); }
	void BindStorageBuffer(u32, BufferHandle, usize, usize) override { Unsupported(); }
	void BindTexture(u32, TextureHandle, SamplerHandle) override { Unsupported(); }
	void BindImage(u32, TextureHandle, int, bool) override { Unsupported(); }
	void Draw(u32, u32, u32) override { Unsupported(); }
	void DrawIndexed(u32, u32, i32, u32) override { Unsupported(); }
	void SetComputePipeline(ShaderHandle) override { Unsupported(); }
	void Dispatch(u32, u32, u32) override { Unsupported(); }
	void Barrier() override {}

protected:
	CpuFramebuffer& Framebuffer() { return CpuFrame; }

	IWindow* Window = nullptr;
	DeviceCaps CapsInfo;

private:
	template<typename T = void>
	T Unsupported()
	{
		if (!Warned)
		{
			LogError("The '{}' kernel has no raster API: use IRenderer via CreateRenderer()", CapsInfo.ApiName);
		}
		Warned = true;
		if constexpr (!cr::kIS_VOID<T>)
		{
			return T{};
		}
	}

	CpuFramebuffer CpuFrame;
	bool Warned = false;
};

} // namespace cr
