#pragma once

#include "cr/Log.h"
#include "cr/RenderDevice.h"

#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace cr {

// CPU image a renderer writes and the device presents. RGBA8, top row first.
struct CpuFramebuffer {
    int width = 0;
    int height = 0;
    std::vector<uint32_t> pixels;
};

// Base for kernels that do not rasterize (path tracers): they provide their own IRenderer
// (CreateRenderer()), which fills framebuffer(); EndFrame() shows it with IWindow::PresentPixels().
// The raster API is stubbed out and reports an error once.
class RendererOnlyDevice : public IRenderDevice {
public:
    GraphicsApi RequiredApi() const override { return GraphicsApi::None; }

    bool Init(IWindow& window, const DeviceOptions& /*options*/) override
    {
        m_window = &window;
        m_caps.rasterization = false;
        return true;
    }

    void Shutdown() override {}
    const DeviceCaps& Caps() const override { return m_caps; }
    std::string ShaderLanguage() const override { return "none"; }

    void BeginFrame() override {}

    void EndFrame() override
    {
        if (!m_framebuffer.pixels.empty())
            m_window->PresentPixels(m_framebuffer.pixels.data(), m_framebuffer.width, m_framebuffer.height);
    }

    glm::ivec2 BackbufferSize() const override { return m_window->GetFramebufferSize(); }

    bool ReadBackbuffer(std::vector<uint8_t>& rgba, int& width, int& height) override
    {
        width = m_framebuffer.width;
        height = m_framebuffer.height;
        rgba.resize(m_framebuffer.pixels.size() * 4);
        std::memcpy(rgba.data(), m_framebuffer.pixels.data(), rgba.size());
        return !rgba.empty();
    }

    // --- Raster API: not supported. ---
    BufferHandle CreateBuffer(const BufferDesc&) override { return Unsupported<BufferHandle>(); }
    void UpdateBuffer(BufferHandle, const void*, size_t, size_t) override { Unsupported(); }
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
    void SetPipeline(PipelineHandle) override { Unsupported(); }
    void SetVertexBuffer(BufferHandle, size_t) override { Unsupported(); }
    void SetIndexBuffer(BufferHandle, IndexType, size_t) override { Unsupported(); }
    void BindUniformBuffer(uint32_t, BufferHandle, size_t, size_t) override { Unsupported(); }
    void BindStorageBuffer(uint32_t, BufferHandle, size_t, size_t) override { Unsupported(); }
    void BindTexture(uint32_t, TextureHandle, SamplerHandle) override { Unsupported(); }
    void BindImage(uint32_t, TextureHandle, int, bool) override { Unsupported(); }
    void Draw(uint32_t, uint32_t, uint32_t) override { Unsupported(); }
    void DrawIndexed(uint32_t, uint32_t, int32_t, uint32_t) override { Unsupported(); }
    void SetComputePipeline(ShaderHandle) override { Unsupported(); }
    void Dispatch(uint32_t, uint32_t, uint32_t) override { Unsupported(); }
    void Barrier() override {}

protected:
    CpuFramebuffer& Framebuffer() { return m_framebuffer; }

    IWindow* m_window = nullptr;
    DeviceCaps m_caps;

private:
    template <typename T = void>
    T Unsupported()
    {
        if (!m_warned)
            LogError("The '{}' kernel has no raster API: use IRenderer via CreateRenderer()", m_caps.apiName);
        m_warned = true;
        if constexpr (!std::is_void_v<T>) return T{};
    }

    CpuFramebuffer m_framebuffer;
    bool m_warned = false;
};

} // namespace cr
