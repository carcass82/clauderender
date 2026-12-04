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

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <vector>

namespace {

using namespace cr;
using sw::Invocation;
using sw::Program;
using sw::SwSampler;
using sw::SwTexture;

constexpr int kTileSize = 64;
constexpr int kSubPixelBits = 8;   // fixed-point vertex positions, as GPUs do
constexpr int kSubPixel = 1 << kSubPixelBits;
constexpr int kMaxColorTargets = 8;
constexpr float kGuardBand = 16.0f;   // x/y clipping happens only this far outside the viewport

using Bytes = std::vector<uint8_t>;

struct SwBuffer {
    std::shared_ptr<Bytes> data;   // copy-on-write: recorded draws keep the contents they saw
};

struct SwShader {
    std::shared_ptr<const Program> vs, fs;
};

struct SwPipeline {
    PipelineDesc desc;
    std::shared_ptr<const Program> vs, fs;
    // Vertex attributes feeding the vertex shader inputs.
    struct Attribute {
        uint32_t memOffset = 0, scalars = 0;
        int components = 0;   // 0 = not in the vertex layout: (0, 0, 0, 1)
        uint32_t offset = 0;
    };
    std::vector<Attribute> attributes;
    // Varyings: vertex shader outputs packed per vertex, and where each fragment input reads them.
    struct Output {
        uint32_t memOffset = 0, scalars = 0, varying = 0;
        bool flat = false;
    };
    std::vector<Output> outputs;
    struct Input {
        uint32_t memOffset = 0, scalars = 0;
        int varying = -1;   // -1: not written by the vertex shader (zeros)
        bool flat = false, noPerspective = false;
    };
    std::vector<Input> inputs;
    uint32_t varyingScalars = 0;
    std::array<uint32_t, kMaxColorTargets> colorOutput{};   // FS output memory offset per location, or UINT32_MAX
};

struct SwFramebuffer {
    std::vector<std::shared_ptr<SwTexture>> colors;
    std::shared_ptr<SwTexture> depth;
    int depthLayer = -1;
    int width = 0, height = 0;
};

// Everything a fragment needs from the draw call that produced it.
struct DrawState {
    std::shared_ptr<const SwPipeline> pipeline;
    sw::Resources resources;
    std::vector<std::shared_ptr<const void>> keepAlive;   // buffers and textures referenced by `resources`
};

// Screen-space triangle after clipping, ready to rasterize.
struct Triangle {
    int64_t x[3], y[3];      // window position, fixed point (kSubPixelBits)
    float z[3];              // window depth, bias applied
    float invW[3];           // 1 / clip w
    int64_t area;            // twice the signed area in fixed point (> 0: vertices reordered to CCW)
    uint32_t draw;
    uint32_t varyings;       // first float of the 3 vertices' varyings in Pass::varyings
    int minX, minY, maxX, maxY;   // inclusive pixel bounds
    bool frontFacing;
};

struct Target {
    SwTexture* colors[kMaxColorTargets] = {};
    int colorCount = 0;
    SwTexture* depth = nullptr;
    int colorLayer = 0, depthLayer = 0;
    int width = 0, height = 0;
    int vpX = 0, vpY = 0, vpW = 0, vpH = 0;
};

// Polygon vertex during clipping: clip position + varyings.
struct ClipVertex {
    glm::vec4 position;
    uint32_t varyings;   // offset in the clip scratch buffer
};

float DepthBiasUnit(const SwTexture* depth, float maxDepth)
{
    if (!depth || depth->format == Format::Depth24Stencil8) return 1.0f / float(1 << 24);
    int exponent = 0;
    std::frexp(std::max(std::abs(maxDepth), 1e-30f), &exponent);   // maxDepth = m * 2^exponent, m in [0.5, 1)
    return std::ldexp(1.0f, exponent - 1 - 23);
}

bool DepthCompare(CompareOp op, float incoming, float stored)
{
    switch (op) {
    case CompareOp::Never: return false;
    case CompareOp::Less: return incoming < stored;
    case CompareOp::LessEqual: return incoming <= stored;
    case CompareOp::Equal: return incoming == stored;
    case CompareOp::GreaterEqual: return incoming >= stored;
    case CompareOp::Greater: return incoming > stored;
    case CompareOp::NotEqual: return incoming != stored;
    case CompareOp::Always: return true;
    }
    return true;
}

class SwDevice final : public IRenderDevice {
public:
    GraphicsApi RequiredApi() const override { return GraphicsApi::None; }

    bool Init(IWindow& window, const DeviceOptions& /*options*/) override
    {
        m_window = &window;
        m_caps.apiName = "Software rasterizer";
        m_caps.deviceName = std::format("CPU, {} threads", m_pool.Size());
        m_caps.rasterization = true;
        m_caps.computeShaders = false;
        m_caps.maxTextureSize = 16384;
        ResizeBackbuffer();
        return true;
    }

    void Shutdown() override
    {
        m_buffers.Clear();
        m_textures.Clear();
        m_samplers.Clear();
        m_shaders.Clear();
        m_pipelines.Clear();
        m_framebuffers.Clear();
    }

    const DeviceCaps& Caps() const override { return m_caps; }
    std::string ShaderLanguage() const override { return "glsl"; }   // interpreted as SPIR-V
    glm::ivec2 BackbufferSize() const override { return m_window->GetFramebufferSize(); }

    // --- Buffers -----------------------------------------------------------------------------------
    BufferHandle CreateBuffer(const BufferDesc& desc) override
    {
        SwBuffer buffer{std::make_shared<Bytes>(desc.size, uint8_t(0))};
        if (desc.data) std::memcpy(buffer.data->data(), desc.data, desc.size);
        return {m_buffers.Add(buffer)};
    }

    void UpdateBuffer(BufferHandle handle, const void* data, size_t size, size_t offset) override
    {
        SwBuffer* buffer = m_buffers.Get(handle.id);
        if (!buffer || offset + size > buffer->data->size()) {
            LogError("Software rasterizer: UpdateBuffer out of range");
            return;
        }
        if (buffer->data.use_count() > 1)   // a recorded draw still reads the old contents
            buffer->data = std::make_shared<Bytes>(*buffer->data);
        std::memcpy(buffer->data->data() + offset, data, size);
    }

    void DestroyBuffer(BufferHandle handle) override { m_buffers.Remove(handle.id); }

    // --- Textures ----------------------------------------------------------------------------------
    TextureHandle CreateTexture(const TextureDesc& desc) override
    {
        if (desc.type == TextureType::Cube) {
            LogError("Software rasterizer: cube maps are not supported ('{}')", desc.debugName);
            return {};
        }
        auto texture = std::make_shared<SwTexture>();
        if (!texture->Create(desc)) {
            LogError("Software rasterizer: invalid texture '{}'", desc.debugName);
            return {};
        }
        TextureHandle handle{m_textures.Add(texture)};
        if (desc.data) UpdateTexture(handle, desc.data, 0, 0);
        return handle;
    }

    void UpdateTexture(TextureHandle handle, const void* data, int mip, int layer) override
    {
        // shortcut: updates the texture in place, so draws already recorded in the open pass see the
        // new contents; copy-on-write like buffers if a renderer ever updates textures mid-pass.
        auto* texture = m_textures.Get(handle.id);
        if (!texture || mip < 0 || mip >= (*texture)->mips || layer < 0 || layer >= (*texture)->layers) return;
        SwTexture& t = **texture;
        if (t.format == Format::Depth24Stencil8) {
            LogError("Software rasterizer: uploads to Depth24Stencil8 textures are not supported");
            return;
        }
        const size_t layerBytes = size_t(t.Width(mip)) * t.Height(mip) * t.bytesPerTexel;
        std::memcpy(t.levels[size_t(mip)].data() + layerBytes * size_t(layer), data, layerBytes);
    }

    void GenerateMips(TextureHandle handle) override
    {
        if (auto* texture = m_textures.Get(handle.id)) (*texture)->GenerateMips();
    }

    void DestroyTexture(TextureHandle handle) override { m_textures.Remove(handle.id); }

    SamplerHandle CreateSampler(const SamplerDesc& desc) override
    {
        return {m_samplers.Add(std::make_shared<SwSampler>(SwSampler{desc}))};
    }
    void DestroySampler(SamplerHandle handle) override { m_samplers.Remove(handle.id); }

    // --- Shaders and pipelines ---------------------------------------------------------------------
    ShaderHandle CreateShader(const ShaderDesc& desc) override
    {
        if (!desc.compute.empty()) {
            LogError("Software rasterizer: compute shaders are not supported ('{}')", desc.debugName);
            return {};
        }
        SwShader shader;
        shader.vs = LoadStage(desc.vertex, ShaderStage::Vertex, desc.debugName);
        shader.fs = LoadStage(desc.fragment, ShaderStage::Fragment, desc.debugName);
        if (!shader.vs || !shader.fs) return {};
        return {m_shaders.Add(shader)};
    }

    void DestroyShader(ShaderHandle handle) override { m_shaders.Remove(handle.id); }

    PipelineHandle CreatePipeline(const PipelineDesc& desc) override
    {
        const SwShader* shader = m_shaders.Get(desc.shader.id);
        if (!shader) {
            LogError("Software rasterizer: pipeline '{}' has no valid shader", desc.debugName);
            return {};
        }
        auto pipeline = std::make_shared<SwPipeline>();
        pipeline->desc = desc;
        pipeline->vs = shader->vs;
        pipeline->fs = shader->fs;

        for (const sw::Interface& in : shader->vs->inputs) {
            SwPipeline::Attribute a{.memOffset = in.memOffset, .scalars = in.scalars};
            for (const VertexAttribute& va : desc.vertexLayout.attributes)
                if (va.location == in.location) {
                    a.components = int(va.format) + 1;   // Float .. Float4
                    a.offset = va.offset;
                }
            pipeline->attributes.push_back(a);
        }
        for (const sw::Interface& out : shader->vs->outputs) {
            pipeline->outputs.push_back({out.memOffset, out.scalars, pipeline->varyingScalars, out.flat});
            pipeline->varyingScalars += out.scalars;
        }
        for (const sw::Interface& in : shader->fs->inputs) {
            SwPipeline::Input input{.memOffset = in.memOffset, .scalars = in.scalars, .flat = in.flat,
                                    .noPerspective = in.noPerspective};
            for (size_t i = 0; i < shader->vs->outputs.size(); ++i)
                if (shader->vs->outputs[i].location == in.location) {
                    input.varying = int(pipeline->outputs[i].varying);
                    input.scalars = std::min(in.scalars, pipeline->outputs[i].scalars);
                }
            pipeline->inputs.push_back(input);
        }
        pipeline->colorOutput.fill(UINT32_MAX);
        for (const sw::Interface& out : shader->fs->outputs)
            if (out.location < kMaxColorTargets) pipeline->colorOutput[out.location] = out.memOffset;
        return {m_pipelines.Add(pipeline)};
    }

    void DestroyPipeline(PipelineHandle handle) override { m_pipelines.Remove(handle.id); }

    FramebufferHandle CreateFramebuffer(const FramebufferDesc& desc) override
    {
        SwFramebuffer fb;
        for (TextureHandle c : desc.colors)
            if (auto* t = m_textures.Get(c.id)) fb.colors.push_back(*t);
        if (auto* t = m_textures.Get(desc.depth.id)) fb.depth = *t;
        fb.depthLayer = desc.depthLayer;
        const SwTexture* any = !fb.colors.empty() ? fb.colors[0].get() : fb.depth.get();
        if (!any || fb.colors.size() > kMaxColorTargets) {
            LogError("Software rasterizer: invalid framebuffer '{}'", desc.debugName);
            return {};
        }
        fb.width = any->width;
        fb.height = any->height;
        return {m_framebuffers.Add(fb)};
    }

    void DestroyFramebuffer(FramebufferHandle handle) override { m_framebuffers.Remove(handle.id); }

    // --- Frame -------------------------------------------------------------------------------------
    void BeginFrame() override { ResizeBackbuffer(); }

    void EndFrame() override
    {
        if (m_inPass) EndPass();
        // The back buffer is bottom row first (GL); the window wants top row first.
        const int w = m_backColor.width, h = m_backColor.height;
        m_present.resize(size_t(w) * h);
        for (int y = 0; y < h; ++y)
            std::memcpy(&m_present[size_t(h - 1 - y) * w], m_backColor.Texel(0, 0, 0, y), size_t(w) * 4);
        m_window->PresentPixels(m_present.data(), w, h);
    }

    void BeginPass(const PassDesc& pass) override
    {
        if (m_inPass) EndPass();
        m_inPass = true;
        m_target = {};
        m_keepTarget.clear();
        if (SwFramebuffer* fb = m_framebuffers.Get(pass.framebuffer.id)) {
            for (auto& c : fb->colors) {
                m_target.colors[m_target.colorCount++] = c.get();
                m_keepTarget.push_back(c);
            }
            m_target.depth = fb->depth.get();
            if (fb->depth) m_keepTarget.push_back(fb->depth);
            m_target.depthLayer = std::max(fb->depthLayer, 0);
            m_target.width = fb->width;
            m_target.height = fb->height;
        } else {
            m_target.colors[0] = &m_backColor;
            m_target.colorCount = 1;
            m_target.depth = &m_backDepth;
            m_target.width = m_backColor.width;
            m_target.height = m_backColor.height;
        }
        m_target.vpX = pass.viewport.x;
        m_target.vpY = pass.viewport.y;
        m_target.vpW = pass.viewport.width > 0 ? pass.viewport.width : m_target.width;
        m_target.vpH = pass.viewport.height > 0 ? pass.viewport.height : m_target.height;

        // Clears (GL clears the whole attachment, not just the viewport). An attachment of all layers
        // (depthLayer < 0) is cleared in every layer.
        if (pass.clearColor)
            for (int i = 0; i < m_target.colorCount; ++i) Fill(*m_target.colors[i], -1, pass.color);
        if (pass.clearDepth && m_target.depth) {
            SwFramebuffer* fb = m_framebuffers.Get(pass.framebuffer.id);
            Fill(*m_target.depth, fb && fb->depthLayer >= 0 ? fb->depthLayer : -1, glm::vec4(pass.depth));
        }

        m_tilesX = (m_target.width + kTileSize - 1) / kTileSize;
        m_tilesY = (m_target.height + kTileSize - 1) / kTileSize;
        m_bins.assign(size_t(m_tilesX) * m_tilesY, {});
    }

    void EndPass() override
    {
        if (!m_inPass) return;
        m_inPass = false;
        if (!m_triangles.empty()) {
            m_pool.ParallelFor(int(m_bins.size()), [&](int tile) { RasterTile(tile); });
        }
        m_triangles.clear();
        m_varyings.clear();
        m_draws.clear();
        m_bins.clear();
        m_keepTarget.clear();
    }

    // --- State -------------------------------------------------------------------------------------
    void SetPipeline(PipelineHandle handle) override
    {
        auto* p = m_pipelines.Get(handle.id);
        m_pipeline = p ? *p : nullptr;
    }
    void SetVertexBuffer(BufferHandle buffer, size_t offset) override { m_vertexBuffer = {buffer, offset, 0}; }
    void SetIndexBuffer(BufferHandle buffer, IndexType type, size_t offset) override
    {
        m_indexBuffer = {buffer, offset, 0};
        m_indexType = type;
    }
    void BindUniformBuffer(uint32_t slot, BufferHandle buffer, size_t offset, size_t size) override
    {
        if (slot < sw::kMaxBindings) m_uniforms[slot] = {buffer, offset, size};
    }
    void BindStorageBuffer(uint32_t slot, BufferHandle buffer, size_t offset, size_t size) override
    {
        if (slot < sw::kMaxBindings) m_storage[slot] = {buffer, offset, size};
    }
    void BindTexture(uint32_t slot, TextureHandle texture, SamplerHandle sampler) override
    {
        if (slot < sw::kMaxBindings) m_sampled[slot] = {texture, sampler};
    }
    void BindImage(uint32_t, TextureHandle, int, bool) override { Unsupported("storage images (BindImage)"); }

    void Draw(uint32_t vertexCount, uint32_t firstVertex, uint32_t instanceCount) override
    {
        Submit(vertexCount, [&](uint32_t i) { return firstVertex + i; }, instanceCount);
    }

    void DrawIndexed(uint32_t indexCount, uint32_t firstIndex, int32_t baseVertex, uint32_t instanceCount) override
    {
        SwBuffer* ib = m_buffers.Get(m_indexBuffer.buffer.id);
        if (!ib) {
            LogError("Software rasterizer: DrawIndexed without an index buffer");
            return;
        }
        const size_t indexSize = m_indexType == IndexType::UInt16 ? 2 : 4;
        const uint8_t* base = ib->data->data() + m_indexBuffer.offset + size_t(firstIndex) * indexSize;
        if (m_indexBuffer.offset + (size_t(firstIndex) + indexCount) * indexSize > ib->data->size()) {
            LogError("Software rasterizer: index buffer overrun");
            return;
        }
        Submit(indexCount, [&](uint32_t i) {
            uint32_t index;
            if (indexSize == 2) {
                uint16_t v;
                std::memcpy(&v, base + 2 * size_t(i), 2);
                index = v;
            } else {
                std::memcpy(&index, base + 4 * size_t(i), 4);
            }
            return uint32_t(int64_t(index) + baseVertex);
        }, instanceCount);
    }

    void SetComputePipeline(ShaderHandle) override { Unsupported("compute shaders"); }
    void Dispatch(uint32_t, uint32_t, uint32_t) override { Unsupported("compute shaders"); }
    void Barrier() override {}

    bool ReadBackbuffer(std::vector<uint8_t>& rgba, int& width, int& height) override
    {
        if (m_inPass) EndPass();
        width = m_backColor.width;
        height = m_backColor.height;
        rgba.resize(size_t(width) * height * 4);
        for (int y = 0; y < height; ++y)
            std::memcpy(&rgba[size_t(height - 1 - y) * width * 4], m_backColor.Texel(0, 0, 0, y), size_t(width) * 4);
        return !rgba.empty();
    }

private:
    struct BufferBinding {
        BufferHandle buffer;
        size_t offset = 0, size = 0;
    };
    struct TextureBinding {
        TextureHandle texture;
        SamplerHandle sampler;
    };

    void Unsupported(const char* what)
    {
        if (m_warned) return;
        m_warned = true;
        LogError("Software rasterizer: {} not supported", what);
    }

    std::shared_ptr<const Program> LoadStage(const std::string& source, ShaderStage stage, const std::string& name)
    {
        std::vector<uint32_t> spirv = CompileGlsl(source, stage, name, nullptr, true);
        if (spirv.empty()) return nullptr;
        std::string error;
        auto program = Program::Load(spirv, error);
        if (!program)
            LogError("Shader '{}' ({}): {}", name, stage == ShaderStage::Vertex ? "vertex" : "fragment", error);
        return program;
    }

    void ResizeBackbuffer()
    {
        const glm::ivec2 size = glm::max(m_window->GetFramebufferSize(), glm::ivec2(1));
        if (size.x == m_backColor.width && size.y == m_backColor.height && !m_backColor.levels.empty()) return;
        m_backColor.Create({.format = Format::RGBA8, .width = size.x, .height = size.y, .mipLevels = 1});
        m_backDepth.Create({.format = Format::Depth32F, .width = size.x, .height = size.y, .mipLevels = 1});
    }

    // Fills mip 0 of `layer` (-1: all layers) with an encoded value.
    void Fill(SwTexture& t, int layer, const glm::vec4& value)
    {
        std::vector<uint8_t> texel(size_t(t.bytesPerTexel));
        {
            SwTexture one;
            one.Create({.format = t.format, .width = 1, .height = 1, .mipLevels = 1});
            one.Store(0, 0, 0, 0, value);
            std::memcpy(texel.data(), one.Texel(0, 0, 0, 0), texel.size());
        }
        const int first = layer < 0 ? 0 : layer, last = layer < 0 ? t.layers - 1 : std::min(layer, t.layers - 1);
        for (int l = first; l <= last; ++l)
            for (int y = 0; y < t.height; ++y) {
                uint8_t* row = t.Texel(0, l, 0, y);
                for (int x = 0; x < t.width; ++x) std::memcpy(row + size_t(x) * texel.size(), texel.data(), texel.size());
            }
    }

    // Snapshot of the bound resources for the fragments of this draw.
    uint32_t RecordDrawState()
    {
        DrawState state;
        state.pipeline = m_pipeline;
        auto bindBuffer = [&](const BufferBinding& b, sw::Resources::Buffer& out) {
            SwBuffer* buffer = m_buffers.Get(b.buffer.id);
            if (!buffer || b.offset >= buffer->data->size()) return;
            out.data = buffer->data->data() + b.offset;
            out.size = b.size ? std::min(b.size, buffer->data->size() - b.offset) : buffer->data->size() - b.offset;
            state.keepAlive.push_back(buffer->data);
        };
        for (uint32_t i = 0; i < sw::kMaxBindings; ++i) {
            bindBuffer(m_uniforms[i], state.resources.uniforms[i]);
            bindBuffer(m_storage[i], state.resources.storage[i]);
            auto* texture = m_textures.Get(m_sampled[i].texture.id);
            auto* sampler = m_samplers.Get(m_sampled[i].sampler.id);
            if (texture && sampler) {
                state.resources.textures[i] = texture->get();
                state.resources.samplers[i] = sampler->get();
                state.keepAlive.push_back(*texture);
                state.keepAlive.push_back(*sampler);
            }
        }
        m_draws.push_back(std::move(state));
        return uint32_t(m_draws.size() - 1);
    }

    // Vertex shading + primitive assembly + clipping + setup + binning for one draw call.
    template <typename IndexFn>
    void Submit(uint32_t count, IndexFn&& indexOf, uint32_t instanceCount)
    {
        if (!m_inPass) {
            LogError("Software rasterizer: draw outside a pass");
            return;
        }
        if (!m_pipeline || count == 0) return;
        const SwPipeline& pipe = *m_pipeline;
        if (pipe.desc.primitive != PrimitiveType::Triangles) {
            Unsupported("line and point primitives");
            return;
        }
        SwBuffer* vb = m_buffers.Get(m_vertexBuffer.buffer.id);
        if (!vb && !pipe.attributes.empty()) {
            bool needed = false;
            for (const auto& a : pipe.attributes) needed |= a.components > 0;
            if (needed) {
                LogError("Software rasterizer: draw without a vertex buffer");
                return;
            }
        }

        // Unique vertices of the draw (a post-transform cache).
        std::vector<uint32_t> indices(count);
        uint32_t minIndex = UINT32_MAX, maxIndex = 0;
        for (uint32_t i = 0; i < count; ++i) {
            indices[i] = indexOf(i);
            minIndex = std::min(minIndex, indices[i]);
            maxIndex = std::max(maxIndex, indices[i]);
        }
        std::vector<uint32_t> slot(size_t(maxIndex - minIndex) + 1, UINT32_MAX);
        std::vector<uint32_t> unique;
        for (uint32_t& index : indices) {
            uint32_t& s = slot[index - minIndex];
            if (s == UINT32_MAX) {
                s = uint32_t(unique.size());
                unique.push_back(index);
            }
            index = s;
        }

        const uint32_t drawIndex = RecordDrawState();
        const sw::Resources& resources = m_draws[drawIndex].resources;
        const uint32_t stride = 4 + pipe.varyingScalars;   // clip position + varyings
        const size_t vertexBytes = vb ? vb->data->size() : 0;
        const uint8_t* vertexData = vb ? vb->data->data() + m_vertexBuffer.offset : nullptr;
        const uint32_t layoutStride = pipe.desc.vertexLayout.stride;

        for (uint32_t instance = 0; instance < instanceCount; ++instance) {
            // Vertex shading, 4 vertices per interpreter run, chunks in parallel.
            std::vector<float> shaded(unique.size() * stride);
            constexpr uint32_t kChunk = 64;
            const int chunks = int((unique.size() + kChunk - 1) / kChunk);
            m_pool.ParallelFor(chunks, [&](int chunk) {
                Invocation inv(pipe.vs);
                const Program& vs = *pipe.vs;
                const uint32_t begin = uint32_t(chunk) * kChunk;
                const uint32_t end = std::min<uint32_t>(begin + kChunk, uint32_t(unique.size()));
                for (uint32_t first = begin; first < end; first += sw::kLanes) {
                    uint32_t mask = 0;
                    for (int l = 0; l < sw::kLanes && first + uint32_t(l) < end; ++l) {
                        mask |= 1u << l;
                        const uint32_t vertex = unique[first + uint32_t(l)];
                        for (const auto& a : pipe.attributes) {
                            float value[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                            const size_t at = m_vertexBuffer.offset + size_t(vertex) * layoutStride + a.offset;
                            if (a.components > 0 && vertexData && at + size_t(a.components) * 4 <= vertexBytes)
                                std::memcpy(value, vertexData + size_t(vertex) * layoutStride + a.offset,
                                            size_t(a.components) * 4);
                            for (uint32_t s = 0; s < a.scalars && s < 4; ++s) inv.At(a.memOffset + s, l).f = value[s];
                        }
                        if (vs.vertexIndex != UINT32_MAX) inv.At(vs.vertexIndex, l).u = vertex;
                        if (vs.instanceIndex != UINT32_MAX) inv.At(vs.instanceIndex, l).u = instance;
                    }
                    inv.Run(resources, mask);
                    for (int l = 0; l < sw::kLanes && first + uint32_t(l) < end; ++l) {
                        float* out = &shaded[size_t(first + uint32_t(l)) * stride];
                        for (int s = 0; s < 4; ++s)
                            out[s] = vs.position != UINT32_MAX ? inv.At(vs.position + uint32_t(s), l).f : 0.0f;
                        for (const auto& o : pipe.outputs)
                            for (uint32_t s = 0; s < o.scalars; ++s) out[4 + o.varying + s] = inv.At(o.memOffset + s, l).f;
                    }
                }
            });

            for (uint32_t i = 0; i + 2 < count; i += 3)
                AssembleTriangle(pipe, drawIndex, &shaded[size_t(indices[i]) * stride],
                                 &shaded[size_t(indices[i + 1]) * stride], &shaded[size_t(indices[i + 2]) * stride]);
        }
    }

    void AssembleTriangle(const SwPipeline& pipe, uint32_t drawIndex, const float* v0, const float* v1, const float* v2)
    {
        const uint32_t nv = pipe.varyingScalars, stride = 4 + nv;
        m_clipScratch.resize(size_t(stride) * 3);
        float* scratch = m_clipScratch.data();
        const float* src[3] = {v0, v1, v2};
        for (int k = 0; k < 3; ++k) std::memcpy(scratch + size_t(k) * stride, src[k], size_t(stride) * 4);
        // Flat varyings come from the provoking (last) vertex, as in GL.
        for (const auto& o : pipe.outputs)
            if (o.flat)
                for (int k = 0; k < 2; ++k)
                    std::memcpy(scratch + size_t(k) * stride + 4 + o.varying, v2 + 4 + o.varying, size_t(o.scalars) * 4);

        auto pos = [&](uint32_t v) { return glm::vec4(scratch[v], scratch[v + 1], scratch[v + 2], scratch[v + 3]); };
        // Clip planes as dot(plane, position) >= 0: near/far exact, x/y with a guard band, w > 0.
        const glm::vec4 planes[7] = {{0, 0, 1, 1},          {0, 0, -1, 1},          {1, 0, 0, kGuardBand},
                                     {-1, 0, 0, kGuardBand}, {0, 1, 0, kGuardBand}, {0, -1, 0, kGuardBand},
                                     {0, 0, 0, 1}};
        uint32_t outside[3] = {};
        for (int k = 0; k < 3; ++k)
            for (int p = 0; p < 7; ++p)
                if (glm::dot(planes[p], pos(uint32_t(k) * stride)) < (p == 6 ? 1e-6f : 0.0f)) outside[k] |= 1u << p;
        if (outside[0] & outside[1] & outside[2]) return;   // all outside one plane

        std::vector<uint32_t> polygon = {0, stride, 2 * stride}, next;
        if (outside[0] | outside[1] | outside[2]) {
            for (int p = 0; p < 7 && polygon.size() >= 3; ++p) {
                if (!((outside[0] | outside[1] | outside[2]) & (1u << p))) continue;
                next.clear();
                const float bias = p == 6 ? 1e-6f : 0.0f;
                for (size_t i = 0; i < polygon.size(); ++i) {
                    const uint32_t a = polygon[i], b = polygon[(i + 1) % polygon.size()];
                    const float da = glm::dot(planes[p], pos(a)) - bias, db = glm::dot(planes[p], pos(b)) - bias;
                    if (da >= 0.0f) next.push_back(a);
                    if ((da >= 0.0f) != (db >= 0.0f)) {
                        const float t = da / (da - db);
                        const uint32_t at = uint32_t(m_clipScratch.size());
                        m_clipScratch.resize(m_clipScratch.size() + stride);
                        scratch = m_clipScratch.data();
                        for (uint32_t s = 0; s < stride; ++s)
                            scratch[at + s] = scratch[a + s] + (scratch[b + s] - scratch[a + s]) * t;
                        // Flat varyings are not interpolated.
                        for (const auto& o : pipe.outputs)
                            if (o.flat)
                                std::memcpy(scratch + at + 4 + o.varying, scratch + a + 4 + o.varying, size_t(o.scalars) * 4);
                        next.push_back(at);
                    }
                }
                polygon.swap(next);
            }
            if (polygon.size() < 3) return;
        }
        for (size_t i = 1; i + 1 < polygon.size(); ++i)
            SetupTriangle(pipe, drawIndex, polygon[0], polygon[i], polygon[i + 1]);
    }

    void SetupTriangle(const SwPipeline& pipe, uint32_t drawIndex, uint32_t a, uint32_t b, uint32_t c)
    {
        const uint32_t nv = pipe.varyingScalars;
        const float* scratch = m_clipScratch.data();
        const uint32_t verts[3] = {a, b, c};
        Triangle t{};
        float wx[3], wy[3];
        for (int k = 0; k < 3; ++k) {
            const float* v = scratch + verts[k];
            const float invW = 1.0f / v[3];
            wx[k] = float(m_target.vpX) + (v[0] * invW + 1.0f) * 0.5f * float(m_target.vpW);
            wy[k] = float(m_target.vpY) + (v[1] * invW + 1.0f) * 0.5f * float(m_target.vpH);
            t.z[k] = (v[2] * invW + 1.0f) * 0.5f;
            t.invW[k] = invW;
            t.x[k] = std::llround(double(wx[k]) * kSubPixel);
            t.y[k] = std::llround(double(wy[k]) * kSubPixel);
        }
        int64_t area = (t.x[1] - t.x[0]) * (t.y[2] - t.y[0]) - (t.x[2] - t.x[0]) * (t.y[1] - t.y[0]);
        if (area == 0) return;
        t.frontFacing = area > 0;   // counter-clockwise in window space (y up), GL default
        const CullMode cull = pipe.desc.cull;
        if ((cull == CullMode::Back && !t.frontFacing) || (cull == CullMode::Front && t.frontFacing)) return;

        // Polygon offset: factor * max depth slope + units * r.
        if (pipe.desc.depthBiasConstant != 0.0f || pipe.desc.depthBiasSlope != 0.0f) {
            const float ax = wx[1] - wx[0], ay = wy[1] - wy[0], bx = wx[2] - wx[0], by = wy[2] - wy[0];
            const float az = t.z[1] - t.z[0], bz = t.z[2] - t.z[0];
            const float det = ax * by - bx * ay;
            const float dzdx = (az * by - bz * ay) / det, dzdy = (ax * bz - bx * az) / det;
            const float maxZ = std::max({std::abs(t.z[0]), std::abs(t.z[1]), std::abs(t.z[2])});
            const float offset = pipe.desc.depthBiasSlope * std::max(std::abs(dzdx), std::abs(dzdy)) +
                                 pipe.desc.depthBiasConstant * DepthBiasUnit(m_target.depth, maxZ);
            for (float& z : t.z) z += offset;
        }

        // Rasterize counter-clockwise: swap two vertices of clockwise triangles.
        uint32_t order[3] = {0, 1, 2};
        if (area < 0) {
            std::swap(t.x[1], t.x[2]);
            std::swap(t.y[1], t.y[2]);
            std::swap(t.z[1], t.z[2]);
            std::swap(t.invW[1], t.invW[2]);
            std::swap(order[1], order[2]);
            area = -area;
        }
        t.area = area;
        t.draw = drawIndex;
        t.varyings = uint32_t(m_varyings.size());
        for (int k = 0; k < 3; ++k) {
            const float* v = scratch + verts[order[k]] + 4;
            m_varyings.insert(m_varyings.end(), v, v + nv);
        }

        // Pixel bounds: pixel centers (x + 0.5) inside the triangle's box, clamped to viewport and target.
        const int64_t minX = std::min({t.x[0], t.x[1], t.x[2]}), maxX = std::max({t.x[0], t.x[1], t.x[2]});
        const int64_t minY = std::min({t.y[0], t.y[1], t.y[2]}), maxY = std::max({t.y[0], t.y[1], t.y[2]});
        const int clipX0 = std::max(m_target.vpX, 0), clipY0 = std::max(m_target.vpY, 0);
        const int clipX1 = std::min(m_target.vpX + m_target.vpW, m_target.width) - 1;
        const int clipY1 = std::min(m_target.vpY + m_target.vpH, m_target.height) - 1;
        auto toPixel = [](int64_t fixed) { return int((fixed - kSubPixel / 2) >> kSubPixelBits); };
        t.minX = std::max(clipX0, toPixel(minX));
        t.minY = std::max(clipY0, toPixel(minY));
        t.maxX = std::min(clipX1, toPixel(maxX) + 1);
        t.maxY = std::min(clipY1, toPixel(maxY) + 1);
        if (t.minX > t.maxX || t.minY > t.maxY) {
            m_varyings.resize(t.varyings);
            return;
        }

        const uint32_t index = uint32_t(m_triangles.size());
        m_triangles.push_back(t);
        for (int ty = t.minY / kTileSize; ty <= t.maxY / kTileSize; ++ty)
            for (int tx = t.minX / kTileSize; tx <= t.maxX / kTileSize; ++tx)
                m_bins[size_t(ty) * m_tilesX + tx].push_back(index);
    }

    // Draws the binned triangles of one tile, in submission order.
    void RasterTile(int tile)
    {
        const std::vector<uint32_t>& bin = m_bins[size_t(tile)];
        if (bin.empty()) return;
        const int tileX0 = (tile % m_tilesX) * kTileSize, tileY0 = (tile / m_tilesX) * kTileSize;
        const int tileX1 = std::min(tileX0 + kTileSize, m_target.width) - 1;
        const int tileY1 = std::min(tileY0 + kTileSize, m_target.height) - 1;

        // One interpreter state per fragment program used in this tile.
        std::vector<std::unique_ptr<Invocation>> invocations;
        auto invocationFor = [&](const std::shared_ptr<const Program>& program) -> Invocation& {
            for (auto& inv : invocations)
                if (&inv->GetProgram() == program.get()) return *inv;
            invocations.push_back(std::make_unique<Invocation>(program));
            return *invocations.back();
        };

        for (uint32_t index : bin) {
            const Triangle& t = m_triangles[index];
            const DrawState& draw = m_draws[t.draw];
            const SwPipeline& pipe = *draw.pipeline;
            const PipelineDesc& desc = pipe.desc;
            const Program& fs = *pipe.fs;
            Invocation& inv = invocationFor(pipe.fs);
            const float* varyings = m_varyings.data() + t.varyings;
            const uint32_t nv = pipe.varyingScalars;
            const bool lateDepth = fs.fragDepth != UINT32_MAX;
            const bool depthTest = desc.depthTest && m_target.depth;
            const bool shade = !fs.isEmpty || lateDepth;

            const int x0 = std::max(t.minX, tileX0) & ~1, y0 = std::max(t.minY, tileY0) & ~1;
            const int x1 = std::min(t.maxX, tileX1), y1 = std::min(t.maxY, tileY1);

            // Edge functions E_k(p) for the edge opposite to vertex k; inside when >= 0 (top-left rule).
            int64_t ex[3], ey[3], ec[3], bias[3];
            for (int k = 0; k < 3; ++k) {
                const int i = (k + 1) % 3, j = (k + 2) % 3;
                ex[k] = t.y[i] - t.y[j];   // E = ex * px + ey * py + ec
                ey[k] = t.x[j] - t.x[i];
                ec[k] = t.x[i] * t.y[j] - t.x[j] * t.y[i];
                const int64_t dx = t.x[j] - t.x[i], dy = t.y[j] - t.y[i];
                const bool topLeft = dy < 0 || (dy == 0 && dx < 0);
                bias[k] = topLeft ? 0 : -1;
            }
            const double invArea = 1.0 / double(t.area);

            for (int qy = y0; qy <= y1; qy += 2)
                for (int qx = x0; qx <= x1; qx += 2) {
                    uint32_t covered = 0;
                    float bary[4][3];
                    for (int l = 0; l < sw::kLanes; ++l) {
                        const int px = qx + (l & 1), py = qy + (l >> 1);
                        const int64_t sx = int64_t(px) * kSubPixel + kSubPixel / 2;
                        const int64_t sy = int64_t(py) * kSubPixel + kSubPixel / 2;
                        int64_t e[3];
                        for (int k = 0; k < 3; ++k) e[k] = ex[k] * sx + ey[k] * sy + ec[k];
                        if (px >= t.minX && px <= x1 && py >= t.minY && py <= y1 && px >= tileX0 && py >= tileY0 &&
                            e[0] + bias[0] >= 0 && e[1] + bias[1] >= 0 && e[2] + bias[2] >= 0)
                            covered |= 1u << l;
                        for (int k = 0; k < 3; ++k) bary[l][k] = float(double(e[k]) * invArea);
                    }
                    if (!covered) continue;

                    float depth[4];
                    uint32_t pass = covered;
                    for (int l = 0; l < sw::kLanes; ++l) {
                        depth[l] = bary[l][0] * t.z[0] + bary[l][1] * t.z[1] + bary[l][2] * t.z[2];
                        if (!lateDepth && depthTest && (pass >> l & 1)) {
                            const int px = qx + (l & 1), py = qy + (l >> 1);
                            if (!DepthCompare(desc.depthCompare, depth[l], StoredDepth(px, py))) pass &= ~(1u << l);
                        }
                    }
                    if (!pass) continue;

                    uint32_t discarded = 0;
                    if (shade) {
                        for (int l = 0; l < sw::kLanes; ++l) {
                            // Perspective-correct weights.
                            float pw[3], sum = 0.0f;
                            for (int k = 0; k < 3; ++k) sum += pw[k] = bary[l][k] * t.invW[k];
                            for (int k = 0; k < 3; ++k) pw[k] /= sum;
                            for (const auto& in : pipe.inputs) {
                                if (in.varying < 0) {
                                    for (uint32_t s = 0; s < in.scalars; ++s) inv.At(in.memOffset + s, l).u = 0;
                                    continue;
                                }
                                const float* w = in.noPerspective ? bary[l] : pw;
                                for (uint32_t s = 0; s < in.scalars; ++s) {
                                    const uint32_t v = uint32_t(in.varying) + s;
                                    if (in.flat) {   // all three hold the provoking vertex's value
                                        std::memcpy(&inv.At(in.memOffset + s, l), &varyings[v], 4);
                                    } else {
                                        inv.At(in.memOffset + s, l).f =
                                            w[0] * varyings[v] + w[1] * varyings[nv + v] + w[2] * varyings[2 * nv + v];
                                    }
                                }
                            }
                            if (fs.fragCoord != UINT32_MAX) {
                                inv.At(fs.fragCoord, l).f = float(qx + (l & 1)) + 0.5f;
                                inv.At(fs.fragCoord + 1, l).f = float(qy + (l >> 1)) + 0.5f;
                                inv.At(fs.fragCoord + 2, l).f = depth[l];
                                inv.At(fs.fragCoord + 3, l).f = sum;   // 1 / w
                            }
                            if (fs.frontFacing != UINT32_MAX) inv.At(fs.frontFacing, l).u = t.frontFacing ? 1 : 0;
                        }
                        discarded = inv.Run(draw.resources, 0xF);
                    }

                    for (int l = 0; l < sw::kLanes; ++l) {
                        if (!(pass >> l & 1) || (discarded >> l & 1)) continue;
                        const int px = qx + (l & 1), py = qy + (l >> 1);
                        float z = depth[l];
                        if (lateDepth) {
                            z = inv.At(fs.fragDepth, l).f;
                            if (depthTest && !DepthCompare(desc.depthCompare, z, StoredDepth(px, py))) continue;
                        }
                        if (depthTest && desc.depthWrite) {
                            float* stored = reinterpret_cast<float*>(m_target.depth->Texel(0, m_target.depthLayer, px, py));
                            *stored = z;
                        }
                        if (!desc.colorWrite || !shade) continue;
                        for (int c = 0; c < m_target.colorCount; ++c) {
                            const uint32_t at = pipe.colorOutput[size_t(c)];
                            if (at == UINT32_MAX) continue;
                            glm::vec4 color(inv.At(at, l).f, inv.At(at + 1, l).f, inv.At(at + 2, l).f, inv.At(at + 3, l).f);
                            WriteColor(*m_target.colors[c], px, py, color, desc.blend);
                        }
                    }
                }
        }
    }

    float StoredDepth(int x, int y) const
    {
        float z;
        std::memcpy(&z, m_target.depth->Texel(0, m_target.depthLayer, x, y), 4);
        return z;
    }

    void WriteColor(SwTexture& target, int x, int y, glm::vec4 color, BlendMode blend)
    {
        if (blend != BlendMode::Opaque) {
            const glm::vec4 dst = target.Fetch(0, m_target.colorLayer, x, y);
            if (target.format == Format::RGBA8 || target.format == Format::RGBA8_sRGB)
                color = glm::clamp(color, 0.0f, 1.0f);
            color = blend == BlendMode::Alpha ? color * color.a + dst * (1.0f - color.a) : color + dst;
        }
        if (target.format == Format::RGBA8) {   // fast path: the back buffer
            uint8_t* p = target.Texel(0, m_target.colorLayer, x, y);
            for (int i = 0; i < 4; ++i) p[i] = uint8_t(std::lround(std::clamp(color[i], 0.0f, 1.0f) * 255.0f));
            return;
        }
        target.Store(0, m_target.colorLayer, x, y, color);
    }

    IWindow* m_window = nullptr;
    DeviceCaps m_caps;
    ThreadPool m_pool;
    bool m_warned = false;

    HandlePool<SwBuffer> m_buffers;
    HandlePool<std::shared_ptr<SwTexture>> m_textures;
    HandlePool<std::shared_ptr<SwSampler>> m_samplers;
    HandlePool<SwShader> m_shaders;
    HandlePool<std::shared_ptr<const SwPipeline>> m_pipelines;
    HandlePool<SwFramebuffer> m_framebuffers;

    SwTexture m_backColor, m_backDepth;
    std::vector<uint32_t> m_present;

    // Bound state.
    std::shared_ptr<const SwPipeline> m_pipeline;
    BufferBinding m_vertexBuffer, m_indexBuffer;
    IndexType m_indexType = IndexType::UInt32;
    std::array<BufferBinding, sw::kMaxBindings> m_uniforms{}, m_storage{};
    std::array<TextureBinding, sw::kMaxBindings> m_sampled{};

    // Current pass.
    bool m_inPass = false;
    Target m_target;
    std::vector<std::shared_ptr<SwTexture>> m_keepTarget;
    std::vector<DrawState> m_draws;
    std::vector<Triangle> m_triangles;
    std::vector<float> m_varyings;
    std::vector<std::vector<uint32_t>> m_bins;
    int m_tilesX = 0, m_tilesY = 0;
    std::vector<float> m_clipScratch;
};

} // namespace

CR_DECLARE_PLUGIN(Render, "sw", SwDevice)
