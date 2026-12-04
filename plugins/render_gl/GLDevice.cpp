// OpenGL 4.5 render kernel. Uses direct state access (DSA) everywhere it can.

#include <cr/HandlePool.h>
#include <cr/Log.h>
#include <cr/Plugin.h>
#include <cr/RenderDevice.h>

#include <GL/glew.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <vector>

namespace {

using namespace cr;

struct GLBuffer {
    GLuint id = 0;
    size_t size = 0;
};

struct GLTexture {
    GLuint id = 0;
    GLenum target = GL_TEXTURE_2D;
    TextureDesc desc;   // data pointer is not kept
};

struct GLPipeline {
    PipelineDesc desc;
    GLuint program = 0;
    GLuint vao = 0;
};

struct GLFramebuffer {
    GLuint id = 0;
    int width = 0;
    int height = 0;
};

struct FormatInfo {
    GLenum internal, format, type;
};

FormatInfo ToGL(Format f)
{
    switch (f) {
    case Format::R8: return {GL_R8, GL_RED, GL_UNSIGNED_BYTE};
    case Format::RG8: return {GL_RG8, GL_RG, GL_UNSIGNED_BYTE};
    case Format::RGBA8: return {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
    case Format::RGBA8_sRGB: return {GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE};
    case Format::R16F: return {GL_R16F, GL_RED, GL_HALF_FLOAT};
    case Format::RG16F: return {GL_RG16F, GL_RG, GL_HALF_FLOAT};
    case Format::RGBA16F: return {GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT};
    case Format::R32F: return {GL_R32F, GL_RED, GL_FLOAT};
    case Format::RG32F: return {GL_RG32F, GL_RG, GL_FLOAT};
    case Format::RGBA32F: return {GL_RGBA32F, GL_RGBA, GL_FLOAT};
    case Format::R32UI: return {GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT};
    case Format::Depth32F: return {GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT};
    case Format::Depth24Stencil8: return {GL_DEPTH24_STENCIL8, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8};
    default: return {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
    }
}

GLenum ToGL(CompareOp op)
{
    constexpr GLenum table[] = {GL_NEVER, GL_LESS, GL_LEQUAL, GL_EQUAL, GL_GEQUAL, GL_GREATER, GL_NOTEQUAL, GL_ALWAYS};
    return table[int(op)];
}

GLenum ToGL(AddressMode mode)
{
    constexpr GLenum table[] = {GL_REPEAT, GL_CLAMP_TO_EDGE, GL_CLAMP_TO_BORDER, GL_MIRRORED_REPEAT};
    return table[int(mode)];
}

GLenum ToGL(PrimitiveType p)
{
    constexpr GLenum table[] = {GL_TRIANGLES, GL_LINES, GL_POINTS};
    return table[int(p)];
}

void SetLabel(GLenum type, GLuint id, const std::string& name)
{
    if (!name.empty()) glObjectLabel(type, id, GLsizei(name.size()), name.c_str());
}

void GLAPIENTRY DebugCallback(GLenum /*source*/, GLenum type, GLuint id, GLenum severity, GLsizei /*length*/,
                              const GLchar* message, const void* /*user*/)
{
    if (severity == GL_DEBUG_SEVERITY_NOTIFICATION) return;
    if (type == GL_DEBUG_TYPE_ERROR)
        LogError("GL [{}]: {}", id, message);
    else
        LogWarning("GL [{}]: {}", id, message);
}

GLuint CompileStage(GLenum stage, const std::string& source, const std::string& name)
{
    GLuint shader = glCreateShader(stage);
    const char* text = source.c_str();
    glShaderSource(shader, 1, &text, nullptr);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        const char* kind = stage == GL_VERTEX_SHADER ? "vertex" : stage == GL_FRAGMENT_SHADER ? "fragment" : "compute";
        LogError("Shader '{}' ({}) compile error:\n{}", name, kind, log);
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

class GLDevice final : public IRenderDevice {
public:
    GraphicsApi RequiredApi() const override { return GraphicsApi::OpenGL; }

    bool Init(IWindow& window, const DeviceOptions& options) override
    {
        const bool debug = options.debug;
        m_window = &window;
        glewExperimental = GL_TRUE;
        GLenum err = glewInit();
        // A GLX-built GLEW reports "no GLX display" under Wayland/EGL, but the GL entry points are loaded.
        if (err != GLEW_OK && err != GLEW_ERROR_NO_GLX_DISPLAY) {
            LogError("glewInit failed: {}", reinterpret_cast<const char*>(glewGetErrorString(err)));
            return false;
        }
        // Not GLEW_VERSION_4_5: that is also false when a driver lacks any entry point GLEW files
        // under 4.5, including ones unused here (seen with Intel's Windows driver).
        GLint major = 0, minor = 0;
        glGetIntegerv(GL_MAJOR_VERSION, &major);
        glGetIntegerv(GL_MINOR_VERSION, &minor);
        if (major < 4 || (major == 4 && minor < 5)) {
            LogError("OpenGL 4.5 is required, got {}", reinterpret_cast<const char*>(glGetString(GL_VERSION)));
            return false;
        }

        if (debug) {
            glEnable(GL_DEBUG_OUTPUT);
            glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
            glDebugMessageCallback(DebugCallback, nullptr);
        }

        m_caps.apiName = std::string("OpenGL ") + reinterpret_cast<const char*>(glGetString(GL_VERSION));
        m_caps.deviceName = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
        m_caps.rasterization = true;
        m_caps.computeShaders = true;
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &m_caps.maxTextureSize);
        m_anisotropy = GLEW_ARB_texture_filter_anisotropic || GLEW_EXT_texture_filter_anisotropic;

        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
        return true;
    }

    void Shutdown() override
    {
        m_buffers.ForEach([](GLBuffer& b) { glDeleteBuffers(1, &b.id); });
        m_textures.ForEach([](GLTexture& t) { glDeleteTextures(1, &t.id); });
        m_samplers.ForEach([](GLuint& s) { glDeleteSamplers(1, &s); });
        m_shaders.ForEach([](GLuint& p) { glDeleteProgram(p); });
        m_pipelines.ForEach([](GLPipeline& p) { glDeleteVertexArrays(1, &p.vao); });
        m_framebuffers.ForEach([](GLFramebuffer& f) { glDeleteFramebuffers(1, &f.id); });
        m_buffers = {};
        m_textures = {};
        m_samplers = {};
        m_shaders = {};
        m_pipelines = {};
        m_framebuffers = {};
    }

    const DeviceCaps& Caps() const override { return m_caps; }
    std::string ShaderLanguage() const override { return "glsl"; }

    // --- Buffers ---------------------------------------------------------------------------------

    BufferHandle CreateBuffer(const BufferDesc& desc) override
    {
        GLBuffer buffer;
        buffer.size = desc.size;
        glCreateBuffers(1, &buffer.id);
        glNamedBufferStorage(buffer.id, GLsizeiptr(desc.size), desc.data, GL_DYNAMIC_STORAGE_BIT);
        SetLabel(GL_BUFFER, buffer.id, desc.debugName);
        return {m_buffers.Add(buffer)};
    }

    void UpdateBuffer(BufferHandle handle, const void* data, size_t size, size_t offset) override
    {
        if (GLBuffer* b = m_buffers.Get(handle.id))
            glNamedBufferSubData(b->id, GLintptr(offset), GLsizeiptr(size), data);
    }

    void DestroyBuffer(BufferHandle handle) override
    {
        if (GLBuffer* b = m_buffers.Get(handle.id)) glDeleteBuffers(1, &b->id);
        m_buffers.Remove(handle.id);
    }

    // --- Textures --------------------------------------------------------------------------------

    TextureHandle CreateTexture(const TextureDesc& desc) override
    {
        GLTexture tex;
        tex.desc = desc;
        tex.desc.data = nullptr;
        if (tex.desc.mipLevels <= 0)
            tex.desc.mipLevels = int(std::bit_width(unsigned(std::max(desc.width, desc.height))));
        tex.target = desc.type == TextureType::Cube         ? GL_TEXTURE_CUBE_MAP
                     : desc.type == TextureType::Tex2DArray ? GL_TEXTURE_2D_ARRAY
                                                            : GL_TEXTURE_2D;
        FormatInfo f = ToGL(desc.format);
        glCreateTextures(tex.target, 1, &tex.id);
        if (tex.target == GL_TEXTURE_2D_ARRAY)
            glTextureStorage3D(tex.id, tex.desc.mipLevels, f.internal, desc.width, desc.height, desc.layers);
        else
            glTextureStorage2D(tex.id, tex.desc.mipLevels, f.internal, desc.width, desc.height);
        SetLabel(GL_TEXTURE, tex.id, desc.debugName);

        TextureHandle handle{m_textures.Add(tex)};
        if (desc.data) UpdateTexture(handle, desc.data, 0, 0);
        return handle;
    }

    void UpdateTexture(TextureHandle handle, const void* data, int mip, int layer) override
    {
        GLTexture* tex = m_textures.Get(handle.id);
        if (!tex) return;
        FormatInfo f = ToGL(tex->desc.format);
        int w = std::max(1, tex->desc.width >> mip);
        int h = std::max(1, tex->desc.height >> mip);
        if (tex->target == GL_TEXTURE_2D)
            glTextureSubImage2D(tex->id, mip, 0, 0, w, h, f.format, f.type, data);
        else   // arrays and cube maps: layer / face is the z offset
            glTextureSubImage3D(tex->id, mip, 0, 0, layer, w, h, 1, f.format, f.type, data);
    }

    void GenerateMips(TextureHandle handle) override
    {
        if (GLTexture* tex = m_textures.Get(handle.id); tex && tex->desc.mipLevels > 1)
            glGenerateTextureMipmap(tex->id);
    }

    void DestroyTexture(TextureHandle handle) override
    {
        if (GLTexture* t = m_textures.Get(handle.id)) glDeleteTextures(1, &t->id);
        m_textures.Remove(handle.id);
    }

    SamplerHandle CreateSampler(const SamplerDesc& desc) override
    {
        GLuint s = 0;
        glCreateSamplers(1, &s);
        GLenum minFilter = desc.minFilter == Filter::Linear
                               ? (desc.mipmaps ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR)
                               : (desc.mipmaps ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST);
        glSamplerParameteri(s, GL_TEXTURE_MIN_FILTER, GLint(minFilter));
        glSamplerParameteri(s, GL_TEXTURE_MAG_FILTER, desc.magFilter == Filter::Linear ? GL_LINEAR : GL_NEAREST);
        for (GLenum axis : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R})
            glSamplerParameteri(s, axis, GLint(ToGL(desc.address)));
        glSamplerParameterfv(s, GL_TEXTURE_BORDER_COLOR, &desc.borderColor.x);
        if (m_anisotropy && desc.maxAnisotropy > 1.0f)
            glSamplerParameterf(s, GL_TEXTURE_MAX_ANISOTROPY_EXT, desc.maxAnisotropy);
        if (desc.compare) {
            glSamplerParameteri(s, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
            glSamplerParameteri(s, GL_TEXTURE_COMPARE_FUNC, GLint(ToGL(desc.compareOp)));
        }
        return {m_samplers.Add(s)};
    }

    void DestroySampler(SamplerHandle handle) override
    {
        if (GLuint* s = m_samplers.Get(handle.id)) glDeleteSamplers(1, s);
        m_samplers.Remove(handle.id);
    }

    // --- Shaders and pipelines ---------------------------------------------------------------------

    ShaderHandle CreateShader(const ShaderDesc& desc) override
    {
        std::vector<GLuint> stages;
        auto add = [&](GLenum stage, const std::string& src) {
            if (src.empty()) return true;
            GLuint s = CompileStage(stage, src, desc.debugName);
            if (s) stages.push_back(s);
            return s != 0;
        };
        bool ok = add(GL_VERTEX_SHADER, desc.vertex) && add(GL_FRAGMENT_SHADER, desc.fragment) &&
                  add(GL_COMPUTE_SHADER, desc.compute);

        GLuint program = 0;
        if (ok) {
            program = glCreateProgram();
            for (GLuint s : stages) glAttachShader(program, s);
            glLinkProgram(program);
            GLint linked = 0;
            glGetProgramiv(program, GL_LINK_STATUS, &linked);
            if (!linked) {
                char log[4096];
                glGetProgramInfoLog(program, sizeof(log), nullptr, log);
                LogError("Shader '{}' link error:\n{}", desc.debugName, log);
                glDeleteProgram(program);
                program = 0;
            }
        }
        for (GLuint s : stages) glDeleteShader(s);
        if (!program) return {};
        SetLabel(GL_PROGRAM, program, desc.debugName);
        return {m_shaders.Add(program)};
    }

    void DestroyShader(ShaderHandle handle) override
    {
        if (GLuint* p = m_shaders.Get(handle.id)) glDeleteProgram(*p);
        m_shaders.Remove(handle.id);
    }

    PipelineHandle CreatePipeline(const PipelineDesc& desc) override
    {
        GLuint* program = m_shaders.Get(desc.shader.id);
        if (!program) {
            LogError("Pipeline '{}': invalid shader", desc.debugName);
            return {};
        }
        GLPipeline p;
        p.desc = desc;
        p.program = *program;
        // The VAO holds the vertex format; buffers are attached at draw time to binding 0.
        glCreateVertexArrays(1, &p.vao);
        for (const VertexAttribute& a : desc.vertexLayout.attributes) {
            glEnableVertexArrayAttrib(p.vao, a.location);
            glVertexArrayAttribFormat(p.vao, a.location, int(a.format) + 1, GL_FLOAT, GL_FALSE, a.offset);
            glVertexArrayAttribBinding(p.vao, a.location, 0);
        }
        SetLabel(GL_VERTEX_ARRAY, p.vao, desc.debugName);
        return {m_pipelines.Add(p)};
    }

    void DestroyPipeline(PipelineHandle handle) override
    {
        if (GLPipeline* p = m_pipelines.Get(handle.id)) glDeleteVertexArrays(1, &p->vao);
        m_pipelines.Remove(handle.id);
    }

    FramebufferHandle CreateFramebuffer(const FramebufferDesc& desc) override
    {
        GLFramebuffer fb;
        glCreateFramebuffers(1, &fb.id);
        auto attach = [&](GLenum attachment, TextureHandle handle, int layer) {
            GLTexture* tex = m_textures.Get(handle.id);
            if (!tex) return;
            if (layer >= 0)
                glNamedFramebufferTextureLayer(fb.id, attachment, tex->id, 0, layer);
            else
                glNamedFramebufferTexture(fb.id, attachment, tex->id, 0);
            fb.width = tex->desc.width;
            fb.height = tex->desc.height;
        };
        std::vector<GLenum> drawBuffers;
        for (size_t i = 0; i < desc.colors.size(); ++i) {
            attach(GLenum(GL_COLOR_ATTACHMENT0 + i), desc.colors[i], -1);
            drawBuffers.push_back(GLenum(GL_COLOR_ATTACHMENT0 + i));
        }
        if (desc.depth) {
            GLTexture* tex = m_textures.Get(desc.depth.id);
            bool stencil = tex && tex->desc.format == Format::Depth24Stencil8;
            attach(stencil ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT, desc.depth, desc.depthLayer);
        }
        if (drawBuffers.empty())
            glNamedFramebufferDrawBuffer(fb.id, GL_NONE);
        else
            glNamedFramebufferDrawBuffers(fb.id, GLsizei(drawBuffers.size()), drawBuffers.data());

        GLenum status = glCheckNamedFramebufferStatus(fb.id, GL_FRAMEBUFFER);
        if (status != GL_FRAMEBUFFER_COMPLETE) {
            LogError("Framebuffer '{}' incomplete (0x{:x})", desc.debugName, status);
            glDeleteFramebuffers(1, &fb.id);
            return {};
        }
        SetLabel(GL_FRAMEBUFFER, fb.id, desc.debugName);
        return {m_framebuffers.Add(fb)};
    }

    void DestroyFramebuffer(FramebufferHandle handle) override
    {
        if (GLFramebuffer* f = m_framebuffers.Get(handle.id)) glDeleteFramebuffers(1, &f->id);
        m_framebuffers.Remove(handle.id);
    }

    // --- Frame -------------------------------------------------------------------------------------

    void BeginFrame() override {}

    void EndFrame() override { m_window->SwapBuffers(); }

    glm::ivec2 BackbufferSize() const override { return m_window->GetFramebufferSize(); }

    void BeginPass(const PassDesc& pass) override
    {
        if (!pass.debugName.empty())
            glPushDebugGroup(GL_DEBUG_SOURCE_APPLICATION, 0, GLsizei(pass.debugName.size()), pass.debugName.c_str());
        m_inDebugGroup = !pass.debugName.empty();

        GLuint fbo = 0;
        glm::ivec2 size = BackbufferSize();
        if (GLFramebuffer* fb = m_framebuffers.Get(pass.framebuffer.id)) {
            fbo = fb->id;
            size = {fb->width, fb->height};
        }
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        const Viewport& vp = pass.viewport;
        glViewport(vp.x, vp.y, vp.width > 0 ? vp.width : size.x, vp.height > 0 ? vp.height : size.y);

        // Clears obey the write masks: open them first.
        if (pass.clearColor) {
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glClearColor(pass.color.r, pass.color.g, pass.color.b, pass.color.a);
        }
        if (pass.clearDepth) {
            glDepthMask(GL_TRUE);
            glClearDepth(pass.depth);
        }
        GLbitfield bits = (pass.clearColor ? GL_COLOR_BUFFER_BIT : 0) | (pass.clearDepth ? GL_DEPTH_BUFFER_BIT : 0);
        if (bits) glClear(bits);
    }

    void EndPass() override
    {
        if (m_inDebugGroup) glPopDebugGroup();
        m_inDebugGroup = false;
    }

    // --- Commands ----------------------------------------------------------------------------------

    void SetPipeline(PipelineHandle handle) override
    {
        GLPipeline* p = m_pipelines.Get(handle.id);
        if (!p) return;
        m_pipelineId = handle.id;
        const PipelineDesc& d = p->desc;
        glUseProgram(p->program);
        glBindVertexArray(p->vao);

        if (d.cull == CullMode::None) {
            glDisable(GL_CULL_FACE);
        } else {
            glEnable(GL_CULL_FACE);
            glCullFace(d.cull == CullMode::Back ? GL_BACK : GL_FRONT);
        }
        if (d.depthTest) glEnable(GL_DEPTH_TEST); else glDisable(GL_DEPTH_TEST);
        glDepthFunc(ToGL(d.depthCompare));
        glDepthMask(d.depthWrite ? GL_TRUE : GL_FALSE);
        GLboolean c = d.colorWrite ? GL_TRUE : GL_FALSE;
        glColorMask(c, c, c, c);

        switch (d.blend) {
        case BlendMode::Opaque: glDisable(GL_BLEND); break;
        case BlendMode::Alpha:
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            break;
        case BlendMode::Additive:
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE);
            break;
        }

        if (d.depthBiasConstant != 0.0f || d.depthBiasSlope != 0.0f) {
            glEnable(GL_POLYGON_OFFSET_FILL);
            glPolygonOffset(d.depthBiasSlope, d.depthBiasConstant);
        } else {
            glDisable(GL_POLYGON_OFFSET_FILL);
        }
    }

    void SetVertexBuffer(BufferHandle handle, size_t offset) override
    {
        GLBuffer* b = m_buffers.Get(handle.id);
        if (GLPipeline* p = CurrentPipeline(); b && p)
            glVertexArrayVertexBuffer(p->vao, 0, b->id, GLintptr(offset), GLsizei(p->desc.vertexLayout.stride));
    }

    void SetIndexBuffer(BufferHandle handle, IndexType type, size_t offset) override
    {
        GLBuffer* b = m_buffers.Get(handle.id);
        GLPipeline* p = CurrentPipeline();
        if (!b || !p) return;
        glVertexArrayElementBuffer(p->vao, b->id);
        m_indexType = type;
        m_indexOffset = offset;
    }

    void BindUniformBuffer(uint32_t slot, BufferHandle handle, size_t offset, size_t size) override
    {
        BindRange(GL_UNIFORM_BUFFER, slot, handle, offset, size);
    }

    void BindStorageBuffer(uint32_t slot, BufferHandle handle, size_t offset, size_t size) override
    {
        BindRange(GL_SHADER_STORAGE_BUFFER, slot, handle, offset, size);
    }

    void BindTexture(uint32_t slot, TextureHandle texture, SamplerHandle sampler) override
    {
        GLTexture* t = m_textures.Get(texture.id);
        GLuint* s = m_samplers.Get(sampler.id);
        glBindTextureUnit(slot, t ? t->id : 0);
        glBindSampler(slot, s ? *s : 0);
    }

    void BindImage(uint32_t slot, TextureHandle texture, int mip, bool write) override
    {
        if (GLTexture* t = m_textures.Get(texture.id))
            glBindImageTexture(slot, t->id, mip, GL_TRUE, 0, write ? GL_READ_WRITE : GL_READ_ONLY,
                               ToGL(t->desc.format).internal);
    }

    void Draw(uint32_t vertexCount, uint32_t firstVertex, uint32_t instanceCount) override
    {
        GLPipeline* p = CurrentPipeline();
        if (!p) return;
        glDrawArraysInstanced(ToGL(p->desc.primitive), GLint(firstVertex), GLsizei(vertexCount),
                              GLsizei(instanceCount));
    }

    void DrawIndexed(uint32_t indexCount, uint32_t firstIndex, int32_t baseVertex, uint32_t instanceCount) override
    {
        GLPipeline* p = CurrentPipeline();
        if (!p) return;
        size_t indexSize = m_indexType == IndexType::UInt32 ? 4 : 2;
        GLenum type = m_indexType == IndexType::UInt32 ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT;
        auto* offset = reinterpret_cast<const void*>(m_indexOffset + firstIndex * indexSize);
        glDrawElementsInstancedBaseVertex(ToGL(p->desc.primitive), GLsizei(indexCount), type, offset,
                                          GLsizei(instanceCount), baseVertex);
    }

    void SetComputePipeline(ShaderHandle shader) override
    {
        if (GLuint* p = m_shaders.Get(shader.id)) glUseProgram(*p);
        m_pipelineId = 0;
    }

    void Dispatch(uint32_t x, uint32_t y, uint32_t z) override { glDispatchCompute(x, y, z); }

    void Barrier() override { glMemoryBarrier(GL_ALL_BARRIER_BITS); }

    bool ReadBackbuffer(std::vector<uint8_t>& rgba, int& width, int& height) override
    {
        glm::ivec2 size = BackbufferSize();
        width = size.x;
        height = size.y;
        rgba.resize(size_t(width) * height * 4);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        glReadBuffer(GL_BACK);
        glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
        // GL rows start at the bottom: flip to top-first.
        std::vector<uint8_t> row(size_t(width) * 4);
        for (int y = 0; y < height / 2; ++y) {
            uint8_t* a = &rgba[size_t(y) * width * 4];
            uint8_t* b = &rgba[size_t(height - 1 - y) * width * 4];
            std::memcpy(row.data(), a, row.size());
            std::memcpy(a, b, row.size());
            std::memcpy(b, row.data(), row.size());
        }
        return true;
    }

private:
    GLPipeline* CurrentPipeline() { return m_pipelines.Get(m_pipelineId); }

    void BindRange(GLenum target, uint32_t slot, BufferHandle handle, size_t offset, size_t size)
    {
        GLBuffer* b = m_buffers.Get(handle.id);
        if (!b) return;
        if (offset == 0 && size == 0)
            glBindBufferBase(target, slot, b->id);
        else
            glBindBufferRange(target, slot, b->id, GLintptr(offset), GLsizeiptr(size ? size : b->size - offset));
    }

    IWindow* m_window = nullptr;
    DeviceCaps m_caps;
    bool m_anisotropy = false;
    bool m_inDebugGroup = false;

    HandlePool<GLBuffer> m_buffers;
    HandlePool<GLTexture> m_textures;
    HandlePool<GLuint> m_samplers;
    HandlePool<GLuint> m_shaders;
    HandlePool<GLPipeline> m_pipelines;
    HandlePool<GLFramebuffer> m_framebuffers;

    uint32_t m_pipelineId = 0;   // current graphics pipeline
    IndexType m_indexType = IndexType::UInt32;
    size_t m_indexOffset = 0;
};

} // namespace

CR_DECLARE_PLUGIN(Render, "gl", GLDevice)
