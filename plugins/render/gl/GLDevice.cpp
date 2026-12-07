// OpenGL 4.5 render kernel. Uses direct state access (DSA) everywhere it can.

#include <cr/HandlePool.h>
#include <cr/Log.h>
#include <cr/Plugin.h>
#include <cr/RenderDevice.h>
#include <cr/Types.h>
#include <cr/base/Containers.h>
#include <cr/base/Math.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>

#include <GL/glew.h>

namespace
{

using namespace cr;

struct GLBuffer
{
	GLuint Id = 0;
	usize Size = 0;
};

struct GLTexture
{
	GLuint Id = 0;
	GLenum Target = GL_TEXTURE_2D;
	TextureDesc Desc; // data pointer is not kept
};

struct GLPipeline
{
	PipelineDesc Desc;
	GLuint Program = 0;
	GLuint Vao = 0;
};

struct GLFramebuffer
{
	GLuint Id = 0;
	int Width = 0;
	int Height = 0;
};

struct FormatInfo
{
	GLenum Internal, Format, Type;
};

FormatInfo ToGL(PixelFormat inF)
{
	switch (inF)
	{
	case PixelFormat::eR8:
		return {GL_R8, GL_RED, GL_UNSIGNED_BYTE};
	case PixelFormat::eR_G8:
		return {GL_RG8, GL_RG, GL_UNSIGNED_BYTE};
	case PixelFormat::eRGB_A8:
		return {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
	case PixelFormat::eRGB_A8_S_RGB:
		return {GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE};
	case PixelFormat::eR16_F:
		return {GL_R16F, GL_RED, GL_HALF_FLOAT};
	case PixelFormat::eR_G16_F:
		return {GL_RG16F, GL_RG, GL_HALF_FLOAT};
	case PixelFormat::eRGB_A16_F:
		return {GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT};
	case PixelFormat::eR32_F:
		return {GL_R32F, GL_RED, GL_FLOAT};
	case PixelFormat::eR_G32_F:
		return {GL_RG32F, GL_RG, GL_FLOAT};
	case PixelFormat::eRGB_A32_F:
		return {GL_RGBA32F, GL_RGBA, GL_FLOAT};
	case PixelFormat::eR32_UI:
		return {GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT};
	case PixelFormat::eDEPTH32_F:
		return {GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT};
	case PixelFormat::eDEPTH24_STENCIL8:
		return {GL_DEPTH24_STENCIL8, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8};
	default:
		return {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
	}
}

GLenum ToGL(CompareOp inOp)
{
	constexpr GLenum kTABLE[] = {GL_NEVER, GL_LESS, GL_LEQUAL, GL_EQUAL, GL_GEQUAL, GL_GREATER, GL_NOTEQUAL, GL_ALWAYS};
	return kTABLE[int(inOp)];
}

GLenum ToGL(AddressMode inMode)
{
	constexpr GLenum kTABLE[] = {GL_REPEAT, GL_CLAMP_TO_EDGE, GL_CLAMP_TO_BORDER, GL_MIRRORED_REPEAT};
	return kTABLE[int(inMode)];
}

GLenum ToGL(PrimitiveType inP)
{
	constexpr GLenum kTABLE[] = {GL_TRIANGLES, GL_LINES, GL_POINTS};
	return kTABLE[int(inP)];
}

void SetLabel(GLenum inType, GLuint inId, const cr::String& inName)
{
	if (!inName.empty())
	{
		glObjectLabel(inType, inId, GLsizei(inName.size()), inName.c_str());
	}
}

void GLAPIENTRY
DebugCallback(GLenum /*source*/, GLenum inType, GLuint inId, GLenum inSeverity, GLsizei /*length*/, const GLchar* inMessage, const void* /*user*/)
{
	if (inSeverity == GL_DEBUG_SEVERITY_NOTIFICATION)
	{
		return;
	}
	if (inType == GL_DEBUG_TYPE_ERROR)
	{
		LogError("GL [{}]: {}", inId, inMessage);
	}
	else
	{
		LogWarning("GL [{}]: {}", inId, inMessage);
	}
}

GLuint CompileStage(GLenum inStage, const cr::String& inSource, const cr::String& inName)
{
	GLuint shader = glCreateShader(inStage);
	const char* text = inSource.c_str();
	glShaderSource(shader, 1, &text, nullptr);
	glCompileShader(shader);
	GLint ok = 0;
	glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
	if (!ok)
	{
		char log[4096];
		glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
		const char* kind = inStage == GL_VERTEX_SHADER ? "vertex" : inStage == GL_FRAGMENT_SHADER ? "fragment" : "compute";
		LogError("Shader '{}' ({}) compile error:\n{}", inName, kind, log);
		glDeleteShader(shader);
		return 0;
	}
	return shader;
}

class GLDevice final : public IRenderDevice
{
public:
	GraphicsApi RequiredApi() const override { return GraphicsApi::eOPEN_GL; }

	bool Init(IWindow& inWindow, const DeviceOptions& inOptions) override
	{
		const bool debug = inOptions.Debug;
		Window = &inWindow;
		glewExperimental = GL_TRUE;
		GLenum err = glewInit();
		// A GLX-built GLEW reports "no GLX display" under Wayland/EGL, but the GL entry points are loaded.
		if (err != GLEW_OK && err != GLEW_ERROR_NO_GLX_DISPLAY)
		{
			LogError("glewInit failed: {}", reinterpret_cast<const char*>(glewGetErrorString(err)));
			return false;
		}
		// Not GLEW_VERSION_4_5: that is also false when a driver lacks any entry point GLEW files
		// under 4.5, including ones unused here (seen with Intel's Windows driver).
		GLint major = 0, minor = 0;
		glGetIntegerv(GL_MAJOR_VERSION, &major);
		glGetIntegerv(GL_MINOR_VERSION, &minor);
		if (major < 4 || (major == 4 && minor < 5))
		{
			LogError("OpenGL 4.5 is required, got {}", reinterpret_cast<const char*>(glGetString(GL_VERSION)));
			return false;
		}

		if (debug)
		{
			glEnable(GL_DEBUG_OUTPUT);
			glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
			glDebugMessageCallback(DebugCallback, nullptr);
		}

		CapsInfo.ApiName = cr::String("OpenGL ") + reinterpret_cast<const char*>(glGetString(GL_VERSION));
		CapsInfo.DeviceName = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
		CapsInfo.Rasterization = true;
		CapsInfo.ComputeShaders = true;
		glGetIntegerv(GL_MAX_TEXTURE_SIZE, &CapsInfo.MaxTextureSize);
		Anisotropy = GLEW_ARB_texture_filter_anisotropic || GLEW_EXT_texture_filter_anisotropic;

		glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
		glPixelStorei(GL_PACK_ALIGNMENT, 1);
		glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
		glCreateQueries(GL_TIMESTAMP, GLsizei(TimerQueries.size()), TimerQueries.data());
		return true;
	}

	void Shutdown() override
	{
		if (TimerQueries[0]) // not after a failed Init(): the entry points may be missing
		{
			glDeleteQueries(GLsizei(TimerQueries.size()), TimerQueries.data());
			TimerQueries = {};
		}
		Buffers.ForEach([](GLBuffer& inB) { glDeleteBuffers(1, &inB.Id); });
		Textures.ForEach([](GLTexture& inT) { glDeleteTextures(1, &inT.Id); });
		Samplers.ForEach([](GLuint& inS) { glDeleteSamplers(1, &inS); });
		Shaders.ForEach([](GLuint& inP) { glDeleteProgram(inP); });
		Pipelines.ForEach([](GLPipeline& inP) { glDeleteVertexArrays(1, &inP.Vao); });
		Framebuffers.ForEach([](GLFramebuffer& inF) { glDeleteFramebuffers(1, &inF.Id); });
		Buffers = {};
		Textures = {};
		Samplers = {};
		Shaders = {};
		Pipelines = {};
		Framebuffers = {};
	}

	const DeviceCaps& Caps() const override { return CapsInfo; }
	cr::String ShaderLanguage() const override { return "glsl"; }

	// --- Buffers ---------------------------------------------------------------------------------

	BufferHandle CreateBuffer(const BufferDesc& inDesc) override
	{
		GLBuffer buffer;
		buffer.Size = inDesc.Size;
		glCreateBuffers(1, &buffer.Id);
		glNamedBufferStorage(buffer.Id, GLsizeiptr(inDesc.Size), inDesc.Data, GL_DYNAMIC_STORAGE_BIT);
		SetLabel(GL_BUFFER, buffer.Id, inDesc.DebugName);
		return {Buffers.Add(buffer)};
	}

	void UpdateBuffer(BufferHandle inHandle, const void* inData, usize inSize, usize inOffset) override
	{
		if (GLBuffer* b = Buffers.Get(inHandle.Id))
		{
			glNamedBufferSubData(b->Id, GLintptr(inOffset), GLsizeiptr(inSize), inData);
		}
	}

	void DestroyBuffer(BufferHandle inHandle) override
	{
		if (GLBuffer* b = Buffers.Get(inHandle.Id))
		{
			glDeleteBuffers(1, &b->Id);
		}
		Buffers.Remove(inHandle.Id);
	}

	// --- Textures --------------------------------------------------------------------------------

	TextureHandle CreateTexture(const TextureDesc& inDesc) override
	{
		GLTexture tex;
		tex.Desc = inDesc;
		tex.Desc.Data = nullptr;
		if (tex.Desc.MipLevels <= 0)
		{
			tex.Desc.MipLevels = int(cr::BitWidth(unsigned(cr::Max(inDesc.Width, inDesc.Height))));
		}
		tex.Target = inDesc.Type == TextureType::eCUBE           ? GL_TEXTURE_CUBE_MAP
		             : inDesc.Type == TextureType::eTEX2_D_ARRAY ? GL_TEXTURE_2D_ARRAY
		                                                         : GL_TEXTURE_2D;
		FormatInfo f = ToGL(inDesc.Format);
		glCreateTextures(tex.Target, 1, &tex.Id);
		if (tex.Target == GL_TEXTURE_2D_ARRAY)
		{
			glTextureStorage3D(tex.Id, tex.Desc.MipLevels, f.Internal, inDesc.Width, inDesc.Height, inDesc.Layers);
		}
		else
		{
			glTextureStorage2D(tex.Id, tex.Desc.MipLevels, f.Internal, inDesc.Width, inDesc.Height);
		}
		SetLabel(GL_TEXTURE, tex.Id, inDesc.DebugName);

		TextureHandle handle{Textures.Add(tex)};
		if (inDesc.Data)
		{
			UpdateTexture(handle, inDesc.Data, 0, 0);
		}
		return handle;
	}

	void UpdateTexture(TextureHandle inHandle, const void* inData, int inMip, int inLayer) override
	{
		GLTexture* tex = Textures.Get(inHandle.Id);
		if (!tex)
		{
			return;
		}
		FormatInfo f = ToGL(tex->Desc.Format);
		int w = cr::Max(1, tex->Desc.Width >> inMip);
		int h = cr::Max(1, tex->Desc.Height >> inMip);
		if (tex->Target == GL_TEXTURE_2D)
		{
			glTextureSubImage2D(tex->Id, inMip, 0, 0, w, h, f.Format, f.Type, inData);
		}
		else // arrays and cube maps: layer / face is the z offset
		{
			glTextureSubImage3D(tex->Id, inMip, 0, 0, inLayer, w, h, 1, f.Format, f.Type, inData);
		}
	}

	void GenerateMips(TextureHandle inHandle) override
	{
		if (GLTexture* tex = Textures.Get(inHandle.Id); tex && tex->Desc.MipLevels > 1)
		{
			glGenerateTextureMipmap(tex->Id);
		}
	}

	void DestroyTexture(TextureHandle inHandle) override
	{
		if (GLTexture* t = Textures.Get(inHandle.Id))
		{
			glDeleteTextures(1, &t->Id);
		}
		Textures.Remove(inHandle.Id);
	}

	SamplerHandle CreateSampler(const SamplerDesc& inDesc) override
	{
		GLuint s = 0;
		glCreateSamplers(1, &s);
		GLenum minFilter = inDesc.MinFilter == Filter::eLINEAR ? (inDesc.Mipmaps ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR)
		                                                       : (inDesc.Mipmaps ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST);
		glSamplerParameteri(s, GL_TEXTURE_MIN_FILTER, GLint(minFilter));
		glSamplerParameteri(s, GL_TEXTURE_MAG_FILTER, inDesc.MagFilter == Filter::eLINEAR ? GL_LINEAR : GL_NEAREST);
		for (GLenum axis : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R})
		{
			glSamplerParameteri(s, axis, GLint(ToGL(inDesc.Address)));
		}
		glSamplerParameterfv(s, GL_TEXTURE_BORDER_COLOR, &inDesc.BorderColor.x);
		if (Anisotropy && inDesc.MaxAnisotropy > 1.0f)
		{
			glSamplerParameterf(s, GL_TEXTURE_MAX_ANISOTROPY_EXT, inDesc.MaxAnisotropy);
		}
		if (inDesc.Compare)
		{
			glSamplerParameteri(s, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
			glSamplerParameteri(s, GL_TEXTURE_COMPARE_FUNC, GLint(ToGL(inDesc.CompareOp)));
		}
		return {Samplers.Add(s)};
	}

	void DestroySampler(SamplerHandle inHandle) override
	{
		if (GLuint* s = Samplers.Get(inHandle.Id))
		{
			glDeleteSamplers(1, s);
		}
		Samplers.Remove(inHandle.Id);
	}

	// --- Shaders and pipelines ---------------------------------------------------------------------

	ShaderHandle CreateShader(const ShaderDesc& inDesc) override
	{
		cr::Array<GLuint> stages;
		auto add = [&](GLenum inStage, const cr::String& inSrc)
		{
			if (inSrc.empty())
			{
				return true;
			}
			GLuint s = CompileStage(inStage, inSrc, inDesc.DebugName);
			if (s)
			{
				stages.push_back(s);
			}
			return s != 0;
		};
		bool ok = add(GL_VERTEX_SHADER, inDesc.Vertex) && add(GL_FRAGMENT_SHADER, inDesc.Fragment) && add(GL_COMPUTE_SHADER, inDesc.Compute);

		GLuint program = 0;
		if (ok)
		{
			program = glCreateProgram();
			for (GLuint s : stages)
			{
				glAttachShader(program, s);
			}
			glLinkProgram(program);
			GLint linked = 0;
			glGetProgramiv(program, GL_LINK_STATUS, &linked);
			if (!linked)
			{
				char log[4096];
				glGetProgramInfoLog(program, sizeof(log), nullptr, log);
				LogError("Shader '{}' link error:\n{}", inDesc.DebugName, log);
				glDeleteProgram(program);
				program = 0;
			}
		}
		for (GLuint s : stages)
		{
			glDeleteShader(s);
		}
		if (!program)
		{
			return {};
		}
		SetLabel(GL_PROGRAM, program, inDesc.DebugName);
		return {Shaders.Add(program)};
	}

	void DestroyShader(ShaderHandle inHandle) override
	{
		if (GLuint* p = Shaders.Get(inHandle.Id))
		{
			glDeleteProgram(*p);
		}
		Shaders.Remove(inHandle.Id);
	}

	PipelineHandle CreatePipeline(const PipelineDesc& inDesc) override
	{
		GLuint* program = Shaders.Get(inDesc.Shader.Id);
		if (!program)
		{
			LogError("Pipeline '{}': invalid shader", inDesc.DebugName);
			return {};
		}
		GLPipeline p;
		p.Desc = inDesc;
		p.Program = *program;
		// The VAO holds the vertex format; buffers are attached at draw time to binding 0.
		glCreateVertexArrays(1, &p.Vao);
		for (const VertexAttribute& a : inDesc.VertexLayout.Attributes)
		{
			glEnableVertexArrayAttrib(p.Vao, a.Location);
			glVertexArrayAttribFormat(p.Vao, a.Location, int(a.Format) + 1, GL_FLOAT, GL_FALSE, a.Offset);
			glVertexArrayAttribBinding(p.Vao, a.Location, 0);
		}
		SetLabel(GL_VERTEX_ARRAY, p.Vao, inDesc.DebugName);
		return {Pipelines.Add(p)};
	}

	void DestroyPipeline(PipelineHandle inHandle) override
	{
		if (GLPipeline* p = Pipelines.Get(inHandle.Id))
		{
			glDeleteVertexArrays(1, &p->Vao);
		}
		Pipelines.Remove(inHandle.Id);
	}

	FramebufferHandle CreateFramebuffer(const FramebufferDesc& inDesc) override
	{
		GLFramebuffer fb;
		glCreateFramebuffers(1, &fb.Id);
		auto attach = [&](GLenum inAttachment, TextureHandle inHandle, int inLayer)
		{
			GLTexture* tex = Textures.Get(inHandle.Id);
			if (!tex)
			{
				return;
			}
			if (inLayer >= 0)
			{
				glNamedFramebufferTextureLayer(fb.Id, inAttachment, tex->Id, 0, inLayer);
			}
			else
			{
				glNamedFramebufferTexture(fb.Id, inAttachment, tex->Id, 0);
			}
			fb.Width = tex->Desc.Width;
			fb.Height = tex->Desc.Height;
		};
		cr::Array<GLenum> drawBuffers;
		for (usize i = 0; i < inDesc.Colors.size(); ++i)
		{
			attach(GLenum(GL_COLOR_ATTACHMENT0 + i), inDesc.Colors[i], -1);
			drawBuffers.push_back(GLenum(GL_COLOR_ATTACHMENT0 + i));
		}
		if (inDesc.Depth)
		{
			GLTexture* tex = Textures.Get(inDesc.Depth.Id);
			bool stencil = tex && tex->Desc.Format == PixelFormat::eDEPTH24_STENCIL8;
			attach(stencil ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT, inDesc.Depth, inDesc.DepthLayer);
		}
		if (drawBuffers.empty())
		{
			glNamedFramebufferDrawBuffer(fb.Id, GL_NONE);
		}
		else
		{
			glNamedFramebufferDrawBuffers(fb.Id, GLsizei(drawBuffers.size()), drawBuffers.data());
		}

		GLenum status = glCheckNamedFramebufferStatus(fb.Id, GL_FRAMEBUFFER);
		if (status != GL_FRAMEBUFFER_COMPLETE)
		{
			LogError("Framebuffer '{}' incomplete (0x{:x})", inDesc.DebugName, status);
			glDeleteFramebuffers(1, &fb.Id);
			return {};
		}
		SetLabel(GL_FRAMEBUFFER, fb.Id, inDesc.DebugName);
		return {Framebuffers.Add(fb)};
	}

	void DestroyFramebuffer(FramebufferHandle inHandle) override
	{
		if (GLFramebuffer* f = Framebuffers.Get(inHandle.Id))
		{
			glDeleteFramebuffers(1, &f->Id);
		}
		Framebuffers.Remove(inHandle.Id);
	}

	// --- Frame -------------------------------------------------------------------------------------

	void BeginFrame() override {}

	void EndFrame() override { Window->SwapBuffers(); }

	cr::Int2 BackbufferSize() const override { return Window->GetFramebufferSize(); }

	// Pairs of timestamp queries used in turn, so reading one never waits for the GPU.
	void BeginGpuTimer() override
	{
		for (int i = 0; i < kTIMERS; ++i)
		{
			const int pair = (Timer + i) % kTIMERS; // oldest first: the newest result wins
			GLint available = 0;
			if (TimerPending[pair])
			{
				glGetQueryObjectiv(TimerQueries[pair * 2 + 1], GL_QUERY_RESULT_AVAILABLE, &available);
			}
			if (available)
			{
				GLuint64 begin = 0, end = 0;
				glGetQueryObjectui64v(TimerQueries[pair * 2], GL_QUERY_RESULT, &begin);
				glGetQueryObjectui64v(TimerQueries[pair * 2 + 1], GL_QUERY_RESULT, &end);
				GpuMs = float(double(end - begin) * 1e-6);
				TimerPending[pair] = false;
			}
		}
		TimerOpen = !TimerPending[Timer];
		if (TimerOpen)
		{
			glQueryCounter(TimerQueries[Timer * 2], GL_TIMESTAMP);
		}
	}

	void EndGpuTimer() override
	{
		if (TimerOpen)
		{
			glQueryCounter(TimerQueries[Timer * 2 + 1], GL_TIMESTAMP);
			TimerPending[Timer] = true;
			Timer = (Timer + 1) % kTIMERS;
			TimerOpen = false;
		}
	}

	float GpuTimeMs() const override { return GpuMs; }

	void BeginPass(const PassDesc& inPass) override
	{
		if (!inPass.DebugName.empty())
		{
			glPushDebugGroup(GL_DEBUG_SOURCE_APPLICATION, 0, GLsizei(inPass.DebugName.size()), inPass.DebugName.c_str());
		}
		InDebugGroup = !inPass.DebugName.empty();

		GLuint fbo = 0;
		cr::Int2 size = BackbufferSize();
		if (GLFramebuffer* fb = Framebuffers.Get(inPass.Framebuffer.Id))
		{
			fbo = fb->Id;
			size = {fb->Width, fb->Height};
		}
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glDisable(GL_SCISSOR_TEST); // would limit the clears
		const Viewport& vp = inPass.Viewport;
		glViewport(vp.X, vp.Y, vp.Width > 0 ? vp.Width : size.x, vp.Height > 0 ? vp.Height : size.y);

		// Clears obey the write masks: open them first.
		if (inPass.ClearColor)
		{
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glClearColor(inPass.Color.r, inPass.Color.g, inPass.Color.b, inPass.Color.a);
		}
		if (inPass.ClearDepth)
		{
			glDepthMask(GL_TRUE);
			glClearDepth(inPass.Depth);
		}
		GLbitfield bits = (inPass.ClearColor ? GL_COLOR_BUFFER_BIT : 0) | (inPass.ClearDepth ? GL_DEPTH_BUFFER_BIT : 0);
		if (bits)
		{
			glClear(bits);
		}
	}

	void SetScissor(int inX, int inY, int inWidth, int inHeight) override
	{
		glEnable(GL_SCISSOR_TEST);
		glScissor(inX, inY, inWidth, inHeight);
	}

	void EndPass() override
	{
		glDisable(GL_SCISSOR_TEST); // would also limit blits
		if (InDebugGroup)
		{
			glPopDebugGroup();
		}
		InDebugGroup = false;
	}

	// --- Commands ----------------------------------------------------------------------------------

	void SetPipeline(PipelineHandle inHandle) override
	{
		GLPipeline* p = Pipelines.Get(inHandle.Id);
		if (!p)
		{
			return;
		}
		PipelineId = inHandle.Id;
		const PipelineDesc& d = p->Desc;
		glUseProgram(p->Program);
		glBindVertexArray(p->Vao);

		if (d.Cull == CullMode::eNONE)
		{
			glDisable(GL_CULL_FACE);
		}
		else
		{
			glEnable(GL_CULL_FACE);
			glCullFace(d.Cull == CullMode::eBACK ? GL_BACK : GL_FRONT);
		}
		if (d.DepthTest)
		{
			glEnable(GL_DEPTH_TEST);
		}
		else
		{
			glDisable(GL_DEPTH_TEST);
		}
		glDepthFunc(ToGL(d.DepthCompare));
		glDepthMask(d.DepthWrite ? GL_TRUE : GL_FALSE);
		GLboolean c = d.ColorWrite ? GL_TRUE : GL_FALSE;
		glColorMask(c, c, c, c);

		switch (d.Blend)
		{
		case BlendMode::eOPAQUE:
			glDisable(GL_BLEND);
			break;
		case BlendMode::eALPHA:
			glEnable(GL_BLEND);
			glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
			break;
		case BlendMode::eADDITIVE:
			glEnable(GL_BLEND);
			glBlendFunc(GL_ONE, GL_ONE);
			break;
		}

		if (d.DepthBiasConstant != 0.0f || d.DepthBiasSlope != 0.0f)
		{
			glEnable(GL_POLYGON_OFFSET_FILL);
			glPolygonOffset(d.DepthBiasSlope, d.DepthBiasConstant);
		}
		else
		{
			glDisable(GL_POLYGON_OFFSET_FILL);
		}
	}

	void SetVertexBuffer(BufferHandle inHandle, usize inOffset) override
	{
		GLBuffer* b = Buffers.Get(inHandle.Id);
		if (GLPipeline* p = CurrentPipeline(); b && p)
		{
			glVertexArrayVertexBuffer(p->Vao, 0, b->Id, GLintptr(inOffset), GLsizei(p->Desc.VertexLayout.Stride));
		}
	}

	void SetIndexBuffer(BufferHandle inHandle, IndexType inType, usize inOffset) override
	{
		GLBuffer* b = Buffers.Get(inHandle.Id);
		GLPipeline* p = CurrentPipeline();
		if (!b || !p)
		{
			return;
		}
		glVertexArrayElementBuffer(p->Vao, b->Id);
		IndexType = inType;
		IndexOffset = inOffset;
	}

	void BindUniformBuffer(u32 inSlot, BufferHandle inHandle, usize inOffset, usize inSize) override
	{
		BindRange(GL_UNIFORM_BUFFER, inSlot, inHandle, inOffset, inSize);
	}

	void BindStorageBuffer(u32 inSlot, BufferHandle inHandle, usize inOffset, usize inSize) override
	{
		BindRange(GL_SHADER_STORAGE_BUFFER, inSlot, inHandle, inOffset, inSize);
	}

	void BindTexture(u32 inSlot, TextureHandle inTexture, SamplerHandle inSampler) override
	{
		GLTexture* t = Textures.Get(inTexture.Id);
		GLuint* s = Samplers.Get(inSampler.Id);
		glBindTextureUnit(inSlot, t ? t->Id : 0);
		glBindSampler(inSlot, s ? *s : 0);
	}

	void BindImage(u32 inSlot, TextureHandle inTexture, int inMip, bool inWrite) override
	{
		if (GLTexture* t = Textures.Get(inTexture.Id))
		{
			glBindImageTexture(inSlot, t->Id, inMip, GL_TRUE, 0, inWrite ? GL_READ_WRITE : GL_READ_ONLY, ToGL(t->Desc.Format).Internal);
		}
	}

	void Draw(u32 inVertexCount, u32 inFirstVertex, u32 inInstanceCount) override
	{
		GLPipeline* p = CurrentPipeline();
		if (!p)
		{
			return;
		}
		glDrawArraysInstanced(ToGL(p->Desc.Primitive), GLint(inFirstVertex), GLsizei(inVertexCount), GLsizei(inInstanceCount));
	}

	void DrawIndexed(u32 inIndexCount, u32 inFirstIndex, i32 inBaseVertex, u32 inInstanceCount) override
	{
		GLPipeline* p = CurrentPipeline();
		if (!p)
		{
			return;
		}
		usize indexSize = IndexType == IndexType::eU_INT32 ? 4 : 2;
		GLenum type = IndexType == IndexType::eU_INT32 ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT;
		auto* offset = reinterpret_cast<const void*>(IndexOffset + inFirstIndex * indexSize);
		glDrawElementsInstancedBaseVertex(ToGL(p->Desc.Primitive), GLsizei(inIndexCount), type, offset, GLsizei(inInstanceCount), inBaseVertex);
	}

	void SetComputePipeline(ShaderHandle inShader) override
	{
		if (GLuint* p = Shaders.Get(inShader.Id))
		{
			glUseProgram(*p);
		}
		PipelineId = 0;
	}

	void Dispatch(u32 inX, u32 inY, u32 inZ) override { glDispatchCompute(inX, inY, inZ); }

	void Barrier() override { glMemoryBarrier(GL_ALL_BARRIER_BITS); }

	bool ReadBackbuffer(cr::Array<u8>& outRgba, int& outWidth, int& outHeight) override
	{
		cr::Int2 size = BackbufferSize();
		outWidth = size.x;
		outHeight = size.y;
		outRgba.resize(usize(outWidth) * outHeight * 4);
		glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
		glReadBuffer(GL_BACK);
		glReadPixels(0, 0, outWidth, outHeight, GL_RGBA, GL_UNSIGNED_BYTE, outRgba.data());
		// GL rows start at the bottom: flip to top-first.
		cr::Array<u8> row(usize(outWidth) * 4);
		for (int y = 0; y < outHeight / 2; ++y)
		{
			u8* a = &outRgba[usize(y) * outWidth * 4];
			u8* b = &outRgba[usize(outHeight - 1 - y) * outWidth * 4];
			cr::MemCopy(row.data(), a, row.size());
			cr::MemCopy(a, b, row.size());
			cr::MemCopy(b, row.data(), row.size());
		}
		return true;
	}

private:
	GLPipeline* CurrentPipeline() { return Pipelines.Get(PipelineId); }

	void BindRange(GLenum inTarget, u32 inSlot, BufferHandle inHandle, usize inOffset, usize inSize)
	{
		GLBuffer* b = Buffers.Get(inHandle.Id);
		if (!b)
		{
			return;
		}
		if (inOffset == 0 && inSize == 0)
		{
			glBindBufferBase(inTarget, inSlot, b->Id);
		}
		else
		{
			glBindBufferRange(inTarget, inSlot, b->Id, GLintptr(inOffset), GLsizeiptr(inSize ? inSize : b->Size - inOffset));
		}
	}

	IWindow* Window = nullptr;
	DeviceCaps CapsInfo;
	bool Anisotropy = false;
	bool InDebugGroup = false;

	HandlePool<GLBuffer> Buffers;
	HandlePool<GLTexture> Textures;
	HandlePool<GLuint> Samplers;
	HandlePool<GLuint> Shaders;
	HandlePool<GLPipeline> Pipelines;
	HandlePool<GLFramebuffer> Framebuffers;

	static constexpr int kTIMERS = 4;
	cr::StaticArray<GLuint, kTIMERS * 2> TimerQueries{};
	cr::StaticArray<bool, kTIMERS> TimerPending{};
	int Timer = 0;
	bool TimerOpen = false;
	float GpuMs = -1.0f;

	u32 PipelineId = 0; // current graphics pipeline
	IndexType IndexType = IndexType::eU_INT32;
	usize IndexOffset = 0;
};

} // namespace

CR_DECLARE_PLUGIN(eRENDER, "gl", "OpenGL Raster", GLDevice)
