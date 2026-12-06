// GLFW window plugin: window, OpenGL context / Vulkan surface, input events.
// Same behavior as the SDL3 plugin (plugins/window/sdl3), so either can be picked with --window.

#include <cr/Log.h>
#include <cr/Plugin.h>
#include <cr/Window.h>

#define GLFW_INCLUDE_NONE
#ifdef CR_GLFW_VULKAN
#include <vulkan/vulkan.h> // before GLFW: enables its Vulkan functions
#endif
#include <GL/glcorearb.h>
#include <GLFW/glfw3.h>
#ifdef _WIN32
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#endif

namespace
{

using cr::Key;

Key TranslateKey(int key)
{
	if (key >= GLFW_KEY_A && key <= GLFW_KEY_Z)
	{
		return Key(int(Key::A) + (key - GLFW_KEY_A));
	}
	if (key >= GLFW_KEY_0 && key <= GLFW_KEY_9)
	{
		return Key(int(Key::Num0) + (key - GLFW_KEY_0));
	}
	if (key >= GLFW_KEY_F1 && key <= GLFW_KEY_F12)
	{
		return Key(int(Key::F1) + (key - GLFW_KEY_F1));
	}
	switch (key)
	{
	case GLFW_KEY_ESCAPE:
		return Key::Escape;
	case GLFW_KEY_ENTER:
		return Key::Enter;
	case GLFW_KEY_SPACE:
		return Key::Space;
	case GLFW_KEY_TAB:
		return Key::Tab;
	case GLFW_KEY_BACKSPACE:
		return Key::Backspace;
	case GLFW_KEY_LEFT:
		return Key::Left;
	case GLFW_KEY_RIGHT:
		return Key::Right;
	case GLFW_KEY_UP:
		return Key::Up;
	case GLFW_KEY_DOWN:
		return Key::Down;
	case GLFW_KEY_LEFT_SHIFT:
		return Key::LeftShift;
	case GLFW_KEY_RIGHT_SHIFT:
		return Key::RightShift;
	case GLFW_KEY_LEFT_CONTROL:
		return Key::LeftCtrl;
	case GLFW_KEY_RIGHT_CONTROL:
		return Key::RightCtrl;
	case GLFW_KEY_LEFT_ALT:
		return Key::LeftAlt;
	case GLFW_KEY_RIGHT_ALT:
		return Key::RightAlt;
	default:
		return Key::Unknown;
	}
}

const char* PlatformName()
{
	switch (glfwGetPlatform())
	{
	case GLFW_PLATFORM_WAYLAND:
		return "wayland";
	case GLFW_PLATFORM_X11:
		return "x11";
	case GLFW_PLATFORM_WIN32:
		return "win32";
	case GLFW_PLATFORM_COCOA:
		return "cocoa";
	default:
		return "other";
	}
}

class GlfwWindow final : public cr::IWindow
{
public:
	~GlfwWindow() override
	{
		if (m_window && m_present.texture)
		{
			glfwMakeContextCurrent(m_window);
			m_present.DeleteFramebuffers(1, &m_present.framebuffer);
			m_present.DeleteTextures(1, &m_present.texture);
		}
		if (m_window)
		{
			glfwDestroyWindow(m_window);
		}
		if (m_initialized)
		{
			glfwTerminate();
		}
	}

	bool Create(const cr::WindowDesc& desc) override
	{
		glfwSetErrorCallback([](int code, const char* message)
		                     { cr::LogError("GLFW error {}: {}", code, message); });
		if (!glfwInit())
		{
			return false;
		}
		m_initialized = true;

		glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
		glfwWindowHint(GLFW_SCALE_FRAMEBUFFER, GLFW_TRUE); // HiDPI: framebuffer in pixels, like SDL
		if (desc.api == cr::GraphicsApi::Vulkan || desc.api == cr::GraphicsApi::Direct3D)
		{
			glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
		}
		else
		{
			// Software kernels (GraphicsApi::None) also get a small GL context: PresentPixels blits with it.
			const bool gl = desc.api == cr::GraphicsApi::OpenGL;
			glfwWindowHint(GLFW_CLIENT_API, GLFW_OPENGL_API);
			glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, gl ? 4 : 3);
			glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, gl ? 5 : 3);
			glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
			glfwWindowHint(GLFW_DEPTH_BITS, gl ? 24 : 0);
			glfwWindowHint(GLFW_STENCIL_BITS, gl ? 8 : 0);
			glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT,
			               gl && desc.debugContext ? GLFW_TRUE : GLFW_FALSE);
		}

		m_window = glfwCreateWindow(desc.width, desc.height, desc.title.c_str(), nullptr, nullptr);
		if (!m_window)
		{
			return false; // the error callback logged why
		}
		glfwSetWindowUserPointer(m_window, this);
		InstallCallbacks();

		if (desc.api != cr::GraphicsApi::Vulkan && desc.api != cr::GraphicsApi::Direct3D)
		{
			glfwMakeContextCurrent(m_window);
			// SDL's software surface is not synchronized to the display either.
			glfwSwapInterval(desc.api == cr::GraphicsApi::OpenGL && desc.vsync ? 1 : 0);
		}
		if (desc.api == cr::GraphicsApi::None && !m_present.Load())
		{
			cr::LogError("GLFW: OpenGL functions for PresentPixels are missing");
			return false;
		}
		cr::LogInfo("GLFW window created (platform: {})", PlatformName());
		return true;
	}

	void PollEvents(cr::InputState& input) override
	{
		input.BeginFrame();
		m_input = &input;
		glfwPollEvents();
		if (glfwWindowShouldClose(m_window))
		{
			input.quitRequested = true;
		}
		m_input = nullptr;
	}

	glm::ivec2 GetFramebufferSize() const override
	{
		int w = 0, h = 0;
		glfwGetFramebufferSize(m_window, &w, &h);
		return {w, h};
	}

	void SetTitle(const std::string& title) override
	{
		glfwSetWindowTitle(m_window, title.c_str());
	}

	void SetRelativeMouse(bool enabled) override
	{
		glfwSetInputMode(m_window, GLFW_CURSOR, enabled ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
		if (glfwRawMouseMotionSupported())
		{
			glfwSetInputMode(m_window, GLFW_RAW_MOUSE_MOTION, enabled ? GLFW_TRUE : GLFW_FALSE);
		}
	}

	void* GetGLProcAddress(const char* name) override
	{
		return reinterpret_cast<void*>(glfwGetProcAddress(name));
	}

	void SwapBuffers() override { glfwSwapBuffers(m_window); }

	// Software kernels: copy an RGBA8 image (top row first) to the window, scaled to fit
	// (nearest filtering, as the SDL plugin's SDL_BlitSurfaceScaled).
	void PresentPixels(const uint32_t* rgba, int width, int height) override
	{
		if (!m_present.texture)
		{
			return;
		}
		Present& p = m_present;
		p.BindTexture(GL_TEXTURE_2D, p.texture);
		if (width != p.width || height != p.height)
		{
			p.TexImage2D(GL_TEXTURE_2D,
			             0,
			             GL_RGBA8,
			             width,
			             height,
			             0,
			             GL_RGBA,
			             GL_UNSIGNED_BYTE,
			             rgba);
			p.width = width;
			p.height = height;
		}
		else
		{
			p.TexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
		}
		const glm::ivec2 size = GetFramebufferSize();
		p.BindFramebuffer(GL_READ_FRAMEBUFFER, p.framebuffer);
		p.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
		// Source rows go bottom-up in GL, so swapping the source y range flips the image upright.
		p.BlitFramebuffer(0, height, width, 0, 0, 0, size.x, size.y, GL_COLOR_BUFFER_BIT, GL_NEAREST);
		glfwSwapBuffers(m_window);
	}

	void* GetNativeWindowHandle() const override
	{
#ifdef _WIN32
		return glfwGetWin32Window(m_window);
#else
		return nullptr;
#endif
	}

#ifdef CR_GLFW_VULKAN
	std::vector<const char*> GetVulkanInstanceExtensions() const override
	{
		uint32_t count = 0;
		const char** names = glfwGetRequiredInstanceExtensions(&count);
		return names ? std::vector<const char*>(names, names + count) : std::vector<const char*>{};
	}

	bool CreateVulkanSurface(void* instance, void* surface) override
	{
		return glfwCreateWindowSurface(static_cast<VkInstance>(instance),
		                               m_window,
		                               nullptr,
		                               static_cast<VkSurfaceKHR*>(surface))
		       == VK_SUCCESS;
	}
#endif

private:
	static GlfwWindow& Self(GLFWwindow* window)
	{
		return *static_cast<GlfwWindow*>(glfwGetWindowUserPointer(window));
	}

	void InstallCallbacks()
	{
		glfwSetKeyCallback(m_window,
		                   [](GLFWwindow* w, int key, int, int action, int)
		                   {
							   if (cr::InputState* in = Self(w).m_input; in && action != GLFW_REPEAT)
							   {
								   in->SetKey(TranslateKey(key), action == GLFW_PRESS);
							   }
						   });
		glfwSetMouseButtonCallback(m_window,
		                           [](GLFWwindow* w, int button, int action, int)
		                           {
									   const int index = button == GLFW_MOUSE_BUTTON_LEFT     ? 0
									                     : button == GLFW_MOUSE_BUTTON_RIGHT  ? 1
									                     : button == GLFW_MOUSE_BUTTON_MIDDLE ? 2
									                                                          : -1;
									   if (cr::InputState* in = Self(w).m_input; in && index >= 0)
									   {
										   in->mouseDown[size_t(index)] = action == GLFW_PRESS;
									   }
								   });
		glfwSetCursorPosCallback(m_window,
		                         [](GLFWwindow* w, double x, double y)
		                         {
									 GlfwWindow& self = Self(w);
									 const glm::vec2 position{float(x), float(y)};
									 if (cr::InputState* in = self.m_input)
									 {
										 in->mousePosition = position;
										 if (self.m_hasCursor)
										 {
											 in->mouseDelta += position - self.m_cursor;
										 }
									 }
									 self.m_cursor = position;
									 self.m_hasCursor = true;
								 });
		glfwSetScrollCallback(m_window,
		                      [](GLFWwindow* w, double, double y)
		                      {
								  if (cr::InputState* in = Self(w).m_input)
								  {
									  in->wheelDelta += float(y);
								  }
							  });
		glfwSetFramebufferSizeCallback(m_window,
		                               [](GLFWwindow* w, int, int)
		                               {
										   if (cr::InputState* in = Self(w).m_input)
										   {
											   in->resized = true;
										   }
									   });
		glfwSetWindowCloseCallback(m_window,
		                           [](GLFWwindow* w)
		                           {
									   if (cr::InputState* in = Self(w).m_input)
									   {
										   in->quitRequested = true;
									   }
								   });
	}

	// The few GL calls PresentPixels needs, loaded through GLFW (no GL loader dependency).
	struct Present
	{
		PFNGLGENTEXTURESPROC GenTextures = nullptr;
		PFNGLDELETETEXTURESPROC DeleteTextures = nullptr;
		PFNGLBINDTEXTUREPROC BindTexture = nullptr;
		PFNGLTEXIMAGE2DPROC TexImage2D = nullptr;
		PFNGLTEXSUBIMAGE2DPROC TexSubImage2D = nullptr;
		PFNGLTEXPARAMETERIPROC TexParameteri = nullptr;
		PFNGLGENFRAMEBUFFERSPROC GenFramebuffers = nullptr;
		PFNGLDELETEFRAMEBUFFERSPROC DeleteFramebuffers = nullptr;
		PFNGLBINDFRAMEBUFFERPROC BindFramebuffer = nullptr;
		PFNGLFRAMEBUFFERTEXTURE2DPROC FramebufferTexture2D = nullptr;
		PFNGLBLITFRAMEBUFFERPROC BlitFramebuffer = nullptr;
		GLuint texture = 0, framebuffer = 0;
		int width = 0, height = 0;

		template<typename F>
		static bool Get(F& f, const char* name)
		{
			f = reinterpret_cast<F>(glfwGetProcAddress(name));
			return f != nullptr;
		}

		bool Load()
		{
			if (!(Get(GenTextures, "glGenTextures") && Get(DeleteTextures, "glDeleteTextures")
			      && Get(BindTexture, "glBindTexture") && Get(TexImage2D, "glTexImage2D")
			      && Get(TexSubImage2D, "glTexSubImage2D") && Get(TexParameteri, "glTexParameteri")
			      && Get(GenFramebuffers, "glGenFramebuffers")
			      && Get(DeleteFramebuffers, "glDeleteFramebuffers")
			      && Get(BindFramebuffer, "glBindFramebuffer")
			      && Get(FramebufferTexture2D, "glFramebufferTexture2D")
			      && Get(BlitFramebuffer, "glBlitFramebuffer")))
			{
				return false;
			}
			GenTextures(1, &texture);
			BindTexture(GL_TEXTURE_2D, texture);
			TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
			width = height = 1;
			GenFramebuffers(1, &framebuffer);
			BindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
			FramebufferTexture2D(GL_READ_FRAMEBUFFER,
			                     GL_COLOR_ATTACHMENT0,
			                     GL_TEXTURE_2D,
			                     texture,
			                     0);
			return true;
		}
	};

	GLFWwindow* m_window = nullptr;
	bool m_initialized = false;
	cr::InputState* m_input = nullptr; // valid during PollEvents()
	glm::vec2 m_cursor{0.0f};
	bool m_hasCursor = false;
	Present m_present;
};

} // namespace

CR_DECLARE_PLUGIN(Window, "glfw", GlfwWindow)
