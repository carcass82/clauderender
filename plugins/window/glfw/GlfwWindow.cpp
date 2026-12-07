// GLFW window plugin: window, OpenGL context / Vulkan surface, input events.
// Same behavior as the SDL3 plugin (plugins/window/sdl3), so either can be picked with --window.

#include <cr/Log.h>
#include <cr/Plugin.h>
#include <cr/Types.h>
#include <cr/Window.h>
#include <cr/base/Containers.h>
#include <cr/base/MathTypes.h>
#include <cr/base/String.h>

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

Key TranslateKey(int inKey)
{
	if (inKey >= GLFW_KEY_A && inKey <= GLFW_KEY_Z)
	{
		return Key(int(Key::eA) + (inKey - GLFW_KEY_A));
	}
	if (inKey >= GLFW_KEY_0 && inKey <= GLFW_KEY_9)
	{
		return Key(int(Key::eNUM0) + (inKey - GLFW_KEY_0));
	}
	if (inKey >= GLFW_KEY_F1 && inKey <= GLFW_KEY_F12)
	{
		return Key(int(Key::eF1) + (inKey - GLFW_KEY_F1));
	}
	switch (inKey)
	{
	case GLFW_KEY_ESCAPE:
		return Key::eESCAPE;
	case GLFW_KEY_ENTER:
		return Key::eENTER;
	case GLFW_KEY_SPACE:
		return Key::eSPACE;
	case GLFW_KEY_TAB:
		return Key::eTAB;
	case GLFW_KEY_BACKSPACE:
		return Key::eBACKSPACE;
	case GLFW_KEY_DELETE:
		return Key::eDELETE;
	case GLFW_KEY_HOME:
		return Key::eHOME;
	case GLFW_KEY_END:
		return Key::eEND;
	case GLFW_KEY_LEFT:
		return Key::eLEFT;
	case GLFW_KEY_RIGHT:
		return Key::eRIGHT;
	case GLFW_KEY_UP:
		return Key::eUP;
	case GLFW_KEY_DOWN:
		return Key::eDOWN;
	case GLFW_KEY_LEFT_SHIFT:
		return Key::eLEFT_SHIFT;
	case GLFW_KEY_RIGHT_SHIFT:
		return Key::eRIGHT_SHIFT;
	case GLFW_KEY_LEFT_CONTROL:
		return Key::eLEFT_CTRL;
	case GLFW_KEY_RIGHT_CONTROL:
		return Key::eRIGHT_CTRL;
	case GLFW_KEY_LEFT_ALT:
		return Key::eLEFT_ALT;
	case GLFW_KEY_RIGHT_ALT:
		return Key::eRIGHT_ALT;
	default:
		return Key::eUNKNOWN;
	}
}

void AppendUtf8(cr::String& inoutText, unsigned int inCodepoint)
{
	if (inCodepoint < 0x80)
	{
		inoutText += char(inCodepoint);
		return;
	}
	const int tail = inCodepoint < 0x800 ? 1 : inCodepoint < 0x10000 ? 2 : 3;
	inoutText += char((0xff00 >> (tail + 1)) | (inCodepoint >> (6 * tail)));
	for (int i = tail - 1; i >= 0; --i)
	{
		inoutText += char(0x80 | ((inCodepoint >> (6 * i)) & 0x3f));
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
		if (Window && PresentGl.Texture)
		{
			glfwMakeContextCurrent(Window);
			PresentGl.DeleteFramebuffers(1, &PresentGl.Framebuffer);
			PresentGl.DeleteTextures(1, &PresentGl.Texture);
		}
		if (Window)
		{
			glfwDestroyWindow(Window);
		}
		if (Initialized)
		{
			glfwTerminate();
		}
	}

	bool Create(const cr::WindowDesc& inDesc) override
	{
		glfwSetErrorCallback([](int inCode, const char* inMessage) { cr::LogError("GLFW error {}: {}", inCode, inMessage); });
		if (!glfwInit())
		{
			return false;
		}
		Initialized = true;

		glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
		glfwWindowHint(GLFW_SCALE_FRAMEBUFFER, GLFW_TRUE); // HiDPI: framebuffer in pixels, like SDL
		if (inDesc.Api == cr::GraphicsApi::eVULKAN || inDesc.Api == cr::GraphicsApi::eDIRECT3_D)
		{
			glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
		}
		else
		{
			// Software kernels (GraphicsApi::None) also get a small GL context: PresentPixels blits with it.
			const bool gl = inDesc.Api == cr::GraphicsApi::eOPEN_GL;
			glfwWindowHint(GLFW_CLIENT_API, GLFW_OPENGL_API);
			glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, gl ? 4 : 3);
			glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, gl ? 5 : 3);
			glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
			glfwWindowHint(GLFW_DEPTH_BITS, gl ? 24 : 0);
			glfwWindowHint(GLFW_STENCIL_BITS, gl ? 8 : 0);
			glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, gl && inDesc.DebugContext ? GLFW_TRUE : GLFW_FALSE);
		}

		Window = glfwCreateWindow(inDesc.Width, inDesc.Height, inDesc.Title.c_str(), nullptr, nullptr);
		if (!Window)
		{
			return false; // the error callback logged why
		}
		glfwSetWindowUserPointer(Window, this);
		InstallCallbacks();

		if (inDesc.Api != cr::GraphicsApi::eVULKAN && inDesc.Api != cr::GraphicsApi::eDIRECT3_D)
		{
			glfwMakeContextCurrent(Window);
			// SDL's software surface is not synchronized to the display either.
			glfwSwapInterval(inDesc.Api == cr::GraphicsApi::eOPEN_GL && inDesc.Vsync ? 1 : 0);
		}
		if (inDesc.Api == cr::GraphicsApi::eNONE && !PresentGl.Load())
		{
			cr::LogError("GLFW: OpenGL functions for PresentPixels are missing");
			return false;
		}
		cr::LogInfo("GLFW window created (platform: {})", PlatformName());
		return true;
	}

	void PollEvents(cr::InputState& inoutInput) override
	{
		inoutInput.BeginFrame();
		Input = &inoutInput;
		glfwPollEvents();
		if (glfwWindowShouldClose(Window))
		{
			inoutInput.QuitRequested = true;
		}
		Input = nullptr;
	}

	cr::Int2 GetFramebufferSize() const override
	{
		int w = 0, h = 0;
		glfwGetFramebufferSize(Window, &w, &h);
		return {w, h};
	}

	cr::Int2 GetWindowSize() const override
	{
		int w = 0, h = 0;
		glfwGetWindowSize(Window, &w, &h);
		return {w, h};
	}

	void SetTitle(const cr::String& inTitle) override { glfwSetWindowTitle(Window, inTitle.c_str()); }

	void SetRelativeMouse(bool inEnabled) override
	{
		glfwSetInputMode(Window, GLFW_CURSOR, inEnabled ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
		if (glfwRawMouseMotionSupported())
		{
			glfwSetInputMode(Window, GLFW_RAW_MOUSE_MOTION, inEnabled ? GLFW_TRUE : GLFW_FALSE);
		}
	}

	void* GetGLProcAddress(const char* inName) override { return reinterpret_cast<void*>(glfwGetProcAddress(inName)); }

	void SwapBuffers() override { glfwSwapBuffers(Window); }

	// Software kernels: copy an RGBA8 image (top row first) to the window, scaled to fit
	// (nearest filtering, as the SDL plugin's SDL_BlitSurfaceScaled).
	void PresentPixels(const u32* inRgba, int inWidth, int inHeight) override
	{
		if (!PresentGl.Texture)
		{
			return;
		}
		Present& p = PresentGl;
		p.BindTexture(GL_TEXTURE_2D, p.Texture);
		if (inWidth != p.Width || inHeight != p.Height)
		{
			p.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, inWidth, inHeight, 0, GL_RGBA, GL_UNSIGNED_BYTE, inRgba);
			p.Width = inWidth;
			p.Height = inHeight;
		}
		else
		{
			p.TexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, inWidth, inHeight, GL_RGBA, GL_UNSIGNED_BYTE, inRgba);
		}
		const cr::Int2 size = GetFramebufferSize();
		p.BindFramebuffer(GL_READ_FRAMEBUFFER, p.Framebuffer);
		p.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
		// Source rows go bottom-up in GL, so swapping the source y range flips the image upright.
		p.BlitFramebuffer(0, inHeight, inWidth, 0, 0, 0, size.x, size.y, GL_COLOR_BUFFER_BIT, GL_NEAREST);
		glfwSwapBuffers(Window);
	}

	void* GetNativeWindowHandle() const override
	{
#ifdef _WIN32
		return glfwGetWin32Window(Window);
#else
		return nullptr;
#endif
	}

#ifdef CR_GLFW_VULKAN
	cr::Array<const char*> GetVulkanInstanceExtensions() const override
	{
		u32 count = 0;
		const char** names = glfwGetRequiredInstanceExtensions(&count);
		return names ? cr::Array<const char*>(names, names + count) : cr::Array<const char*>{};
	}

	bool CreateVulkanSurface(void* inInstance, void* inSurface) override
	{
		return glfwCreateWindowSurface(static_cast<VkInstance>(inInstance), Window, nullptr, static_cast<VkSurfaceKHR*>(inSurface)) == VK_SUCCESS;
	}
#endif

private:
	static GlfwWindow& Self(GLFWwindow* inWindow) { return *static_cast<GlfwWindow*>(glfwGetWindowUserPointer(inWindow)); }

	void InstallCallbacks()
	{
		glfwSetKeyCallback(Window,
		                   [](GLFWwindow* inW, int inKey, int, int inAction, int)
		                   {
							   if (cr::InputState* in = Self(inW).Input; in && inAction != GLFW_REPEAT)
							   {
								   in->SetKey(TranslateKey(inKey), inAction == GLFW_PRESS);
							   }
						   });
		glfwSetMouseButtonCallback(Window,
		                           [](GLFWwindow* inW, int inButton, int inAction, int)
		                           {
									   const int index = inButton == GLFW_MOUSE_BUTTON_LEFT     ? 0
									                     : inButton == GLFW_MOUSE_BUTTON_RIGHT  ? 1
									                     : inButton == GLFW_MOUSE_BUTTON_MIDDLE ? 2
									                                                            : -1;
									   if (cr::InputState* in = Self(inW).Input; in && index >= 0)
									   {
										   in->SetMouseButton(cr::MouseButton(index), inAction == GLFW_PRESS);
									   }
								   });
		glfwSetCursorPosCallback(Window,
		                         [](GLFWwindow* inW, double inX, double inY)
		                         {
									 GlfwWindow& self = Self(inW);
									 const cr::Float2 position{float(inX), float(inY)};
									 if (cr::InputState* in = self.Input)
									 {
										 in->MousePosition = position;
										 if (self.HasCursor)
										 {
											 in->MouseDelta += position - self.Cursor;
										 }
									 }
									 self.Cursor = position;
									 self.HasCursor = true;
								 });
		glfwSetCharCallback(Window,
		                    [](GLFWwindow* inW, unsigned int inCodepoint)
		                    {
								if (cr::InputState* in = Self(inW).Input)
								{
									AppendUtf8(in->TextInput, inCodepoint);
								}
							});
		glfwSetScrollCallback(Window,
		                      [](GLFWwindow* inW, double, double inY)
		                      {
								  if (cr::InputState* in = Self(inW).Input)
								  {
									  in->WheelDelta += float(inY);
								  }
							  });
		glfwSetFramebufferSizeCallback(Window,
		                               [](GLFWwindow* inW, int, int)
		                               {
										   if (cr::InputState* in = Self(inW).Input)
										   {
											   in->Resized = true;
										   }
									   });
		glfwSetWindowCloseCallback(Window,
		                           [](GLFWwindow* inW)
		                           {
									   if (cr::InputState* in = Self(inW).Input)
									   {
										   in->QuitRequested = true;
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
		GLuint Texture = 0, Framebuffer = 0;
		int Width = 0, Height = 0;

		template<typename F>
		static bool Get(F& inF, const char* inName)
		{
			inF = reinterpret_cast<F>(glfwGetProcAddress(inName));
			return inF != nullptr;
		}

		bool Load()
		{
			if (!(Get(GenTextures, "glGenTextures") && Get(DeleteTextures, "glDeleteTextures") && Get(BindTexture, "glBindTexture")
			      && Get(TexImage2D, "glTexImage2D") && Get(TexSubImage2D, "glTexSubImage2D") && Get(TexParameteri, "glTexParameteri")
			      && Get(GenFramebuffers, "glGenFramebuffers") && Get(DeleteFramebuffers, "glDeleteFramebuffers")
			      && Get(BindFramebuffer, "glBindFramebuffer") && Get(FramebufferTexture2D, "glFramebufferTexture2D")
			      && Get(BlitFramebuffer, "glBlitFramebuffer")))
			{
				return false;
			}
			GenTextures(1, &Texture);
			BindTexture(GL_TEXTURE_2D, Texture);
			TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
			Width = Height = 1;
			GenFramebuffers(1, &Framebuffer);
			BindFramebuffer(GL_READ_FRAMEBUFFER, Framebuffer);
			FramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, Texture, 0);
			return true;
		}
	};

	GLFWwindow* Window = nullptr;
	bool Initialized = false;
	cr::InputState* Input = nullptr; // valid during PollEvents()
	cr::Float2 Cursor{0.0f};
	bool HasCursor = false;
	Present PresentGl;
};

} // namespace

CR_DECLARE_PLUGIN(eWINDOW, "glfw", "GLFW", GlfwWindow)
