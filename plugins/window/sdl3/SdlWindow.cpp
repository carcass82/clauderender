// SDL3 window plugin: window, OpenGL context / Vulkan surface, input events.

#include <cr/Log.h>
#include <cr/Plugin.h>
#include <cr/Types.h>
#include <cr/Window.h>
#include <cr/base/Containers.h>
#include <cr/base/MathTypes.h>
#include <cr/base/String.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

namespace
{

using cr::Key;

Key TranslateScancode(SDL_Scancode inSc)
{
	if (inSc >= SDL_SCANCODE_A && inSc <= SDL_SCANCODE_Z)
	{
		return Key(i32(Key::eA) + (inSc - SDL_SCANCODE_A));
	}
	if (inSc >= SDL_SCANCODE_1 && inSc <= SDL_SCANCODE_9)
	{
		return Key(i32(Key::eNUM1) + (inSc - SDL_SCANCODE_1));
	}
	if (inSc >= SDL_SCANCODE_F1 && inSc <= SDL_SCANCODE_F12)
	{
		return Key(i32(Key::eF1) + (inSc - SDL_SCANCODE_F1));
	}
	switch (inSc)
	{
	case SDL_SCANCODE_0:
		return Key::eNUM0;
	case SDL_SCANCODE_ESCAPE:
		return Key::eESCAPE;
	case SDL_SCANCODE_RETURN:
		return Key::eENTER;
	case SDL_SCANCODE_SPACE:
		return Key::eSPACE;
	case SDL_SCANCODE_TAB:
		return Key::eTAB;
	case SDL_SCANCODE_BACKSPACE:
		return Key::eBACKSPACE;
	case SDL_SCANCODE_DELETE:
		return Key::eDELETE;
	case SDL_SCANCODE_HOME:
		return Key::eHOME;
	case SDL_SCANCODE_END:
		return Key::eEND;
	case SDL_SCANCODE_LEFT:
		return Key::eLEFT;
	case SDL_SCANCODE_RIGHT:
		return Key::eRIGHT;
	case SDL_SCANCODE_UP:
		return Key::eUP;
	case SDL_SCANCODE_DOWN:
		return Key::eDOWN;
	case SDL_SCANCODE_LSHIFT:
		return Key::eLEFT_SHIFT;
	case SDL_SCANCODE_RSHIFT:
		return Key::eRIGHT_SHIFT;
	case SDL_SCANCODE_LCTRL:
		return Key::eLEFT_CTRL;
	case SDL_SCANCODE_RCTRL:
		return Key::eRIGHT_CTRL;
	case SDL_SCANCODE_LALT:
		return Key::eLEFT_ALT;
	case SDL_SCANCODE_RALT:
		return Key::eRIGHT_ALT;
	default:
		return Key::eUNKNOWN;
	}
}

class SdlWindow final : public cr::IWindow
{
public:
	~SdlWindow() override
	{
		if (GlContext)
		{
			SDL_GL_DestroyContext(GlContext);
		}
		if (Window)
		{
			SDL_DestroyWindow(Window);
		}
		if (Initialized)
		{
			SDL_QuitSubSystem(SDL_INIT_VIDEO);
		}
	}

	bool Create(const cr::WindowDesc& inDesc) override
	{
		if (!SDL_InitSubSystem(SDL_INIT_VIDEO))
		{
			cr::LogError("SDL_Init failed: {}", SDL_GetError());
			return false;
		}
		Initialized = true;

		SDL_WindowFlags flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
		if (inDesc.Api == cr::GraphicsApi::eOPEN_GL)
		{
			flags |= SDL_WINDOW_OPENGL;
			SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
			SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 5);
			SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
			SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
			SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
			SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 8);
			if (inDesc.DebugContext)
			{
				SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_DEBUG_FLAG);
			}
		}
		else if (inDesc.Api == cr::GraphicsApi::eVULKAN)
		{
			flags |= SDL_WINDOW_VULKAN;
		}

		Window = SDL_CreateWindow(inDesc.Title.c_str(), inDesc.Width, inDesc.Height, flags);
		if (!Window)
		{
			cr::LogError("SDL_CreateWindow failed: {}", SDL_GetError());
			return false;
		}

		if (inDesc.Api == cr::GraphicsApi::eOPEN_GL)
		{
			GlContext = SDL_GL_CreateContext(Window);
			if (!GlContext)
			{
				cr::LogError("SDL_GL_CreateContext failed: {}", SDL_GetError());
				return false;
			}
			SDL_GL_MakeCurrent(Window, GlContext);
			SDL_GL_SetSwapInterval(inDesc.Vsync ? 1 : 0);
		}
		SDL_StartTextInput(Window); // SDL_EVENT_TEXT_INPUT for the UI's text fields
		cr::LogInfo("SDL3 window created (video driver: {})", SDL_GetCurrentVideoDriver());
		return true;
	}

	void PollEvents(cr::InputState& inoutInput) override
	{
		inoutInput.BeginFrame();
		SDL_Event e;
		while (SDL_PollEvent(&e))
		{
			switch (e.type)
			{
			case SDL_EVENT_QUIT:
			case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
				inoutInput.QuitRequested = true;
				break;
			case SDL_EVENT_KEY_DOWN:
			case SDL_EVENT_KEY_UP:
				inoutInput.SetKey(TranslateScancode(e.key.scancode), e.type == SDL_EVENT_KEY_DOWN);
				break;
			case SDL_EVENT_MOUSE_MOTION:
				inoutInput.MousePosition = {e.motion.x, e.motion.y};
				inoutInput.MouseDelta += cr::Float2(e.motion.xrel, e.motion.yrel);
				break;
			case SDL_EVENT_MOUSE_BUTTON_DOWN:
			case SDL_EVENT_MOUSE_BUTTON_UP:
			{
				i32 button = e.button.button == SDL_BUTTON_LEFT     ? 0
				             : e.button.button == SDL_BUTTON_RIGHT  ? 1
				             : e.button.button == SDL_BUTTON_MIDDLE ? 2
				                                                    : -1;
				if (button >= 0)
				{
					inoutInput.SetMouseButton(cr::MouseButton(button), e.type == SDL_EVENT_MOUSE_BUTTON_DOWN);
				}
				break;
			}
			case SDL_EVENT_TEXT_INPUT:
				inoutInput.TextInput += e.text.text;
				break;
			case SDL_EVENT_MOUSE_WHEEL:
				inoutInput.WheelDelta += e.wheel.y;
				break;
			case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
				inoutInput.Resized = true;
				break;
			default:
				break;
			}
		}
	}

	cr::Int2 GetFramebufferSize() const override
	{
		i32 w = 0, h = 0;
		SDL_GetWindowSizeInPixels(Window, &w, &h);
		return {w, h};
	}

	cr::Int2 GetWindowSize() const override
	{
		i32 w = 0, h = 0;
		SDL_GetWindowSize(Window, &w, &h);
		return {w, h};
	}

	void SetTitle(const cr::String& inTitle) override { SDL_SetWindowTitle(Window, inTitle.c_str()); }

	void SetRelativeMouse(bool inEnabled) override { SDL_SetWindowRelativeMouseMode(Window, inEnabled); }

	void* GetGLProcAddress(const char* inName) override { return reinterpret_cast<void*>(SDL_GL_GetProcAddress(inName)); }

	void SwapBuffers() override { SDL_GL_SwapWindow(Window); }

	// Software kernels: copy an RGBA8 image (top row first) to the window, scaled to fit.
	void PresentPixels(const u32* inRgba, i32 inWidth, i32 inHeight) override
	{
		SDL_Surface* target = SDL_GetWindowSurface(Window);
		SDL_Surface* source = SDL_CreateSurfaceFrom(inWidth, inHeight, SDL_PIXELFORMAT_RGBA32, const_cast<u32*>(inRgba), inWidth * 4);
		if (!target || !source)
		{
			cr::LogError("PresentPixels failed: {}", SDL_GetError());
		}
		else
		{
			SDL_BlitSurfaceScaled(source, nullptr, target, nullptr, SDL_SCALEMODE_NEAREST);
			SDL_UpdateWindowSurface(Window);
		}
		SDL_DestroySurface(source);
	}

	void* GetNativeWindowHandle() const override
	{
#ifdef _WIN32
		return SDL_GetPointerProperty(SDL_GetWindowProperties(Window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
#else
		return nullptr;
#endif
	}

	cr::Array<const char*> GetVulkanInstanceExtensions() const override
	{
		Uint32 count = 0;
		const char* const* names = SDL_Vulkan_GetInstanceExtensions(&count);
		return names ? cr::Array<const char*>(names, names + count) : cr::Array<const char*>{};
	}

	bool CreateVulkanSurface(void* inInstance, void* inSurface) override
	{
		return SDL_Vulkan_CreateSurface(Window, static_cast<VkInstance>(inInstance), nullptr, static_cast<VkSurfaceKHR*>(inSurface));
	}

private:
	SDL_Window* Window = nullptr;
	SDL_GLContext GlContext = nullptr;
	bool Initialized = false;
};

} // namespace

CR_DECLARE_PLUGIN(eWINDOW, "sdl3", "SDL3", SdlWindow)
