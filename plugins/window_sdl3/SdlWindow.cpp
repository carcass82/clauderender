// SDL3 window plugin: window, OpenGL context / Vulkan surface, input events.

#include <cr/Log.h>
#include <cr/Plugin.h>
#include <cr/Window.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

namespace {

using cr::Key;

Key TranslateScancode(SDL_Scancode sc)
{
    if (sc >= SDL_SCANCODE_A && sc <= SDL_SCANCODE_Z) return Key(int(Key::A) + (sc - SDL_SCANCODE_A));
    if (sc >= SDL_SCANCODE_1 && sc <= SDL_SCANCODE_9) return Key(int(Key::Num1) + (sc - SDL_SCANCODE_1));
    if (sc >= SDL_SCANCODE_F1 && sc <= SDL_SCANCODE_F12) return Key(int(Key::F1) + (sc - SDL_SCANCODE_F1));
    switch (sc) {
    case SDL_SCANCODE_0: return Key::Num0;
    case SDL_SCANCODE_ESCAPE: return Key::Escape;
    case SDL_SCANCODE_RETURN: return Key::Enter;
    case SDL_SCANCODE_SPACE: return Key::Space;
    case SDL_SCANCODE_TAB: return Key::Tab;
    case SDL_SCANCODE_BACKSPACE: return Key::Backspace;
    case SDL_SCANCODE_LEFT: return Key::Left;
    case SDL_SCANCODE_RIGHT: return Key::Right;
    case SDL_SCANCODE_UP: return Key::Up;
    case SDL_SCANCODE_DOWN: return Key::Down;
    case SDL_SCANCODE_LSHIFT: return Key::LeftShift;
    case SDL_SCANCODE_RSHIFT: return Key::RightShift;
    case SDL_SCANCODE_LCTRL: return Key::LeftCtrl;
    case SDL_SCANCODE_RCTRL: return Key::RightCtrl;
    case SDL_SCANCODE_LALT: return Key::LeftAlt;
    case SDL_SCANCODE_RALT: return Key::RightAlt;
    default: return Key::Unknown;
    }
}

class SdlWindow final : public cr::IWindow {
public:
    ~SdlWindow() override
    {
        if (m_glContext) SDL_GL_DestroyContext(m_glContext);
        if (m_window) SDL_DestroyWindow(m_window);
        if (m_initialized) SDL_QuitSubSystem(SDL_INIT_VIDEO);
    }

    bool Create(const cr::WindowDesc& desc) override
    {
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
            cr::LogError("SDL_Init failed: {}", SDL_GetError());
            return false;
        }
        m_initialized = true;

        SDL_WindowFlags flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
        if (desc.api == cr::GraphicsApi::OpenGL) {
            flags |= SDL_WINDOW_OPENGL;
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 5);
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
            SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
            SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
            SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 8);
            if (desc.debugContext) SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_DEBUG_FLAG);
        } else if (desc.api == cr::GraphicsApi::Vulkan) {
            flags |= SDL_WINDOW_VULKAN;
        }

        m_window = SDL_CreateWindow(desc.title.c_str(), desc.width, desc.height, flags);
        if (!m_window) {
            cr::LogError("SDL_CreateWindow failed: {}", SDL_GetError());
            return false;
        }

        if (desc.api == cr::GraphicsApi::OpenGL) {
            m_glContext = SDL_GL_CreateContext(m_window);
            if (!m_glContext) {
                cr::LogError("SDL_GL_CreateContext failed: {}", SDL_GetError());
                return false;
            }
            SDL_GL_MakeCurrent(m_window, m_glContext);
            SDL_GL_SetSwapInterval(desc.vsync ? 1 : 0);
        }
        cr::LogInfo("SDL3 window created (video driver: {})", SDL_GetCurrentVideoDriver());
        return true;
    }

    void PollEvents(cr::InputState& input) override
    {
        input.BeginFrame();
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            switch (e.type) {
            case SDL_EVENT_QUIT:
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED: input.quitRequested = true; break;
            case SDL_EVENT_KEY_DOWN:
            case SDL_EVENT_KEY_UP:
                input.SetKey(TranslateScancode(e.key.scancode), e.type == SDL_EVENT_KEY_DOWN);
                break;
            case SDL_EVENT_MOUSE_MOTION:
                input.mousePosition = {e.motion.x, e.motion.y};
                input.mouseDelta += glm::vec2(e.motion.xrel, e.motion.yrel);
                break;
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
            case SDL_EVENT_MOUSE_BUTTON_UP: {
                int button = e.button.button == SDL_BUTTON_LEFT    ? 0
                             : e.button.button == SDL_BUTTON_RIGHT ? 1
                             : e.button.button == SDL_BUTTON_MIDDLE ? 2
                                                                    : -1;
                if (button >= 0) input.mouseDown[button] = e.type == SDL_EVENT_MOUSE_BUTTON_DOWN;
                break;
            }
            case SDL_EVENT_MOUSE_WHEEL: input.wheelDelta += e.wheel.y; break;
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: input.resized = true; break;
            default: break;
            }
        }
    }

    glm::ivec2 GetFramebufferSize() const override
    {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(m_window, &w, &h);
        return {w, h};
    }

    void SetTitle(const std::string& title) override { SDL_SetWindowTitle(m_window, title.c_str()); }

    void SetRelativeMouse(bool enabled) override { SDL_SetWindowRelativeMouseMode(m_window, enabled); }

    void* GetGLProcAddress(const char* name) override
    {
        return reinterpret_cast<void*>(SDL_GL_GetProcAddress(name));
    }

    void SwapBuffers() override { SDL_GL_SwapWindow(m_window); }

    // Software kernels: copy an RGBA8 image (top row first) to the window, scaled to fit.
    void PresentPixels(const uint32_t* rgba, int width, int height) override
    {
        SDL_Surface* target = SDL_GetWindowSurface(m_window);
        SDL_Surface* source = SDL_CreateSurfaceFrom(width, height, SDL_PIXELFORMAT_RGBA32,
                                                    const_cast<uint32_t*>(rgba), width * 4);
        if (!target || !source) {
            cr::LogError("PresentPixels failed: {}", SDL_GetError());
        } else {
            SDL_BlitSurfaceScaled(source, nullptr, target, nullptr, SDL_SCALEMODE_NEAREST);
            SDL_UpdateWindowSurface(m_window);
        }
        SDL_DestroySurface(source);
    }

    std::vector<const char*> GetVulkanInstanceExtensions() const override
    {
        Uint32 count = 0;
        const char* const* names = SDL_Vulkan_GetInstanceExtensions(&count);
        return names ? std::vector<const char*>(names, names + count) : std::vector<const char*>{};
    }

    bool CreateVulkanSurface(void* instance, void* surface) override
    {
        return SDL_Vulkan_CreateSurface(m_window, static_cast<VkInstance>(instance), nullptr,
                                        static_cast<VkSurfaceKHR*>(surface));
    }

private:
    SDL_Window* m_window = nullptr;
    SDL_GLContext m_glContext = nullptr;
    bool m_initialized = false;
};

} // namespace

CR_DECLARE_PLUGIN(Window, "sdl3", SdlWindow)
