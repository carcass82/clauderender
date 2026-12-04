#include "cr/Application.h"
#include "cr/Image.h"
#include "cr/Log.h"
#include "cr/Primitives.h"

#include <chrono>
#include <filesystem>
#include <format>
#include <cstdio>

namespace cr {

Application::Application(std::string title) : m_title(std::move(title)) {}

Application::~Application() = default;

bool Application::Startup()
{
    const std::string renderName = m_args.Get("render", "gl");
    const std::string windowName = m_args.Get("window", "sdl3");
    const bool debug = m_args.Has("debug");

    // Load the scene first: a bad --scene fails fast, before any window opens.
    if (m_args.Has("scene")) {
        const std::string path = m_args.Get("scene");
        std::error_code ec;   // absolute("") throws without it
        const std::filesystem::path full = std::filesystem::absolute(path, ec);
        LogInfo("Loading scene '{}'", ec ? path : full.lexically_normal().string());
        if (!LoadScene(path, m_scene)) return false;
    } else {
        LogInfo("Loading scene: built-in demo scene");
        m_scene = MakeDemoScene();
    }

    // The render kernel decides what the window has to create (GL context, Vulkan surface, ...).
    m_device = PluginLoader::LoadRenderDevice(renderName);
    if (!m_device) return false;

    m_window = PluginLoader::LoadWindow(windowName);
    if (!m_window) return false;

    WindowDesc desc;
    m_title += " [" + windowName + " / " + renderName + "] (" CR_BUILD_CONFIG ")";
    desc.title = m_title;
    desc.width = m_args.GetInt("width", desc.width);
    desc.height = m_args.GetInt("height", desc.height);
    desc.api = m_device->RequiredApi();
    desc.vsync = !m_args.Has("novsync");
    desc.debugContext = debug;
    if (!m_window->Create(desc)) {
        LogError("Window creation failed");
        return false;
    }
    DeviceOptions options{.debug = debug, .vsync = desc.vsync, .gpuIndex = m_args.GetInt("gpu", -1)};
    if (!m_device->Init(*m_window, options)) {
        LogError("Render kernel '{}' initialization failed", renderName);
        return false;
    }
    LogInfo("Render kernel: {} ({})", m_device->Caps().apiName, m_device->Caps().deviceName);
    return true;
}

void Application::Shutdown()
{
    // Destroy in reverse order: device resources need the window (GL context) alive.
    if (m_device) m_device->Shutdown();
    m_device.Reset();
    m_window.Reset();
}

void Application::SaveScreenshot(const std::string& path)
{
    Image image;
    if (m_device->ReadBackbuffer(image.pixels, image.width, image.height) && image.SavePng(path))
        LogInfo("Screenshot saved to '{}'", path);
}

int Application::Run(int argc, char** argv)
{
    m_args = CommandLine(argc, argv);

    if (m_args.Has("help")) {
        std::printf("Usage: %s [options]\n"
                    "  --window <name>      window plugin (default: sdl3)\n"
                    "  --render <name>      render kernel plugin (default: gl)\n"
                    "  --scene <file>       .json scene, .obj or .gltf/.glb (default: built-in demo scene)\n"
                    "  --width <n>          window width (default: %d)\n"
                    "  --height <n>         window height (default: %d)\n"
                    "  --novsync            disable vsync\n"
                    "  --gpu <n>            GPU index (vk, vkpt, cuda)\n"
                    "  --debug              debug graphics context / Vulkan validation\n"
                    "  --frames <n>         quit after n frames\n"
                    "  --screenshot <file>  with --frames: save the last frame as PNG\n"
                    "  --list-plugins       list available window and render plugins, then exit\n"
                    "  --help               show this help, then exit\n",
                    argc > 0 ? argv[0] : "cr_viewer", WindowDesc{}.width, WindowDesc{}.height);
        return 0;
    }

    if (m_args.Has("list-plugins")) {
        std::printf("Plugin directory: %s\n", PluginLoader::PluginDirectory().c_str());
        for (const auto& name : PluginLoader::List(PluginKind::Window)) std::printf("  window: %s\n", name.c_str());
        for (const auto& name : PluginLoader::List(PluginKind::Render)) std::printf("  render: %s\n", name.c_str());
        return 0;
    }

    if (!Startup()) {
        Shutdown();
        return 1;
    }
    if (!OnInit()) {
        OnShutdown();   // let the app release what it created before failing
        Shutdown();
        return 1;
    }

    const int maxFrames = m_args.GetInt("frames", 0);
    const std::string screenshot = m_args.Get("screenshot");
    glm::ivec2 size = m_window->GetFramebufferSize();
    OnResize(size.x, size.y);

    using Clock = std::chrono::steady_clock;
    auto last = Clock::now();
    auto fpsStart = last;
    int fpsFrames = 0;
    while (!m_quit) {
        m_window->PollEvents(m_input);
        if (m_input.quitRequested || m_input.WasPressed(Key::Escape))
            break;

        if (m_input.resized) {
            size = m_window->GetFramebufferSize();
            OnResize(size.x, size.y);
        }

        auto now = Clock::now();
        float dt = std::chrono::duration<float>(now - last).count();
        last = now;

        OnUpdate(dt);
        m_device->BeginFrame();
        OnRender();
        ++m_frameIndex;
        bool lastFrame = maxFrames > 0 && m_frameIndex >= uint64_t(maxFrames);
        // Read back before presenting: the back buffer content is undefined after a swap.
        if (lastFrame && !screenshot.empty())
            SaveScreenshot(screenshot);
        m_device->EndFrame();
        if (lastFrame)
            break;

        ++fpsFrames;
        const auto presented = Clock::now();
        const double elapsed = std::chrono::duration<double>(presented - fpsStart).count();
        if (elapsed >= 0.5) {
            std::string title = std::format("{} - {:.0f} fps", m_title, fpsFrames / elapsed);
            if (const std::string status = OnStatus(); !status.empty())
                title += " - " + status;
            m_window->SetTitle(title);
            fpsStart = presented;
            fpsFrames = 0;
        }
    }

    OnShutdown();
    Shutdown();
    return 0;
}

} // namespace cr
