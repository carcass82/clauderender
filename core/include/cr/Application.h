#pragma once

#include "cr/CommandLine.h"
#include "cr/Input.h"
#include "cr/Plugin.h"
#include "cr/RenderDevice.h"
#include "cr/Scene.h"
#include "cr/Window.h"

#include <string>

namespace cr {

// Base class for every app / technique. Subclass it, override the On*() hooks, call Run().
//
// Command line handled here:
//   --window <name>       window plugin (default: sdl3)
//   --render <name>       render kernel plugin (default: gl)
//   --scene <file>        scene to load (.json scene file, .obj, .gltf); default: built-in demo scene
//   --width/--height <n>  window size
//   --novsync             disable vsync
//   --gpu <n>             GPU index for kernels that can choose (vk, vkpt, cuda); default: chosen by the kernel
//   --debug               debug graphics context + validation
//   --frames <n>          quit after n frames (automation)
//   --screenshot <file>   save the last frame as PNG before quitting
//   --list-plugins        print available plugins and exit
//   --help                print the options and exit
class CR_API Application {
public:
    explicit Application(std::string title = "clauderender");
    virtual ~Application();

    int Run(int argc, char** argv);

protected:
    virtual bool OnInit() { return true; }
    virtual void OnUpdate(float /*dt*/) {}
    virtual void OnRender() {}
    virtual void OnResize(int /*width*/, int /*height*/) {}
    virtual void OnShutdown() {}
    // Appended to the window title after the fps counter.
    virtual std::string OnStatus() { return {}; }

    IWindow& Window() { return *m_window; }
    IRenderDevice& Device() { return *m_device; }
    const InputState& Input() const { return m_input; }
    const CommandLine& Args() const { return m_args; }
    // The scene from --scene (or the demo scene). Loaded before OnInit(), shared by every render kernel.
    Scene& GetScene() { return m_scene; }
    uint64_t FrameIndex() const { return m_frameIndex; }
    void RequestQuit() { m_quit = true; }

private:
    bool Startup();
    void Shutdown();
    void SaveScreenshot(const std::string& path);

    std::string m_title;
    CommandLine m_args;
    InputState m_input;
    Scene m_scene;
    PluginObject<IWindow> m_window;         // declared first: must outlive the device
    PluginObject<IRenderDevice> m_device;
    uint64_t m_frameIndex = 0;
    bool m_quit = false;
};

} // namespace cr

// Defines main() for an application class.
#define CR_APP_MAIN(AppClass)            \
    int main(int argc, char** argv)      \
    {                                    \
        AppClass app;                    \
        return app.Run(argc, argv);      \
    }
