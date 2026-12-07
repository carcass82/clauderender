#pragma once

#include "cr/CommandLine.h"
#include "cr/Input.h"
#include "cr/Plugin.h"
#include "cr/RenderDevice.h"
#include "cr/Scene.h"
#include "cr/Types.h"
#include "cr/Window.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

namespace cr
{

class UiLayer;

// Performance of the main loop, averaged over about half a second (zero until the first one).
struct FrameStats
{
	float Fps = 0.0f;
	float FrameMs = 0.0f;      // the whole loop, including the wait for vsync
	float UpdateMs = 0.0f;     // OnUpdate()
	float RenderMs = 0.0f;     // CPU time of OnRender()
	float GpuRenderMs = -1.0f; // GPU time of the work OnRender() submitted; negative: not measured
};

// Base class for every app / technique. Subclass it, override the On*() hooks, call Run().
//
// Command line handled here:
//   --window <name>       window plugin (default: sdl3)
//   --render <name>       render kernel plugin (default: gl)
//   --scene <file>        scene to load (.json scene file, .obj, .gltf); default: built-in demo scene
//   --width/--height <n>  window size
//   --exposure <f>        radiance multiplier before tone mapping (default: scene file, else 1)
//   --gamma <g>           display gamma (default: scene file, else 2.2)
//   --novsync             disable vsync
//   --noui                no on-screen UI (clean screenshots)
//   --gpu <n>             GPU index for kernels that can choose (vk, vkpt, cuda); default: chosen by the kernel
//   --debug               debug graphics context + validation
//   --frames <n>          quit after n frames (automation)
//   --screenshot <file>   save the last frame as PNG before quitting
//   --list-plugins        print available plugins and exit
//   --help                print the options and exit
class CR_API Application
{
public:
	explicit Application(cr::String inTitle = "clauderender");
	virtual ~Application();

	int Run(int inArgc, char** inArgv);

protected:
	virtual bool OnInit() { return true; }
	virtual void OnUpdate(float /*dt*/) {}
	virtual void OnRender() {}
	// Widgets (cr/Ui.h) of the app, once per frame. Not called with --noui.
	virtual void OnUi() {}
	virtual void OnResize(int /*width*/, int /*height*/) {}
	virtual void OnShutdown() {}
	// Appended to the window title after the fps counter.
	virtual cr::String OnStatus() { return {}; }

	IWindow& Window() { return *WindowPlugin; }
	IRenderDevice& Device() { return *DevicePlugin; }
	// The input meant for the app: without the mouse over the UI or the keys typed into it.
	const InputState& Input() const { return AppInput; }
	const CommandLine& Args() const { return ParsedArgs; }
	// The scene from --scene (or the demo scene). Loaded before OnInit(), shared by every render kernel.
	Scene& GetScene() { return SceneData; }
	u64 FrameIndex() const { return CurrentFrame; }
	const FrameStats& Stats() const { return CurrentStats; }
	const PluginDescription& WindowDescription() const { return WindowPlugin.Description(); }
	const PluginDescription& DeviceDescription() const { return DevicePlugin.Description(); }
	void RequestQuit() { Quit = true; }

private:
	bool Startup();
	void Shutdown();
	void SaveScreenshot(const cr::String& inPath);

	cr::String Title;
	CommandLine ParsedArgs;
	InputState InputData; // as the window reports it
	InputState AppInput;
	Scene SceneData;
	PluginObject<IWindow> WindowPlugin; // declared first: must outlive the device
	PluginObject<IRenderDevice> DevicePlugin;
	cr::UniquePtr<UiLayer> Ui; // null with --noui
	FrameStats CurrentStats;
	u64 CurrentFrame = 0;
	bool Quit = false;
};

} // namespace cr

// Defines main() for an application class.
#define CR_APP_MAIN(AppClass) \
	int main(int argc, char** argv) \
	{ \
		AppClass app; \
		return app.Run(argc, argv); \
	}
