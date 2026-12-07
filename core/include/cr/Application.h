#pragma once

#include "cr/CommandLine.h"
#include "cr/Input.h"
#include "cr/Plugin.h"
#include "cr/RenderDevice.h"
#include "cr/Scene.h"
#include "cr/Types.h"
#include "cr/Window.h"
#include "cr/base/String.h"

namespace cr
{

// Base class for every app / technique. Subclass it, override the On*() hooks, call Run().
//
// Command line handled here:
//   --window <name>       window plugin (default: sdl3)
//   --render <name>       render kernel plugin (default: gl)
//   --scene <file>        scene to load (.json scene file, .obj, .gltf); default: built-in demo scene
//   --width/--height <n>  window size
//   --exposure <f>        radiance multiplier before tone mapping (default: scene file, else 1)
//   --novsync             disable vsync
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
	virtual void OnResize(int /*width*/, int /*height*/) {}
	virtual void OnShutdown() {}
	// Appended to the window title after the fps counter.
	virtual cr::String OnStatus() { return {}; }

	IWindow& Window() { return *WindowPlugin; }
	IRenderDevice& Device() { return *DevicePlugin; }
	const InputState& Input() const { return InputData; }
	const CommandLine& Args() const { return ParsedArgs; }
	// The scene from --scene (or the demo scene). Loaded before OnInit(), shared by every render kernel.
	Scene& GetScene() { return SceneData; }
	u64 FrameIndex() const { return CurrentFrame; }
	void RequestQuit() { Quit = true; }

private:
	bool Startup();
	void Shutdown();
	void SaveScreenshot(const cr::String& inPath);

	cr::String Title;
	CommandLine ParsedArgs;
	InputState InputData;
	Scene SceneData;
	PluginObject<IWindow> WindowPlugin; // declared first: must outlive the device
	PluginObject<IRenderDevice> DevicePlugin;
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
