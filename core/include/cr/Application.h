#pragma once

#include "cr/CommandLine.h"
#include "cr/Input.h"
#include "cr/Plugin.h"
#include "cr/RenderDevice.h"
#include "cr/Scene.h"
#include "cr/Types.h"
#include "cr/Window.h"
#include "cr/base/Containers.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

namespace cr
{

class UiLayer;

// Performance of the main loop, averaged over about half a second (zero until the first one).
struct FrameStats
{
	f32 Fps = 0.0f;
	f32 FrameMs = 0.0f;      // the whole loop, including the wait for vsync
	f32 UpdateMs = 0.0f;     // OnUpdate()
	f32 RenderMs = 0.0f;     // CPU time of OnRender()
	f32 GpuRenderMs = -1.0f; // GPU time of the work OnRender() submitted; negative: not measured
};

// Base class for every app / technique. Subclass it, override the On*() hooks, call Run().
//
// Command line handled here:
//   --window <name>       window plugin (default: sdl3)
//   --render <name>       render kernel plugin (default: gl)
//   --scene <file>        scene to load (.json scene file, .obj, .gltf); default: built-in demo scene;
//                         wins over the scene selector of the UI, which lists assets/scenes/*.json)
//   --width/--height <n>  window size
//   --exposure <f>        radiance multiplier before tone mapping (default: scene file, else 1)
//   --gamma <g>           display gamma (default: scene file, else 2.2)
//   --tonemap <name>      tone mapping operator: Reinhard, Linear, Uncharted2, ACES (default: scene file, else Reinhard; cr/ToneMap.h)
//   --debug-view <name>   show one kind of surface data, unlit, instead of the lit image: None (default), BaseColor, Normal, Roughness,
//                         Metallic, AmbientOcclusion, Emissive, Opacity (see cr/DebugView.h; Scene::DebugMode)
//   --novsync             disable vsync
//   --noui                no on-screen UI (clean screenshots)
//   --gpu <n>             GPU index for kernels that can choose (vk, vkpt, cudapt); default: chosen by the kernel
//   --debug               debug graphics context + validation
//   --frames <n>          quit after n frames (automation)
//   --spp-per-frame <n>   cudapt, vkpt, dx12pt: samples per pixel per frame (Scene::SamplesPerFrame); 0 = automatic (the default),
//                         1 with --frames so that n frames are n samples
//   --stats             at exit, print one "STATS ..." line: scene load, startup and first frame time, average and p95 frame time,
//                         average render/GPU time and peak memory (for tools/perf/bench.ps1)
//   --screenshot <file>   save the last frame as PNG before quitting
//   --list-plugins        print available plugins and exit
//   --help                print the options and exit
class CR_API Application
{
public:
	explicit Application(cr::String inTitle = "clauderender");
	virtual ~Application();

	i32 Run(i32 inArgc, char** inArgv);

protected:
	virtual bool OnInit() { return true; }
	virtual void OnUpdate(f32 /*dt*/) {}
	virtual void OnRender() {}
	// Widgets (cr/Ui.h) of the app, once per frame. Not called with --noui.
	virtual void OnUi() {}
	virtual void OnResize(i32 /*width*/, i32 /*height*/) {}
	virtual void OnShutdown() {}
	// After the scene was replaced at runtime (RequestScene()): GetScene() is the new one, the app rebuilds what depends on it.
	virtual void OnSceneChanged() {}
	// Appended to the window title after the fps counter.
	virtual cr::String OnStatus() { return {}; }
	// Linear radiance of the last frame for --screenshot-hdr: see IRenderer::ReadRadiance(). Apps that own a renderer override it.
	virtual bool OnReadRadiance(cr::Array<f32>& /*outRgb*/, i32& /*outWidth*/, i32& /*outHeight*/) { return false; }

	IWindow& Window() { return *WindowPlugin; }
	IRenderDevice& Device() { return *DevicePlugin; }
	// The input meant for the app: without the mouse over the UI or the keys typed into it.
	const InputState& Input() const { return AppInput; }
	const CommandLine& Args() const { return ParsedArgs; }
	// The scene from --scene (or the demo scene). Loaded before OnInit(), shared by every render kernel.
	// It is replaced as a whole when the scene is switched at runtime (see OnSceneChanged()).
	Scene& GetScene() { return SceneData; }
	// Short name of the current scene: the file name, or "demo (built-in)".
	const cr::String& SceneName() const { return CurrentSceneName; }
	// Entries of a scene selector: every .json in assets/scenes (scanned once at startup, sorted by name), preceded by a virtual
	// "(External Scene)" / "(Built-in Demo)" entry when the current scene is not one of them;
	// that entry disappears once another scene was loaded (indices then shift down by one).
	const cr::Array<cr::String>& SceneEntries() const { return EntryNames; }
	i32 SelectedSceneEntry() const { return SelectedEntry; }
	// Switches to an entry of SceneEntries() at the start of the next frame (not while rendering). Virtual entries and the current
	// one are ignored. If the file fails to load, the current scene stays.
	void RequestScene(i32 inEntry) { PendingEntry = inEntry; }
	u64 FrameIndex() const { return CurrentFrame; }
	const FrameStats& Stats() const { return CurrentStats; }
	const PluginDescription& WindowDescription() const { return WindowPlugin.Description(); }
	const PluginDescription& DeviceDescription() const { return DevicePlugin.Description(); }
	void RequestQuit() { Quit = true; }

private:
	bool Startup();
	void Shutdown();
	void SaveScreenshot(const cr::String& inPath);
	void SaveHdrScreenshot(const cr::String& inPath);
	void ScanScenes();
	void ApplyPendingScene();

	cr::String Title;
	cr::String CurrentSceneName;
	cr::String CurrentScenePath; // empty for the built-in demo scene
	cr::Array<cr::String> EntryNames;
	cr::Array<cr::String> EntryPaths; // empty for the virtual entry
	i32 SelectedEntry = 0;
	i32 PendingEntry = -1;
	CommandLine ParsedArgs;
	InputState InputData; // as the window reports it
	InputState AppInput;
	Scene SceneData;
	PluginObject<IWindow> WindowPlugin; // declared first: must outlive the device
	PluginObject<IRenderDevice> DevicePlugin;
	cr::UniquePtr<UiLayer> Ui; // null with --noui
	FrameStats CurrentStats;
	u64 CurrentFrame = 0;
	f64 SceneLoadMs = 0.0; // --stats: time spent reading the startup scene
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
