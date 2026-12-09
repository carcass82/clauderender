#include "cr/Application.h"

#include "cr/DebugView.h"
#include "cr/Image.h"
#include "cr/Log.h"
#include "cr/Primitives.h"
#include "cr/ToneMapNames.h"
#include "cr/Types.h"
#include "cr/base/Algorithm.h"
#include "cr/base/FileSystem.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"
#include "cr/base/Process.h"
#include "cr/base/String.h"
#include "cr/base/Time.h"
#include "ui/UiLayer.h"

namespace cr
{

Application::Application(cr::String inTitle)
	: Title(cr::Move(inTitle))
{
}

Application::~Application() = default;

namespace
{

cr::String Lower(cr::String inText)
{
	for (char& c : inText)
	{
		c = char(cr::ToLower(c));
	}
	return inText;
}

// A comparable form of a path: absolute, forward slashes, lower case (Windows file names are case-insensitive).
cr::String NormalizedPath(const cr::String& inPath)
{
	cr::String text = Lower(cr::AbsolutePathString(inPath));
	for (char& c : text)
	{
		c = c == '\\' ? '/' : c;
	}
	return text;
}

} // namespace

// Lists assets/scenes once; CurrentScenePath (empty: demo scene) is selected when it is one of the files.
void Application::ScanScenes()
{
	cr::Array<cr::Path> files;
	for (const cr::Path& entry : cr::ListDirectory(cr::Path(CR_ASSET_DIR) / "scenes"))
	{
		if (Lower(entry.extension().string()) == ".json")
		{
			files.push_back(entry);
		}
	}
	cr::Sort(files.begin(), files.end());

	const cr::String current = CurrentScenePath.empty() ? cr::String() : NormalizedPath(CurrentScenePath);
	SelectedEntry = -1;
	for (const cr::Path& file : files)
	{
		if (!current.empty() && NormalizedPath(file.string()) == current)
		{
			SelectedEntry = i32(EntryNames.size());
		}
		EntryNames.push_back(file.stem().string());
		EntryPaths.push_back(file.string());
	}
	if (SelectedEntry < 0)
	{
		// Not in assets/scenes: a virtual first entry stands for it.
		EntryNames.insert(EntryNames.begin(), CurrentScenePath.empty() ? "(Built-in Demo)" : "(External Scene)");
		EntryPaths.insert(EntryPaths.begin(), cr::String());
		SelectedEntry = 0;
	}
}

// Replaces the scene with the entry asked for by RequestScene(); the old one stays if the new one does not load.
void Application::ApplyPendingScene()
{
	const i32 entry = PendingEntry;
	PendingEntry = -1;
	if (entry < 0 || entry >= i32(EntryPaths.size()) || entry == SelectedEntry || EntryPaths[usize(entry)].empty())
	{
		return;
	}
	const cr::String path = EntryPaths[usize(entry)]; // a copy: the list may shrink below
	LogInfo("Loading scene '{}'", path);
	Scene fresh; // LoadScene() appends: never load into the current scene
	if (!LoadScene(path, fresh))
	{
		LogError("Scene '{}' not loaded, keeping the current one", path);
		return;
	}
	fresh.DebugMode = SceneData.DebugMode; // a viewing mode: survives the switch
	fresh.SamplesPerFrame = SceneData.SamplesPerFrame;
	SceneData = cr::Move(fresh);
	SelectedEntry = entry;
	// The virtual entry (always first, no path) stands for a scene that can no longer be reloaded: drop it.
	if (EntryPaths.front().empty())
	{
		EntryNames.erase(EntryNames.begin());
		EntryPaths.erase(EntryPaths.begin());
		--SelectedEntry;
	}
	CurrentScenePath = path;
	CurrentSceneName = cr::Path(path).filename().string();
	OnSceneChanged();
}

bool Application::Startup()
{
	const cr::String renderName = ParsedArgs.Get("render", "gl");
	const cr::String windowName = ParsedArgs.Get("window", "sdl3");
	const bool debug = ParsedArgs.Has("debug");

	// Load the scene first: a bad --scene fails fast, before any window opens.
	if (ParsedArgs.Has("scene"))
	{
		const cr::String path = ParsedArgs.Get("scene");
		LogInfo("Loading scene '{}'", cr::AbsolutePathString(path));
		const auto loadStart = cr::Now();
		if (!LoadScene(path, SceneData))
		{
			return false;
		}
		SceneLoadMs = cr::ElapsedMs(loadStart);
		CurrentScenePath = path;
		CurrentSceneName = cr::Path(path).filename().string();
	}
	else
	{
		LogInfo("Loading scene: built-in demo scene");
		SceneData = MakeDemoScene();
		CurrentSceneName = "demo (built-in)";
	}
	ScanScenes();

	// --exposure wins over the scene file.
	SceneData.Exposure = cr::Max(1e-4f, ParsedArgs.GetFloat("exposure", SceneData.Exposure)); // NaN: 1e-4
	SceneData.Gamma = cr::Max(0.1f, ParsedArgs.GetFloat("gamma", SceneData.Gamma));

	// A run with --frames N is an automated one: N frames are N samples unless --spp-per-frame says otherwise (0: automatic).
	SceneData.SamplesPerFrame = cr::Max(0, ParsedArgs.GetInt("spp-per-frame", ParsedArgs.Has("frames") ? 1 : 0));

	if (ParsedArgs.Has("tonemap") && !ParseToneMapper(ParsedArgs.Get("tonemap"), SceneData.ToneMapping))
	{
		cr::String valid;
		for (const cr::String& name : ToneMapperNames())
		{
			valid += (valid.empty() ? "" : ", ") + name;
		}
		LogError("Unknown --tonemap '{}' (one of: {})", ParsedArgs.Get("tonemap"), valid);
		return false;
	}

	if (ParsedArgs.Has("debug-view") && !ParseDebugView(ParsedArgs.Get("debug-view"), SceneData.DebugMode))
	{
		cr::String valid;
		for (const cr::String& name : DebugViewNames())
		{
			valid += (valid.empty() ? "" : ", ") + name;
		}
		LogError("Unknown --debug-view '{}' (one of: {})", ParsedArgs.Get("debug-view"), valid);
		return false;
	}

	// The render kernel decides what the window has to create (GL context, Vulkan surface, ...).
	DevicePlugin = PluginLoader::LoadRenderDevice(renderName);
	if (!DevicePlugin)
	{
		return false;
	}

	WindowPlugin = PluginLoader::LoadWindow(windowName);
	if (!WindowPlugin)
	{
		return false;
	}

	WindowDesc desc;
	Title += " [" + windowName + " / " + renderName + "] (" CR_BUILD_CONFIG ")";
	desc.Title = Title;
	desc.Width = ParsedArgs.GetInt("width", desc.Width);
	desc.Height = ParsedArgs.GetInt("height", desc.Height);
	desc.Api = DevicePlugin->RequiredApi();
	desc.Vsync = !ParsedArgs.Has("novsync");
	desc.DebugContext = debug;
	if (!WindowPlugin->Create(desc))
	{
		LogError("Window creation failed");
		return false;
	}
	DeviceOptions options{.Debug = debug, .Vsync = desc.Vsync, .GpuIndex = ParsedArgs.GetInt("gpu", -1)};
	if (!DevicePlugin->Init(*WindowPlugin, options))
	{
		LogError("Render kernel '{}' initialization failed", renderName);
		return false;
	}
	LogInfo("Render kernel: {} ({})", DevicePlugin->Caps().ApiName, DevicePlugin->Caps().DeviceName);
	if (!ParsedArgs.Has("noui"))
	{
		Ui = cr::MakeUnique<UiLayer>(*DevicePlugin);
		if (!Ui->Init())
		{
			LogWarning("UI unavailable");
			Ui.reset();
		}
	}
	return true;
}

void Application::Shutdown()
{
	// Destroy in reverse order: device resources need the window (GL context) alive.
	Ui.reset();
	if (DevicePlugin)
	{
		DevicePlugin->Shutdown();
	}
	DevicePlugin.Reset();
	WindowPlugin.Reset();
}

void Application::SaveScreenshot(const cr::String& inPath)
{
	Image image;
	if (DevicePlugin->ReadBackbuffer(image.Pixels, image.Width, image.Height) && image.SavePng(inPath))
	{
		LogInfo("Screenshot saved to '{}'", inPath);
	}
}

void Application::SaveHdrScreenshot(const cr::String& inPath)
{
	cr::Array<f32> rgb;
	i32 width = 0, height = 0;
	if (!OnReadRadiance(rgb, width, height))
	{
		LogError("--screenshot-hdr: this renderer has no linear radiance (path tracers only, not with a debug view)");
		return;
	}
	if (SavePfm(inPath, rgb, width, height))
	{
		LogInfo("HDR screenshot saved to '{}'", inPath);
	}
}

i32 Application::Run(i32 inArgc, char** inArgv)
{
	const auto runStart = cr::Now();
	ParsedArgs = CommandLine(inArgc, inArgv);

	if (ParsedArgs.Has("help"))
	{
		cr::Print("Usage: %s [options]\n"
		          "  --window <name>      window plugin (default: sdl3)\n"
		          "  --render <name>      render kernel plugin (default: gl)\n"
		          "  --scene <file>       .json scene, .obj or .gltf/.glb (default: built-in "
		          "demo scene);\n"
		          "                       wins over the scene selector of the UI\n"
		          "  --width <n>          window width (default: %d)\n"
		          "  --height <n>         window height (default: %d)\n"
		          "  --exposure <f>       radiance multiplier before tone mapping (default: "
		          "scene, else 1)\n"
		          "  --gamma <g>          display gamma (default: scene, else 2.2)\n"
		          "  --tonemap <name>     Reinhard (default), Linear, Uncharted2 or ACES (default: scene, else Reinhard)\n"
		          "  --debug-view <name>  show one kind of surface data, unlit: None (default), BaseColor, Normal,\n"
		          "                       Roughness, Metallic, AmbientOcclusion, Emissive, Opacity\n"
		          "  --novsync            disable vsync\n"
		          "  --noui               no on-screen UI\n"
		          "  --gpu <n>            GPU index (vk, vkpt, cudapt, dx11, dx12, dx12pt)\n"
		          "  --debug              debug graphics context / Vulkan validation\n"
		          "  --frames <n>         quit after n frames\n"
		          "  --spp-per-frame <n>  cudapt, vkpt, dx12pt: samples per pixel per frame; 0 = automatic (about 10 ms of GPU work), the default;\n"
		          "                       1 with --frames, so that n frames are n samples\n"
		          "  --stats            at exit print one STATS line: load/startup/first frame, average and p95 frame time, peak memory\n"
		          "  --screenshot <file>  with --frames: save the last frame as PNG\n"
		          "  --screenshot-hdr <file>  with --frames: save the linear radiance (before exposure, tone map and gamma) as PFM;\n"
		          "                       path tracers only\n"
		          "  --list-plugins      list available window and render plugins, then exit\n"
		          "  --help               show this help, then exit\n",
		          inArgc > 0 ? inArgv[0] : "cr_viewer",
		          WindowDesc{}.Width,
		          WindowDesc{}.Height);
		return 0;
	}

	if (ParsedArgs.Has("list-plugins"))
	{
		cr::Print("Plugin directory: %s\n", PluginLoader::PluginDirectory().c_str());
		for (const auto& name : PluginLoader::List(PluginKind::eWINDOW))
		{
			cr::Print("  window: %s\n", name.c_str());
		}
		for (const auto& name : PluginLoader::List(PluginKind::eRENDER))
		{
			cr::Print("  render: %s\n", name.c_str());
		}
		return 0;
	}

	if (!Startup())
	{
		Shutdown();
		return 1;
	}
	if (!OnInit())
	{
		OnShutdown(); // let the app release what it created before failing
		Shutdown();
		return 1;
	}

	const i32 maxFrames = ParsedArgs.GetInt("frames", 0);
	const cr::String screenshot = ParsedArgs.Get("screenshot");
	const cr::String screenshotHdr = ParsedArgs.Get("screenshot-hdr");
	cr::Int2 size = WindowPlugin->GetFramebufferSize();
	OnResize(size.x, size.y);

	const bool wantStats = ParsedArgs.Has("stats");
	const f64 startupMs = cr::ElapsedMs(runStart);
	cr::Array<f64> frameTimes; // --stats: whole frame, ms, the first one separate (warm-up: shaders, BVH, first upload)
	f64 statsRenderSum = 0.0, statsGpuSum = 0.0;
	i32 statsGpuFrames = 0;
	auto last = cr::Now();
	auto fpsStart = last;
	i32 fpsFrames = 0;
	f64 updateSum = 0.0, renderSum = 0.0, gpuSum = 0.0; // ms over the fps window
	i32 gpuFrames = 0;
	while (!Quit)
	{
		WindowPlugin->PollEvents(InputData);
		if (InputData.QuitRequested)
		{
			break;
		}

		if (InputData.Resized)
		{
			size = WindowPlugin->GetFramebufferSize();
			OnResize(size.x, size.y);
		}

		auto now = cr::Now();
		f32 dt = cr::SecondsBetween<f32>(last, now);
		last = now;

		if (Ui)
		{
			Ui->NewFrame(InputData, WindowPlugin->GetWindowSize(), WindowPlugin->GetFramebufferSize(), dt);
			AppInput = Ui->AppInput(InputData);
		}
		else
		{
			AppInput = InputData;
		}
		if (AppInput.WasPressed(Key::eESCAPE))
		{
			break;
		}

		ApplyPendingScene(); // outside BeginFrame/EndFrame: the kernels may release the old scene's resources
		const auto updateStart = cr::Now();
		OnUpdate(dt);
		updateSum += cr::ElapsedMs(updateStart);
		DevicePlugin->BeginFrame();
		const auto renderStart = cr::Now();
		DevicePlugin->BeginGpuTimer();
		OnRender();
		DevicePlugin->EndGpuTimer();
		const f64 renderMs = cr::ElapsedMs(renderStart);
		renderSum += renderMs;
		const f32 gpuMs = DevicePlugin->GpuTimeMs();
		if (gpuMs >= 0.0f)
		{
			gpuSum += gpuMs;
			++gpuFrames;
		}
		if (wantStats && !frameTimes.empty()) // the first frame is warm-up
		{
			statsRenderSum += renderMs;
			if (gpuMs >= 0.0f)
			{
				statsGpuSum += gpuMs;
				++statsGpuFrames;
			}
		}
		if (Ui)
		{
			OnUi();
			Ui->Render();
		}
		++CurrentFrame;
		bool lastFrame = maxFrames > 0 && CurrentFrame >= u64(maxFrames);
		// Read back before presenting: the back buffer content is undefined after a swap.
		if (lastFrame && !screenshot.empty())
		{
			SaveScreenshot(screenshot);
		}
		if (lastFrame && !screenshotHdr.empty())
		{
			SaveHdrScreenshot(screenshotHdr);
		}
		DevicePlugin->EndFrame();
		const auto presented = cr::Now();
		if (wantStats)
		{
			frameTimes.push_back(cr::SecondsBetween(now, presented) * 1000.0);
		}
		if (lastFrame)
		{
			break;
		}

		++fpsFrames;
		const f64 elapsed = cr::SecondsBetween(fpsStart, presented);
		if (elapsed >= 0.5)
		{
			CurrentStats = {.Fps = f32(fpsFrames / elapsed),
			                .FrameMs = f32(elapsed * 1000.0 / fpsFrames),
			                .UpdateMs = f32(updateSum / fpsFrames),
			                .RenderMs = f32(renderSum / fpsFrames),
			                .GpuRenderMs = gpuFrames > 0 ? f32(gpuSum / gpuFrames) : -1.0f};
			updateSum = renderSum = gpuSum = 0.0;
			gpuFrames = 0;
			cr::String title = cr::FormatString("{} - {:.0f} fps", Title, fpsFrames / elapsed);
			if (const cr::String status = OnStatus(); !status.empty())
			{
				title += " - " + status;
			}
			WindowPlugin->SetTitle(title);
			fpsStart = presented;
			fpsFrames = 0;
		}
	}

	if (wantStats && !frameTimes.empty())
	{
		const f64 first = frameTimes.front();
		cr::Array<f64> rest(frameTimes.begin() + (frameTimes.size() > 1 ? 1 : 0), frameTimes.end());
		cr::Sort(rest.begin(), rest.end());
		f64 sum = 0.0;
		for (const f64 ms : rest)
		{
			sum += ms;
		}
		const f64 avg = sum / f64(rest.size());
		const f64 p95 = rest[usize(f64(rest.size() - 1) * 0.95)];
		const f64 renderAvg = statsRenderSum / f64(rest.size());
		const f64 gpuAvg = statsGpuFrames > 0 ? statsGpuSum / statsGpuFrames : -1.0;
		cr::Print("STATS scene_load_ms=%.1f startup_ms=%.1f first_frame_ms=%.2f avg_ms=%.3f p95_ms=%.3f render_ms=%.3f gpu_ms=%.3f frames=%d "
		          "peak_mb=%.1f\n",
		          SceneLoadMs,
		          startupMs,
		          first,
		          avg,
		          p95,
		          renderAvg,
		          gpuAvg,
		          i32(frameTimes.size()),
		          f64(cr::PeakMemoryBytes()) / (1024.0 * 1024.0));
	}

	OnShutdown();
	Shutdown();
	return 0;
}

} // namespace cr
