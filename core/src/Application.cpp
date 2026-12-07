#include "cr/Application.h"

#include "cr/Image.h"
#include "cr/Log.h"
#include "cr/Primitives.h"
#include "cr/Types.h"
#include "cr/base/FileSystem.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"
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
		if (!LoadScene(path, SceneData))
		{
			return false;
		}
	}
	else
	{
		LogInfo("Loading scene: built-in demo scene");
		SceneData = MakeDemoScene();
	}

	// --exposure wins over the scene file.
	SceneData.Exposure = cr::Max(1e-4f, ParsedArgs.GetFloat("exposure", SceneData.Exposure)); // NaN: 1e-4
	SceneData.Gamma = cr::Max(0.1f, ParsedArgs.GetFloat("gamma", SceneData.Gamma));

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

int Application::Run(int inArgc, char** inArgv)
{
	ParsedArgs = CommandLine(inArgc, inArgv);

	if (ParsedArgs.Has("help"))
	{
		cr::Print("Usage: %s [options]\n"
		          "  --window <name>      window plugin (default: sdl3)\n"
		          "  --render <name>      render kernel plugin (default: gl)\n"
		          "  --scene <file>       .json scene, .obj or .gltf/.glb (default: built-in "
		          "demo scene)\n"
		          "  --width <n>          window width (default: %d)\n"
		          "  --height <n>         window height (default: %d)\n"
		          "  --exposure <f>       radiance multiplier before tone mapping (default: "
		          "scene, else 1)\n"
		          "  --gamma <g>          display gamma (default: scene, else 2.2)\n"
		          "  --novsync            disable vsync\n"
		          "  --noui               no on-screen UI\n"
		          "  --gpu <n>            GPU index (vk, vkpt, cuda, dx11, dx12, dx12pt)\n"
		          "  --debug              debug graphics context / Vulkan validation\n"
		          "  --frames <n>         quit after n frames\n"
		          "  --screenshot <file>  with --frames: save the last frame as PNG\n"
		          "  --list-plugins       list available window and render plugins, then exit\n"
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

	const int maxFrames = ParsedArgs.GetInt("frames", 0);
	const cr::String screenshot = ParsedArgs.Get("screenshot");
	cr::Int2 size = WindowPlugin->GetFramebufferSize();
	OnResize(size.x, size.y);

	auto last = cr::Now();
	auto fpsStart = last;
	int fpsFrames = 0;
	double updateSum = 0.0, renderSum = 0.0, gpuSum = 0.0; // ms over the fps window
	int gpuFrames = 0;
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
		float dt = cr::SecondsBetween<float>(last, now);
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

		const auto updateStart = cr::Now();
		OnUpdate(dt);
		updateSum += cr::ElapsedMs(updateStart);
		DevicePlugin->BeginFrame();
		const auto renderStart = cr::Now();
		DevicePlugin->BeginGpuTimer();
		OnRender();
		DevicePlugin->EndGpuTimer();
		renderSum += cr::ElapsedMs(renderStart);
		if (const float gpuMs = DevicePlugin->GpuTimeMs(); gpuMs >= 0.0f)
		{
			gpuSum += gpuMs;
			++gpuFrames;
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
		DevicePlugin->EndFrame();
		if (lastFrame)
		{
			break;
		}

		++fpsFrames;
		const auto presented = cr::Now();
		const double elapsed = cr::SecondsBetween(fpsStart, presented);
		if (elapsed >= 0.5)
		{
			CurrentStats = {.Fps = float(fpsFrames / elapsed),
			                .FrameMs = float(elapsed * 1000.0 / fpsFrames),
			                .UpdateMs = float(updateSum / fpsFrames),
			                .RenderMs = float(renderSum / fpsFrames),
			                .GpuRenderMs = gpuFrames > 0 ? float(gpuSum / gpuFrames) : -1.0f};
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

	OnShutdown();
	Shutdown();
	return 0;
}

} // namespace cr
