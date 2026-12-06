#include "cr/Application.h"
#include "cr/Image.h"
#include "cr/Log.h"
#include "cr/Primitives.h"
#include "cr/Types.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <format>

namespace cr
{

Application::Application(std::string inTitle)
	: Title(std::move(inTitle))
{
}

Application::~Application() = default;

bool Application::Startup()
{
	const std::string renderName = ParsedArgs.Get("render", "gl");
	const std::string windowName = ParsedArgs.Get("window", "sdl3");
	const bool debug = ParsedArgs.Has("debug");

	// Load the scene first: a bad --scene fails fast, before any window opens.
	if (ParsedArgs.Has("scene"))
	{
		const std::string path = ParsedArgs.Get("scene");
		std::error_code ec; // absolute("") throws without it
		const std::filesystem::path full = std::filesystem::absolute(path, ec);
		LogInfo("Loading scene '{}'", ec ? path : full.lexically_normal().string());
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
	SceneData.Exposure = std::max(1e-4f, ParsedArgs.GetFloat("exposure", SceneData.Exposure)); // NaN: 1e-4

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
	return true;
}

void Application::Shutdown()
{
	// Destroy in reverse order: device resources need the window (GL context) alive.
	if (DevicePlugin)
	{
		DevicePlugin->Shutdown();
	}
	DevicePlugin.Reset();
	WindowPlugin.Reset();
}

void Application::SaveScreenshot(const std::string& inPath)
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
		std::printf("Usage: %s [options]\n"
		            "  --window <name>      window plugin (default: sdl3)\n"
		            "  --render <name>      render kernel plugin (default: gl)\n"
		            "  --scene <file>       .json scene, .obj or .gltf/.glb (default: built-in "
		            "demo scene)\n"
		            "  --width <n>          window width (default: %d)\n"
		            "  --height <n>         window height (default: %d)\n"
		            "  --exposure <f>       radiance multiplier before tone mapping (default: "
		            "scene, else 1)\n"
		            "  --novsync            disable vsync\n"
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
		std::printf("Plugin directory: %s\n", PluginLoader::PluginDirectory().c_str());
		for (const auto& name : PluginLoader::List(PluginKind::eWINDOW))
		{
			std::printf("  window: %s\n", name.c_str());
		}
		for (const auto& name : PluginLoader::List(PluginKind::eRENDER))
		{
			std::printf("  render: %s\n", name.c_str());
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
	const std::string screenshot = ParsedArgs.Get("screenshot");
	glm::ivec2 size = WindowPlugin->GetFramebufferSize();
	OnResize(size.x, size.y);

	using Clock = std::chrono::steady_clock;
	auto last = Clock::now();
	auto fpsStart = last;
	int fpsFrames = 0;
	while (!Quit)
	{
		WindowPlugin->PollEvents(InputData);
		if (InputData.QuitRequested || InputData.WasPressed(Key::eESCAPE))
		{
			break;
		}

		if (InputData.Resized)
		{
			size = WindowPlugin->GetFramebufferSize();
			OnResize(size.x, size.y);
		}

		auto now = Clock::now();
		float dt = std::chrono::duration<float>(now - last).count();
		last = now;

		OnUpdate(dt);
		DevicePlugin->BeginFrame();
		OnRender();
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
		const auto presented = Clock::now();
		const double elapsed = std::chrono::duration<double>(presented - fpsStart).count();
		if (elapsed >= 0.5)
		{
			std::string title = std::format("{} - {:.0f} fps", Title, fpsFrames / elapsed);
			if (const std::string status = OnStatus(); !status.empty())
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
