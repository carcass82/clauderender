// The basic application: renders the scene given with --scene (or the built-in demo scene)
// with the selected render kernel's renderer (ForwardRenderer for raster kernels).
//
//   cr_viewer [--window sdl3|glfw] [--render gl|vk|sw|pt|cuda] [--scene assets/scenes/cornell.json]
//
// Controls: WASD/QE move, right mouse button look, Shift faster, F1 toggle shadows (raster), Esc quit.

#include <cr/Application.h>
#include <cr/Camera.h>
#include <cr/ForwardRenderer.h>
#include <cr/Log.h>
#include <cr/Renderer.h>
#include <cr/Ui.h>
#include <cr/base/Algorithm.h>
#include <cr/base/FileSystem.h>
#include <cr/base/Math.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>

class ViewerApp : public cr::Application
{
public:
	ViewerApp()
		: Application("cr_viewer")
	{
	}

protected:
	bool OnInit() override
	{
		cr::Scene& scene = GetScene();
		SceneLabel = "Scene: " + (Args().Has("scene") ? cr::Path(Args().Get("scene")).filename().string() : cr::String("demo (built-in)"));
		// Bare model files often carry no lights: add a sun so there is something to see.
		// Scenes that define a background (an environment light) are left as they are.
		bool emissive = cr::AnyOf(scene.Materials.begin(),
		                          scene.Materials.end(),
		                          [](const cr::Material& inM) { return inM.Emissive != cr::Float3(0.0f); });
		if (scene.Lights.empty() && !emissive && !scene.Background && !scene.Environment.IsValid())
		{
			cr::LogInfo("Scene has no lights: adding a default sun");
			scene.Lights.push_back(cr::Light{});
		}
		Renderer = cr::CreateRenderer(Device());
		if (!Renderer->Init())
		{
			return false;
		}
		Renderer->SetScene(scene);

		cr::Bounds bounds = scene.ComputeBounds();
		float radius = bounds.IsValid() ? cr::Length(bounds.Extent()) * 0.5f : 5.0f;
		Camera.FarPlane = cr::Max(200.0f, radius * 4.0f);
		Controller.MoveSpeed = cr::Max(1.0f, radius * 0.3f);
		if (scene.Camera)
		{
			// The scene's own viewpoint: identical in every render kernel.
			Camera.Position = scene.Camera->Position;
			Camera.FovY = scene.Camera->FovY;
			Camera.LookAt(scene.Camera->Target);
		}
		else if (bounds.IsValid())
		{
			Camera.Position = bounds.Center() + cr::Float3(0.0f, radius * 0.3f, radius * 1.2f);
			Camera.LookAt(bounds.Center());
		}
		return true;
	}

	void OnResize(int inWidth, int inHeight) override
	{
		if (inHeight > 0)
		{
			Camera.Aspect = float(inWidth) / float(inHeight);
		}
	}

	void OnUpdate(float inDt) override
	{
		Controller.Update(Camera, Input(), inDt);
		auto* forward = dynamic_cast<cr::ForwardRenderer*>(Renderer.get());
		if (forward && Input().WasPressed(cr::Key::eF1))
		{
			forward->Settings.Shadows = !forward->Settings.Shadows;
			cr::LogInfo("Shadows {}", forward->Settings.Shadows ? "on" : "off");
		}
	}

	void OnRender() override { Renderer->Render(Camera); }

	void OnUi() override
	{
		cr::ui::BeginPanel("Controls");
		cr::ui::Text(SceneLabel);
		// Every renderer reads the exposure each frame.
		cr::ui::SpinBox("Exposure", GetScene().Exposure, 0.1f, 1e-4f);
		cr::ui::EndPanel();
	}

	cr::String OnStatus() override { return Renderer->Status(); }

	void OnShutdown() override { Renderer.reset(); } // before the device goes away

private:
	cr::Camera Camera;
	cr::FlyCameraController Controller;
	cr::UniquePtr<cr::IRenderer> Renderer;
	cr::String SceneLabel;
};

CR_APP_MAIN(ViewerApp)
