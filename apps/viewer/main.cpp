// The basic application: renders the scene given with --scene (or the built-in demo scene)
// with the selected render kernel's renderer (ForwardRenderer for raster kernels).
//
//   cr_viewer [--window sdl3|glfw] [--render gl|vk|sw|swpt|cudapt] [--scene assets/scenes/cornell.json]
//
// The panel has a Debug View drop-down (or --debug-view <name>): one kind of material data, unlit (cr/DebugView.h).
//
// Controls: WASD/QE move, right mouse button look, Shift faster, F1 toggle shadows (raster), Esc quit.

#include <cr/Application.h>
#include <cr/Camera.h>
#include <cr/DebugView.h>
#include <cr/ForwardRenderer.h>
#include <cr/Log.h>
#include <cr/Renderer.h>
#include <cr/ToneMapNames.h>
#include <cr/Types.h>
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
		Renderer = cr::CreateRenderer(Device());
		if (!Renderer->Init())
		{
			return false;
		}
		ApplyScene();
		return true;
	}

	void OnSceneChanged() override { ApplyScene(); } // SetScene() releases the old scene's resources and restarts accumulation

	// Everything that depends on the scene: also run when the scene is switched at runtime.
	void ApplyScene()
	{
		cr::Scene& scene = GetScene();
		SceneLabel = "Scene: " + SceneName();
		TriangleLabel = "Triangles: " + GroupDigits(CountTriangles(scene));
		// Bare model files often carry no lights: add a sun so there is something to see.
		// Scenes that define a background (an environment light) are left as they are.
		bool emissive = cr::AnyOf(scene.Materials.begin(),
		                          scene.Materials.end(),
		                          [](const cr::Material& inM) { return inM.Emissive != cr::Float3(0.0f); });
		if (scene.Lights.empty() && !emissive && !scene.Background && !scene.Sky.IsValid())
		{
			cr::LogInfo("Scene has no lights: adding a default sun");
			scene.Lights.push_back(cr::Light{.Intensity = cr::kPI}); // pi: a white surface facing it reads 1
		}
		Renderer->SetScene(scene);

		cr::Bounds bounds = scene.ComputeBounds();
		f32 radius = bounds.IsValid() ? cr::Length(bounds.Extent()) * 0.5f : 5.0f;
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
			Camera.FovY = cr::Camera().FovY; // not the previous scene's
			Camera.LookAt(bounds.Center());
		}
	}

	void OnResize(i32 inWidth, i32 inHeight) override
	{
		if (inHeight > 0)
		{
			Camera.Aspect = f32(inWidth) / f32(inHeight);
		}
	}

	void OnUpdate(f32 inDt) override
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
		DrawStats();
		i32 entry = SelectedSceneEntry();
		if (cr::ui::Combo("Scene", entry, SceneEntries()))
		{
			RequestScene(entry);
		}
		// Every renderer reads these three each frame.
		cr::ui::SpinBox("Exposure", GetScene().Exposure, 0.1f, 1e-4f);
		cr::ui::SpinBox("Gamma", GetScene().Gamma, 0.1f, 0.1f);
		i32 toneMapper = i32(GetScene().ToneMapping);
		if (cr::ui::Combo("Tone Mapper", toneMapper, cr::ToneMapperNames()))
		{
			GetScene().ToneMapping = cr::ToneMapper(toneMapper);
		}
		// One kind of surface data, unlit, instead of the lit image (cr/DebugView.h).
		i32 debugView = i32(GetScene().DebugMode);
		if (cr::ui::Combo("Debug View", debugView, cr::DebugViewNames()))
		{
			GetScene().DebugMode = cr::DebugView(debugView);
		}
		cr::ui::EndPanel();
	}

	cr::String OnStatus() override { return Renderer->Status(); }

	bool OnReadRadiance(cr::Array<f32>& outRgb, i32& outWidth, i32& outHeight) override
	{
		return Renderer->ReadRadiance(outRgb, outWidth, outHeight);
	}

	void OnShutdown() override { Renderer.reset(); } // before the device goes away

private:
	// Triangles drawn: every instance counts.
	static u64 CountTriangles(const cr::Scene& inScene)
	{
		u64 triangles = 0;
		for (const cr::MeshInstance& instance : inScene.Instances)
		{
			for (const cr::SubMesh& sub : inScene.Meshes[instance.MeshIndex].SubMeshes)
			{
				triangles += sub.IndexCount / 3;
			}
		}
		return triangles;
	}

	// 1234567 -> "1,234,567"
	static cr::String GroupDigits(u64 inValue)
	{
		cr::String text = cr::ToString(inValue);
		for (i32 i = i32(text.size()) - 3; i > 0; i -= 3)
		{
			text.insert(usize(i), 1, ',');
		}
		return text;
	}

	void DrawStats()
	{
		const cr::FrameStats& stats = Stats();
		cr::ui::BeginGroupBox("Stats");
		cr::ui::Text(SceneLabel);
		cr::ui::Text(cr::FormatString("Window: {} ({})", WindowDescription().DisplayName, WindowDescription().FileName));
		cr::ui::Text(cr::FormatString("Render: {} ({})", DeviceDescription().DisplayName, DeviceDescription().FileName));
		cr::ui::Text(cr::FormatString("FPS: {:.1f}", stats.Fps));
		cr::ui::Text(cr::FormatString("Frame: {:.2f} ms", stats.FrameMs));
		cr::ui::Text(cr::FormatString("Update: {:.2f} ms", stats.UpdateMs));
		cr::ui::Text(cr::FormatString("Render (CPU): {:.2f} ms", stats.RenderMs));
		cr::ui::Text(stats.GpuRenderMs < 0.0f ? cr::String("Render (GPU): n/a") : cr::FormatString("Render (GPU): {:.2f} ms", stats.GpuRenderMs));
		cr::ui::Text(TriangleLabel);
		cr::ui::EndGroupBox();
	}

	cr::Camera Camera;
	cr::FlyCameraController Controller;
	cr::UniquePtr<cr::IRenderer> Renderer;
	cr::String SceneLabel;
	cr::String TriangleLabel;
};

CR_APP_MAIN(ViewerApp)
