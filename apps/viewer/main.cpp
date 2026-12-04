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

#include <glm/geometric.hpp>

#include <algorithm>
#include <memory>

class ViewerApp : public cr::Application {
public:
    ViewerApp() : Application("cr_viewer") {}

protected:
    bool OnInit() override
    {
        cr::Scene& scene = GetScene();
        // Bare model files often carry no lights: add a sun so there is something to see.
        // Scenes that define a background (an environment light) are left as they are.
        bool emissive = std::any_of(scene.materials.begin(), scene.materials.end(),
                                    [](const cr::Material& m) { return m.emissive != glm::vec3(0.0f); });
        if (scene.lights.empty() && !emissive && !scene.background) {
            cr::LogInfo("Scene has no lights: adding a default sun");
            scene.lights.push_back(cr::Light{});
        }
        m_renderer = cr::CreateRenderer(Device());
        if (!m_renderer->Init()) return false;
        m_renderer->SetScene(scene);

        cr::Bounds bounds = scene.ComputeBounds();
        float radius = bounds.IsValid() ? glm::length(bounds.Extent()) * 0.5f : 5.0f;
        m_camera.farPlane = std::max(200.0f, radius * 4.0f);
        m_controller.moveSpeed = std::max(1.0f, radius * 0.3f);
        if (scene.camera) {
            // The scene's own viewpoint: identical in every render kernel.
            m_camera.position = scene.camera->position;
            m_camera.fovY = scene.camera->fovY;
            m_camera.LookAt(scene.camera->target);
        } else if (bounds.IsValid()) {
            m_camera.position = bounds.Center() + glm::vec3(0.0f, radius * 0.3f, radius * 1.2f);
            m_camera.LookAt(bounds.Center());
        }
        return true;
    }

    void OnResize(int width, int height) override
    {
        if (height > 0) m_camera.aspect = float(width) / float(height);
    }

    void OnUpdate(float dt) override
    {
        m_controller.Update(m_camera, Input(), dt);
        auto* forward = dynamic_cast<cr::ForwardRenderer*>(m_renderer.get());
        if (forward && Input().WasPressed(cr::Key::F1)) {
            forward->settings.shadows = !forward->settings.shadows;
            cr::LogInfo("Shadows {}", forward->settings.shadows ? "on" : "off");
        }
    }

    void OnRender() override { m_renderer->Render(m_camera); }

    std::string OnStatus() override { return m_renderer->Status(); }

    void OnShutdown() override { m_renderer.reset(); }   // before the device goes away

private:
    cr::Camera m_camera;
    cr::FlyCameraController m_controller;
    std::unique_ptr<cr::IRenderer> m_renderer;
};

CR_APP_MAIN(ViewerApp)
