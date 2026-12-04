#pragma once

#include <cr/PtScene.h>
#include <cr/Renderer.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/ThreadPool.h>
#include <cr/Window.h>

#include <glm/vec3.hpp>

#include <cstdint>
#include <vector>

// CPU driver of the shared path tracing integrator (cr/PathTracing.h):
//  - one sample per pixel per Render() call, accumulated while the camera does not move;
//  - image split in 16x16 tiles processed by a thread pool (cache-friendly: a tile's rays are coherent).
class PathTracer final : public cr::IRenderer {
public:
    PathTracer(cr::IWindow& window, cr::CpuFramebuffer& framebuffer);

    bool Init() override { return true; }
    void SetScene(const cr::Scene& scene) override;
    void Render(const cr::Camera& camera) override;
    std::string Status() const override;

private:
    static constexpr int kTileSize = 16;

    void RenderTile(int tileIndex, int tilesX, const cr::PtSceneView& scene);

    cr::IWindow& m_window;
    cr::CpuFramebuffer& m_framebuffer;
    cr::ThreadPool m_pool;

    cr::PtScene m_scene;
    cr::PtView m_view;
    std::vector<glm::vec3> m_accum;   // sum of radiance samples per pixel
    uint32_t m_sampleCount = 0;
    double m_totalMs = 0.0;
};
