#include "PathTracer.h"

#include <cr/Log.h>

#include <algorithm>
#include <chrono>
#include <format>

PathTracer::PathTracer(cr::IWindow& window, cr::CpuFramebuffer& framebuffer)
    : m_window(window), m_framebuffer(framebuffer)
{
    cr::LogInfo("Path tracer: {} threads, {}x{} tiles", m_pool.Size(), kTileSize, kTileSize);
}

void PathTracer::SetScene(const cr::Scene& scene)
{
    m_scene.Build(scene);
    m_view = {};   // restart accumulation
}

void PathTracer::RenderTile(int tileIndex, int tilesX, const cr::PtSceneView& scene)
{
    const int x0 = (tileIndex % tilesX) * kTileSize, y0 = (tileIndex / tilesX) * kTileSize;
    const int x1 = std::min(x0 + kTileSize, m_view.width), y1 = std::min(y0 + kTileSize, m_view.height);
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) {
            const size_t pixel = size_t(y) * m_view.width + x;
            m_framebuffer.pixels[pixel] = cr::PtShadePixel(scene, m_view, x, y, m_sampleCount, m_accum[pixel]);
        }
}

void PathTracer::Render(const cr::Camera& camera)
{
    glm::ivec2 size = m_window.GetFramebufferSize();
    if (!m_scene.scene || size.x <= 0 || size.y <= 0) return;

    cr::PtView view;
    view.position = camera.position;
    camera.RayBasis(view.forward, view.right, view.up);
    view.width = size.x;
    view.height = size.y;
    if (!(view == m_view)) {   // camera moved or window resized: restart accumulation
        m_view = view;
        m_accum.assign(size_t(size.x) * size.y, glm::vec3(0.0f));
        m_framebuffer.width = size.x;
        m_framebuffer.height = size.y;
        m_framebuffer.pixels.assign(m_accum.size(), 0xff000000u);
        m_sampleCount = 0;
        m_totalMs = 0.0;
    }

    auto start = std::chrono::steady_clock::now();
    const cr::PtSceneView scene = m_scene.HostView();
    const int tilesX = (size.x + kTileSize - 1) / kTileSize;
    const int tilesY = (size.y + kTileSize - 1) / kTileSize;
    m_pool.ParallelFor(tilesX * tilesY, [&](int tile) { RenderTile(tile, tilesX, scene); });
    ++m_sampleCount;

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    m_totalMs += ms;
    if (m_sampleCount % 10 == 0 || m_sampleCount == 1)
        m_window.SetTitle(std::format("clauderender [pt] - {} spp - {:.1f} ms/spp", m_sampleCount,
                                      m_totalMs / m_sampleCount));
}
