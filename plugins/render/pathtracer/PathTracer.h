#pragma once

#include <cr/PtScene.h>
#include <cr/Renderer.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/ThreadPool.h>
#include <cr/Types.h>
#include <cr/Window.h>

#include <glm/vec3.hpp>

#include <cstdint>
#include <vector>

// CPU driver of the shared path tracing integrator (cr/PathTracing.h):
//  - one sample per pixel per Render() call, accumulated while the camera does not move;
//  - image split in 16x16 tiles processed by a thread pool (cache-friendly: a tile's rays are coherent).
class PathTracer final : public cr::IRenderer
{
public:
	PathTracer(cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer);

	bool Init() override { return true; }
	void SetScene(const cr::Scene& inScene) override;
	void Render(const cr::Camera& inCamera) override;
	std::string Status() const override;

private:
	static constexpr int kTILE_SIZE = 16;

	void RenderTile(int inTileIndex, int inTilesX, const cr::PtSceneView& inScene);

	cr::IWindow& Window;
	cr::CpuFramebuffer& Framebuffer;
	cr::ThreadPool Pool;

	cr::PtScene Scene;
	cr::PtView View;
	std::vector<glm::vec3> Accum; // sum of radiance samples per pixel
	u32 SampleCount = 0;
	double TotalMs = 0.0;
};
