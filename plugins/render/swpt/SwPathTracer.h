#pragma once

#include <cr/PtScene.h>
#include <cr/Renderer.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/ThreadPool.h>
#include <cr/Types.h>
#include <cr/Window.h>
#include <cr/base/Containers.h>
#include <cr/base/MathTypes.h>
#include <cr/base/String.h>

// CPU driver of the shared path tracing integrator (cr/PathTracing.h):
//  - one sample per pixel per Render() call, accumulated while the camera does not move;
//  - image split in 16x16 tiles processed by a thread pool (cache-friendly: a tile's rays are coherent).
class SwPathTracer final : public cr::IRenderer
{
public:
	SwPathTracer(cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer);

	bool Init() override { return true; }
	void SetScene(const cr::Scene& inScene) override;
	void Render(const cr::Camera& inCamera) override;
	cr::String Status() const override;
	bool ReadRadiance(cr::Array<f32>& outRgb, i32& outWidth, i32& outHeight) override;

private:
	static constexpr i32 kTILE_SIZE = 16;

	void RenderTile(i32 inTileIndex, i32 inTilesX, const cr::PtSceneView& inScene);

	cr::IWindow& Window;
	cr::CpuFramebuffer& Framebuffer;
	cr::ThreadPool Pool;

	cr::PtScene Scene;
	cr::PtView View;
	cr::Array<cr::Float3> Accum; // sum of radiance samples per pixel
	u32 SampleCount = 0;
	f64 TotalMs = 0.0;
};
