#include "PathTracer.h"

#include <cr/Log.h>
#include <cr/Types.h>

#include <algorithm>
#include <chrono>
#include <format>

PathTracer::PathTracer(cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer)
	: Window(inWindow)
	, Framebuffer(inFramebuffer)
{
	cr::LogInfo("Path tracer: {} threads, {}x{} tiles", Pool.Size(), kTILE_SIZE, kTILE_SIZE);
}

void PathTracer::SetScene(const cr::Scene& inScene)
{
	Scene.Build(inScene);
	View = {}; // restart accumulation
}

void PathTracer::RenderTile(int inTileIndex, int inTilesX, const cr::PtSceneView& inScene)
{
	const int x0 = (inTileIndex % inTilesX) * kTILE_SIZE, y0 = (inTileIndex / inTilesX) * kTILE_SIZE;
	const int x1 = std::min(x0 + kTILE_SIZE, View.Width), y1 = std::min(y0 + kTILE_SIZE, View.Height);
	for (int y = y0; y < y1; ++y)
	{
		for (int x = x0; x < x1; ++x)
		{
			const usize pixel = usize(y) * View.Width + x;
			Framebuffer.Pixels[pixel] = cr::PtShadePixel(inScene, View, x, y, SampleCount, Accum[pixel]);
		}
	}
}

void PathTracer::Render(const cr::Camera& inCamera)
{
	glm::ivec2 size = Window.GetFramebufferSize();
	if (!Scene.Source || size.x <= 0 || size.y <= 0)
	{
		return;
	}

	cr::PtView view;
	view.Position = inCamera.Position;
	inCamera.RayBasis(view.Forward, view.Right, view.Up);
	view.Width = size.x;
	view.Height = size.y;
	if (!(view == View))
	{ // camera moved or window resized: restart accumulation
		View = view;
		Accum.assign(usize(size.x) * size.y, glm::vec3(0.0f));
		Framebuffer.Width = size.x;
		Framebuffer.Height = size.y;
		Framebuffer.Pixels.assign(Accum.size(), 0xff000000u);
		SampleCount = 0;
		TotalMs = 0.0;
	}

	auto start = std::chrono::steady_clock::now();
	const cr::PtSceneView scene = Scene.HostView();
	const int tilesX = (size.x + kTILE_SIZE - 1) / kTILE_SIZE;
	const int tilesY = (size.y + kTILE_SIZE - 1) / kTILE_SIZE;
	Pool.ParallelFor(tilesX * tilesY, [&](int inTile) { RenderTile(inTile, tilesX, scene); });
	++SampleCount;

	double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	TotalMs += ms;
}

std::string PathTracer::Status() const
{
	if (SampleCount == 0)
	{
		return {};
	}
	return std::format("{} spp - {:.1f} ms/spp", SampleCount, TotalMs / SampleCount);
}
