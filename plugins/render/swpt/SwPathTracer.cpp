#include "SwPathTracer.h"

#include <cr/Log.h>
#include <cr/Types.h>
#include <cr/base/Math.h>
#include <cr/base/MathTypes.h>
#include <cr/base/String.h>
#include <cr/base/Time.h>

SwPathTracer::SwPathTracer(cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer)
	: Window(inWindow)
	, Framebuffer(inFramebuffer)
{
	cr::LogInfo("Path tracer: {} threads, {}x{} tiles", Pool.Size(), kTILE_SIZE, kTILE_SIZE);
}

void SwPathTracer::SetScene(const cr::Scene& inScene)
{
	Scene.Build(inScene);
	View = {}; // restart accumulation
}

void SwPathTracer::RenderTile(i32 inTileIndex, i32 inTilesX, const cr::PtSceneView& inScene)
{
	const i32 x0 = (inTileIndex % inTilesX) * kTILE_SIZE, y0 = (inTileIndex / inTilesX) * kTILE_SIZE;
	const i32 x1 = cr::Min(x0 + kTILE_SIZE, View.Width), y1 = cr::Min(y0 + kTILE_SIZE, View.Height);
	for (i32 y = y0; y < y1; ++y)
	{
		for (i32 x = x0; x < x1; ++x)
		{
			const usize pixel = usize(y) * View.Width + x;
			Framebuffer.Pixels[pixel] = cr::PtShadePixel(inScene, View, x, y, SampleCount, Accum[pixel]);
		}
	}
}

void SwPathTracer::Render(const cr::Camera& inCamera)
{
	cr::Int2 size = Window.GetFramebufferSize();
	if (!Scene.Source || size.x <= 0 || size.y <= 0)
	{
		return;
	}

	cr::PtView view;
	view.Position = inCamera.Position;
	inCamera.RayBasis(view.Forward, view.Right, view.Up);
	view.Width = size.x;
	view.Height = size.y;
	view.DebugMode = i32(Scene.Source->DebugMode);
	if (!(view == View))
	{ // camera moved or window resized: restart accumulation
		View = view;
		Accum.assign(usize(size.x) * size.y, cr::Float3(0.0f));
		Framebuffer.Width = size.x;
		Framebuffer.Height = size.y;
		Framebuffer.Pixels.assign(Accum.size(), 0xff000000u);
		SampleCount = 0;
		TotalMs = 0.0;
	}

	auto start = cr::Now();
	const cr::PtSceneView scene = Scene.HostView();
	const i32 tilesX = (size.x + kTILE_SIZE - 1) / kTILE_SIZE;
	const i32 tilesY = (size.y + kTILE_SIZE - 1) / kTILE_SIZE;
	Pool.ParallelFor(tilesX * tilesY, [&](i32 inTile) { RenderTile(inTile, tilesX, scene); });
	++SampleCount;

	f64 ms = cr::ElapsedMs(start);
	TotalMs += ms;
}

bool SwPathTracer::ReadRadiance(cr::Array<f32>& outRgb, i32& outWidth, i32& outHeight)
{
	if (SampleCount == 0 || View.DebugMode != 0) // a debug view holds a value, not a sum
	{
		return false;
	}
	outWidth = View.Width;
	outHeight = View.Height;
	outRgb.resize(Accum.size() * 3);
	const f32 scale = 1.0f / f32(SampleCount);
	for (usize i = 0; i < Accum.size(); ++i)
	{
		outRgb[i * 3 + 0] = Accum[i].x * scale;
		outRgb[i * 3 + 1] = Accum[i].y * scale;
		outRgb[i * 3 + 2] = Accum[i].z * scale;
	}
	return true;
}

cr::String SwPathTracer::Status() const
{
	if (SampleCount == 0)
	{
		return {};
	}
	return cr::FormatString("{} spp - {:.1f} ms/spp", SampleCount, TotalMs / SampleCount);
}
