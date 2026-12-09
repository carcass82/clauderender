#include "CudaPathTracer.h"

#include "ShadeKernel.h"

#include <cr/Log.h>
#include <cr/Types.h>
#include <cr/base/Containers.h>
#include <cr/base/MathTypes.h>
#include <cr/base/String.h>
#include <cr/base/Time.h>

bool CudaCheck(cudaError_t inResult, const char* inExpr)
{
	if (inResult == cudaSuccess)
	{
		return true;
	}
	cr::LogError("CUDA: {} failed: {} ({})", inExpr, cudaGetErrorName(inResult), cudaGetErrorString(inResult));
	return false;
}

CudaPathTracer::CudaPathTracer(cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer)
	: Window(inWindow)
	, Framebuffer(inFramebuffer)
{
}

CudaPathTracer::~CudaPathTracer()
{
	if (TimerBegin)
	{
		cudaEventDestroy(TimerBegin);
	}
	if (TimerEnd)
	{
		cudaEventDestroy(TimerEnd);
	}
}

bool CudaPathTracer::Init()
{
	// Without the events there is simply no GPU time.
	CUDA_CHECK(cudaEventCreate(&TimerBegin));
	CUDA_CHECK(cudaEventCreate(&TimerEnd));
	return true;
}

void CudaPathTracer::SetScene(const cr::Scene& inScene)
{
	Scene.Build(inScene);
	View = {}; // restart accumulation

	// Same arrays as the CPU view (PtScene::HostView), in device memory.
	SceneReady = false;
	const cr::PtSceneView host = Scene.HostView();
	cr::Array<cr::PtTexture> textures = Scene.Textures;
	Texels.clear();
	Texels.resize(textures.size());
	for (usize i = 0; i < textures.size(); ++i)
	{
		const cr::PtTexture& t = textures[i];
		if (!Texels[i].Upload(t.Rgba, usize(t.Width) * t.Height * 4))
		{
			return;
		}
		textures[i].Rgba = Texels[i].Data();
	}
	if (!Nodes.Upload(Scene.Bvh.Nodes()) || !BvhTriangles.Upload(Scene.Bvh.Triangles()) || !Triangles.Upload(Scene.Triangles)
	    || !Materials.Upload(Scene.Materials) || !Textures.Upload(textures) || !SrgbToLinear.Upload(Scene.SrgbToLinear) || !Dfg.Upload(Scene.Dfg)
	    || !Environment.Upload(inScene.Sky.Texels) || !EnvironmentCdf.Upload(Scene.EnvironmentCdf))
	{
		return;
	}

	DeviceView = host;
	DeviceView.Bvh = {Nodes.Data(), BvhTriangles.Data(), u32(Nodes.Count())};
	DeviceView.Triangles = Triangles.Data();
	DeviceView.Materials = Materials.Data();
	DeviceView.Textures = Textures.Data();
	DeviceView.SrgbToLinear = SrgbToLinear.Data();
	DeviceView.Dfg = Dfg.Data();
	DeviceView.Environment = inScene.Sky.IsValid() ? Environment.Data() : nullptr;
	DeviceView.EnvironmentCdf = host.EnvironmentCdf ? EnvironmentCdf.Data() : nullptr;
	SceneReady = true;
}

void CudaPathTracer::Render(const cr::Camera& inCamera)
{
	cr::Int2 size = Window.GetFramebufferSize();
	if (!SceneReady || size.x <= 0 || size.y <= 0)
	{
		return;
	}

	cr::PtView view;
	view.Position = inCamera.Position;
	inCamera.RayBasis(view.Forward, view.Right, view.Up);
	view.Width = size.x;
	view.Height = size.y;
	view.DebugMode = i32(Scene.Source->DebugMode);
	const usize pixelCount = usize(size.x) * size.y;
	if (!(view == View))
	{ // camera moved, window resized or debug view changed: restart accumulation
		// The buffers depend on the size only (cudaFree synchronises the device): a camera move just starts counting samples again,
		// the kernel ignores the old sums with sample index 0.
		const bool resized = Accum.Count() != pixelCount || View.Width != view.Width || View.Height != view.Height;
		View = view;
		if (resized)
		{
			if (!Accum.Allocate(pixelCount) || !Pixels.Allocate(pixelCount))
			{
				View = {};
				return;
			}
			Framebuffer.Width = size.x;
			Framebuffer.Height = size.y;
			Framebuffer.Pixels.assign(pixelCount, 0xff000000u);
		}
		SampleCount = 0;
		TotalMs = 0.0;
		LastSamples = 0;
	}

	auto start = cr::Now();
	const cr::Array<cr::Light>& lights = Scene.Source->Lights;
	if (lights.size() != LightsHost.size()
	    || (!lights.empty() && cr::MemCompare(lights.data(), LightsHost.data(), lights.size() * sizeof(cr::Light)) != 0))
	{
		if (!Lights.Upload(lights))
		{
			return;
		}
		LightsHost = lights;
	}
	DeviceView.Lights = Lights.Data();
	DeviceView.Exposure = Scene.Source->Exposure;
	DeviceView.InvGamma = 1.0f / Scene.Source->Gamma;
	DeviceView.ToneMapper = i32(Scene.Source->ToneMapping);
	DeviceView.LightCount = u32(lights.size());

	if (TimerBegin && TimerEnd)
	{
		cudaEventRecord(TimerBegin);
	}
	// Debug views hold one value, not a sum: one "sample".
	const u32 samples = View.DebugMode != 0 ? 1 : cr::PtChooseSamples(Scene.Source->SamplesPerFrame, SampleCount == 0, LastGpuMs, LastSamples);
	const bool launched = CUDA_CHECK(LaunchShadeKernel(DeviceView, View, SampleCount, samples, Accum.Data(), Pixels.Data()));
	if (TimerBegin && TimerEnd)
	{
		cudaEventRecord(TimerEnd);
	}
	if (!launched || !CUDA_CHECK(cudaMemcpy(Framebuffer.Pixels.data(), Pixels.Data(), pixelCount * sizeof(u32), cudaMemcpyDeviceToHost)))
	{
		return;
	}
	f32 gpuMs = 0.0f; // the copy waited for the kernel, so both events have happened
	if (TimerBegin && TimerEnd && cudaEventElapsedTime(&gpuMs, TimerBegin, TimerEnd) == cudaSuccess)
	{
		Framebuffer.GpuMs = gpuMs;
	}
	SampleCount += samples;
	LastSamples = samples;
	LastGpuMs = Framebuffer.GpuMs > 0.0f ? Framebuffer.GpuMs : f32(cr::ElapsedMs(start)); // no GPU timer: the CPU time of the frame

	f64 ms = cr::ElapsedMs(start);
	TotalMs += ms;
}

bool CudaPathTracer::ReadRadiance(cr::Array<f32>& outRgb, i32& outWidth, i32& outHeight)
{
	const usize pixelCount = Accum.Count();
	if (SampleCount == 0 || View.DebugMode != 0 || pixelCount == 0) // a debug view holds a value, not a sum
	{
		return false;
	}
	cr::Array<cr::Float3> sums(pixelCount);
	if (!CUDA_CHECK(cudaMemcpy(sums.data(), Accum.Data(), pixelCount * sizeof(cr::Float3), cudaMemcpyDeviceToHost)))
	{
		return false;
	}
	outWidth = View.Width;
	outHeight = View.Height;
	outRgb.resize(pixelCount * 3);
	const f32 scale = 1.0f / f32(SampleCount);
	for (usize i = 0; i < pixelCount; ++i)
	{
		outRgb[i * 3 + 0] = sums[i].x * scale;
		outRgb[i * 3 + 1] = sums[i].y * scale;
		outRgb[i * 3 + 2] = sums[i].z * scale;
	}
	return true;
}

cr::String CudaPathTracer::Status() const
{
	if (SampleCount == 0)
	{
		return {};
	}
	return cr::FormatString("{} spp - {:.2f} ms/spp", SampleCount, TotalMs / SampleCount);
}
