#include "CudaPathTracer.h"

#include "ShadeKernel.h"

#include <cr/Log.h>
#include <cr/Types.h>

#include <chrono>
#include <format>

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

void CudaPathTracer::SetScene(const cr::Scene& inScene)
{
	Scene.Build(inScene);
	View = {}; // restart accumulation

	// Same arrays as the CPU view (PtScene::HostView), in device memory.
	SceneReady = false;
	const cr::PtSceneView host = Scene.HostView();
	std::vector<cr::PtTexture> textures = Scene.Textures;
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
	if (!Nodes.Upload(Scene.Bvh.Nodes()) || !BvhTriangles.Upload(Scene.Bvh.Triangles())
	    || !Triangles.Upload(Scene.Triangles) || !Materials.Upload(Scene.Materials) || !Textures.Upload(textures)
	    || !SrgbToLinear.Upload(Scene.SrgbToLinear) || !Environment.Upload(inScene.Environment.Texels)
	    || !EnvironmentCdf.Upload(Scene.EnvironmentCdf))
	{
		return;
	}

	DeviceView = host;
	DeviceView.Bvh = {Nodes.Data(), BvhTriangles.Data(), u32(Nodes.Count())};
	DeviceView.Triangles = Triangles.Data();
	DeviceView.Materials = Materials.Data();
	DeviceView.Textures = Textures.Data();
	DeviceView.SrgbToLinear = SrgbToLinear.Data();
	DeviceView.Environment = inScene.Environment.IsValid() ? Environment.Data() : nullptr;
	DeviceView.EnvironmentCdf = host.EnvironmentCdf ? EnvironmentCdf.Data() : nullptr;
	SceneReady = true;
}

void CudaPathTracer::Render(const cr::Camera& inCamera)
{
	glm::ivec2 size = Window.GetFramebufferSize();
	if (!SceneReady || size.x <= 0 || size.y <= 0)
	{
		return;
	}

	cr::PtView view;
	view.Position = inCamera.Position;
	inCamera.RayBasis(view.Forward, view.Right, view.Up);
	view.Width = size.x;
	view.Height = size.y;
	const usize pixelCount = usize(size.x) * size.y;
	if (!(view == View))
	{ // camera moved or window resized: restart accumulation
		View = view;
		if (!Accum.Allocate(pixelCount) || !Pixels.Allocate(pixelCount)
		    || !CUDA_CHECK(cudaMemset(Accum.Data(), 0, pixelCount * sizeof(glm::vec3))))
		{
			View = {};
			return;
		}
		Framebuffer.Width = size.x;
		Framebuffer.Height = size.y;
		Framebuffer.Pixels.assign(pixelCount, 0xff000000u);
		SampleCount = 0;
		TotalMs = 0.0;
	}

	auto start = std::chrono::steady_clock::now();
	const std::vector<cr::Light>& lights = Scene.Source->Lights;
	if (!Lights.Upload(lights))
	{
		return;
	}
	DeviceView.Lights = Lights.Data();
	DeviceView.Exposure = Scene.Source->Exposure;
	DeviceView.LightCount = u32(lights.size());

	if (!CUDA_CHECK(LaunchShadeKernel(DeviceView, View, SampleCount, Accum.Data(), Pixels.Data()))
	    || !CUDA_CHECK(
			cudaMemcpy(Framebuffer.Pixels.data(), Pixels.Data(), pixelCount * sizeof(u32), cudaMemcpyDeviceToHost)))
	{
		return;
	}
	++SampleCount;

	double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	TotalMs += ms;
}

std::string CudaPathTracer::Status() const
{
	if (SampleCount == 0)
	{
		return {};
	}
	return std::format("{} spp - {:.2f} ms/spp", SampleCount, TotalMs / SampleCount);
}
