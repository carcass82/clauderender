#include "CudaPathTracer.h"

#include "ShadeKernel.h"

#include <cr/Log.h>

#include <chrono>
#include <format>

bool CudaCheck(cudaError_t result, const char* expr)
{
	if (result == cudaSuccess)
	{
		return true;
	}
	cr::LogError("CUDA: {} failed: {} ({})",
	             expr,
	             cudaGetErrorName(result),
	             cudaGetErrorString(result));
	return false;
}

CudaPathTracer::CudaPathTracer(cr::IWindow& window, cr::CpuFramebuffer& framebuffer)
	: m_window(window)
	, m_framebuffer(framebuffer)
{
}

void CudaPathTracer::SetScene(const cr::Scene& scene)
{
	m_scene.Build(scene);
	m_view = {}; // restart accumulation

	// Same arrays as the CPU view (PtScene::HostView), in device memory.
	m_sceneReady = false;
	const cr::PtSceneView host = m_scene.HostView();
	std::vector<cr::PtTexture> textures = m_scene.textures;
	m_texels.clear();
	m_texels.resize(textures.size());
	for (size_t i = 0; i < textures.size(); ++i)
	{
		const cr::PtTexture& t = textures[i];
		if (!m_texels[i].Upload(t.rgba, size_t(t.width) * t.height * 4))
		{
			return;
		}
		textures[i].rgba = m_texels[i].Data();
	}
	if (!m_nodes.Upload(m_scene.bvh.Nodes()) || !m_bvhTriangles.Upload(m_scene.bvh.Triangles())
	    || !m_triangles.Upload(m_scene.triangles) || !m_materials.Upload(m_scene.materials)
	    || !m_textures.Upload(textures) || !m_srgbToLinear.Upload(m_scene.srgbToLinear)
	    || !m_environment.Upload(scene.environment.texels)
	    || !m_environmentCdf.Upload(m_scene.environmentCdf))
	{
		return;
	}

	m_deviceView = host;
	m_deviceView.bvh = {m_nodes.Data(), m_bvhTriangles.Data(), uint32_t(m_nodes.Count())};
	m_deviceView.triangles = m_triangles.Data();
	m_deviceView.materials = m_materials.Data();
	m_deviceView.textures = m_textures.Data();
	m_deviceView.srgbToLinear = m_srgbToLinear.Data();
	m_deviceView.environment = scene.environment.IsValid() ? m_environment.Data() : nullptr;
	m_deviceView.environmentCdf = host.environmentCdf ? m_environmentCdf.Data() : nullptr;
	m_sceneReady = true;
}

void CudaPathTracer::Render(const cr::Camera& camera)
{
	glm::ivec2 size = m_window.GetFramebufferSize();
	if (!m_sceneReady || size.x <= 0 || size.y <= 0)
	{
		return;
	}

	cr::PtView view;
	view.position = camera.position;
	camera.RayBasis(view.forward, view.right, view.up);
	view.width = size.x;
	view.height = size.y;
	const size_t pixelCount = size_t(size.x) * size.y;
	if (!(view == m_view))
	{ // camera moved or window resized: restart accumulation
		m_view = view;
		if (!m_accum.Allocate(pixelCount) || !m_pixels.Allocate(pixelCount)
		    || !CUDA_CHECK(cudaMemset(m_accum.Data(), 0, pixelCount * sizeof(glm::vec3))))
		{
			m_view = {};
			return;
		}
		m_framebuffer.width = size.x;
		m_framebuffer.height = size.y;
		m_framebuffer.pixels.assign(pixelCount, 0xff000000u);
		m_sampleCount = 0;
		m_totalMs = 0.0;
	}

	auto start = std::chrono::steady_clock::now();
	const std::vector<cr::Light>& lights = m_scene.scene->lights;
	if (!m_lights.Upload(lights))
	{
		return;
	}
	m_deviceView.lights = m_lights.Data();
	m_deviceView.exposure = m_scene.scene->exposure;
	m_deviceView.lightCount = uint32_t(lights.size());

	if (!CUDA_CHECK(
			LaunchShadeKernel(m_deviceView, m_view, m_sampleCount, m_accum.Data(), m_pixels.Data()))
	    || !CUDA_CHECK(cudaMemcpy(m_framebuffer.pixels.data(),
	                              m_pixels.Data(),
	                              pixelCount * sizeof(uint32_t),
	                              cudaMemcpyDeviceToHost)))
	{
		return;
	}
	++m_sampleCount;

	double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
	                .count();
	m_totalMs += ms;
}

std::string CudaPathTracer::Status() const
{
	if (m_sampleCount == 0)
	{
		return {};
	}
	return std::format("{} spp - {:.2f} ms/spp", m_sampleCount, m_totalMs / m_sampleCount);
}
