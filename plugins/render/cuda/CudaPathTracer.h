#pragma once

#include <cr/PtScene.h>
#include <cr/Renderer.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/Types.h>
#include <cr/Window.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <utility>
#include <vector>

// Logs failing CUDA calls with the expression text. Returns true on success.
#define CUDA_CHECK(expr) CudaCheck((expr), #expr)
bool CudaCheck(cudaError_t inResult, const char* inExpr);

// Device copy of a host array (freed on destruction or on the next Upload).
template<typename T>
class DeviceArray
{
public:
	DeviceArray() = default;
	DeviceArray(const DeviceArray&) = delete;
	DeviceArray& operator=(const DeviceArray&) = delete;
	DeviceArray(DeviceArray&& inO) noexcept
		: DevicePtr(std::exchange(inO.DevicePtr, nullptr))
		, Length(std::exchange(inO.Length, 0))
	{
	}
	~DeviceArray() { Free(); }

	bool Allocate(usize inCount)
	{
		Free();
		Length = inCount;
		return inCount == 0 || CUDA_CHECK(cudaMalloc(&DevicePtr, inCount * sizeof(T)));
	}
	bool Upload(const T* inData, usize inCount)
	{
		// Same size: reuse the allocation (cudaFree syncs the whole device).
		return (inCount == Length || Allocate(inCount))
		       && (inCount == 0
		           || CUDA_CHECK(cudaMemcpy(DevicePtr, inData, inCount * sizeof(T), cudaMemcpyHostToDevice)));
	}
	bool Upload(const std::vector<T>& inV) { return Upload(inV.data(), inV.size()); }
	void Free()
	{
		if (DevicePtr)
		{
			cudaFree(DevicePtr);
		}
		DevicePtr = nullptr;
		Length = 0;
	}
	T* Data() const { return DevicePtr; }
	usize Count() const { return Length; }

private:
	T* DevicePtr = nullptr;
	usize Length = 0;
};

// GPU driver of the shared path tracing integrator (cr/PathTracing.h): same scene preparation
// (cr::PtScene), same per-pixel code, one CUDA thread per pixel. Progressive like the CPU `pt`.
class CudaPathTracer final : public cr::IRenderer
{
public:
	CudaPathTracer(cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer);

	bool Init() override { return true; }
	void SetScene(const cr::Scene& inScene) override;
	void Render(const cr::Camera& inCamera) override;
	std::string Status() const override;

private:
	cr::IWindow& Window;
	cr::CpuFramebuffer& Framebuffer;

	cr::PtScene Scene; // host copy, uploaded below
	DeviceArray<cr::BvhNode> Nodes;
	DeviceArray<cr::BvhTriangle> BvhTriangles;
	DeviceArray<cr::PtTriangle> Triangles;
	DeviceArray<cr::PtMaterial> Materials;
	DeviceArray<cr::Light> Lights; // re-uploaded every frame: lights may change
	std::vector<DeviceArray<u8>> Texels;
	DeviceArray<cr::PtTexture> Textures;
	DeviceArray<float> SrgbToLinear;
	DeviceArray<glm::vec3> Environment;
	DeviceArray<float> EnvironmentCdf;
	cr::PtSceneView DeviceView;
	bool SceneReady = false;

	cr::PtView View;
	DeviceArray<glm::vec3> Accum;
	DeviceArray<u32> Pixels;
	u32 SampleCount = 0;
	double TotalMs = 0.0;
};
