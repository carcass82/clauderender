#pragma once

#include <cr/PtScene.h>
#include <cr/Renderer.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/Types.h>
#include <cr/Window.h>
#include <cr/base/Containers.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>

#include <cuda_runtime.h>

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
		: DevicePtr(cr::Exchange(inO.DevicePtr, nullptr))
		, Length(cr::Exchange(inO.Length, 0))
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
		       && (inCount == 0 || CUDA_CHECK(cudaMemcpy(DevicePtr, inData, inCount * sizeof(T), cudaMemcpyHostToDevice)));
	}
	bool Upload(const cr::Array<T>& inV) { return Upload(inV.data(), inV.size()); }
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
// (cr::PtScene), same per-pixel code, one CUDA thread per pixel. Progressive like the CPU `swpt`.
class CudaPathTracer final : public cr::IRenderer
{
public:
	CudaPathTracer(cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer);
	~CudaPathTracer() override;

	bool Init() override;
	void SetScene(const cr::Scene& inScene) override;
	void Render(const cr::Camera& inCamera) override;
	cr::String Status() const override;
	bool ReadRadiance(cr::Array<f32>& outRgb, i32& outWidth, i32& outHeight) override;

private:
	cr::IWindow& Window;
	cr::CpuFramebuffer& Framebuffer;

	cr::PtScene Scene; // host copy, uploaded below
	DeviceArray<cr::BvhNode> Nodes;
	DeviceArray<cr::BvhTriangle> BvhTriangles;
	DeviceArray<cr::PtTriangle> Triangles;
	DeviceArray<cr::PtMaterial> Materials;
	DeviceArray<cr::Light> Lights; // re-uploaded when the scene's lights differ from LightsHost
	cr::Array<cr::Light> LightsHost;
	cr::Array<DeviceArray<u8>> Texels;
	DeviceArray<cr::PtTexture> Textures;
	DeviceArray<f32> SrgbToLinear;
	DeviceArray<cr::Float2> Dfg;
	DeviceArray<cr::Float3> Environment;
	DeviceArray<f32> EnvironmentCdf;
	cr::PtSceneView DeviceView;
	bool SceneReady = false;

	cr::PtView View;
	DeviceArray<cr::Float3> Accum;
	DeviceArray<u32> Pixels;
	u32 SampleCount = 0;
	f64 TotalMs = 0.0;
	u32 LastSamples = 0; // samples of the last launch and its GPU time: the next one is sized from them (cr::PtChooseSamples)
	f32 LastGpuMs = 0.0f;
	cudaEvent_t TimerBegin = nullptr; // around the shading kernel
	cudaEvent_t TimerEnd = nullptr;
};
