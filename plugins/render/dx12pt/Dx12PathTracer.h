#pragma once

#include <cr/PtScene.h>
#include <cr/Renderer.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/Types.h>
#include <cr/Window.h>
#include <cr/base/Containers.h>
#include <cr/base/String.h>

#include <d3d12.h>
#include <wrl/client.h>

// What the renderer needs from the device (owned by Dx12PtDevice, which outlives the renderer).
struct Dx12PtContext
{
	Microsoft::WRL::ComPtr<ID3D12Device5> Device;
	Microsoft::WRL::ComPtr<ID3D12CommandQueue> Queue;
};

// Path tracer on DXR: the integrator is shaders/hlsl/pathtrace.hlsl, a port of shaders/glsl/pathtrace.rgen
// and cr/PathTracing.h. Progressive like `swpt`, `cudapt` and `vkpt`: one sample per pixel per Render().
class Dx12PathTracer final : public cr::IRenderer
{
public:
	Dx12PathTracer(const Dx12PtContext& inContext, cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer);
	~Dx12PathTracer() override;
	Dx12PathTracer(const Dx12PathTracer&) = delete;
	Dx12PathTracer& operator=(const Dx12PathTracer&) = delete;

	bool Init() override;
	void SetScene(const cr::Scene& inScene) override;
	void Render(const cr::Camera& inCamera) override;
	cr::String Status() const override;
	bool ReadRadiance(cr::Array<f32>& outRgb, i32& outWidth, i32& outHeight) override;

private:
	template<typename T>
	using ComPtr = Microsoft::WRL::ComPtr<T>;

	// Read-only buffers, in shader register order (t1...); the acceleration structure is t0.
	static constexpr u32 kTRIANGLES = 0;
	static constexpr u32 kEDGES = 1;
	static constexpr u32 kMATERIALS = 2;
	static constexpr u32 kLIGHTS = 3;
	static constexpr u32 kIMAGES = 4;
	static constexpr u32 kTEXELS = 5;
	static constexpr u32 kSRGB = 6;
	static constexpr u32 kENVIRONMENT = 7;
	static constexpr u32 kENVIRONMENT_CDF = 8;
	static constexpr u32 kDFG = 9;
	static constexpr u32 kSLOT_COUNT = 10;
	enum class Heap
	{
		eDEFAULT,
		eUPLOAD,
		eREADBACK
	};

	bool CreateBuffer(ComPtr<ID3D12Resource>& outBuffer,
	                  UINT64 inSize,
	                  Heap inHeap,
	                  D3D12_RESOURCE_FLAGS inFlags = D3D12_RESOURCE_FLAG_NONE,
	                  D3D12_RESOURCE_STATES inState = D3D12_RESOURCE_STATE_COMMON);
	// Default-heap buffer holding `data`, left in the shader-read state.
	bool UploadBuffer(ComPtr<ID3D12Resource>& outBuffer, const void* inData, UINT64 inSize);
	template<typename Record>
	bool Submit(Record&& inRecord); // records, executes and waits
	bool BuildAccel(ComPtr<ID3D12Resource>& outAccel, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inInputs);
	bool CreatePipeline();
	void CreateTimer();
	void ReadTimer();

	const Dx12PtContext& Context;
	cr::IWindow& Window;
	cr::CpuFramebuffer& Framebuffer;

	ComPtr<ID3D12CommandAllocator> Allocator;
	ComPtr<ID3D12GraphicsCommandList4> Commands;
	ComPtr<ID3D12Fence> Fence;
	HANDLE Event = nullptr;
	UINT64 FenceValue = 0;
	ComPtr<ID3D12RootSignature> RootSignature;
	ComPtr<ID3D12StateObject> Pipeline;
	ComPtr<ID3D12Resource> ShaderTable;
	ComPtr<ID3D12QueryHeap> TimerHeap; // two timestamps around the dispatch; null: no GPU time
	ComPtr<ID3D12Resource> TimerReadback;
	UINT64 TimerFrequency = 0;

	cr::PtScene Scene;
	cr::StaticArray<ComPtr<ID3D12Resource>, kSLOT_COUNT> Buffers;
	ComPtr<ID3D12Resource> Accum, Pixels, Readback; // accumulation, packed output, host copy
	ComPtr<ID3D12Resource> Blas, Tlas;
	UINT64 LightCapacity = 0;
	bool SceneReady = false;

	cr::PtView View;
	u32 SampleCount = 0;
	f64 TotalMs = 0.0;
	u32 LastSamples = 0; // samples of the last dispatch and its GPU time: the next one is sized from them (cr::PtChooseSamples)
	f32 LastGpuMs = 0.0f;
};
