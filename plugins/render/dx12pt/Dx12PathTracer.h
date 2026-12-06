#pragma once

#include <cr/PtScene.h>
#include <cr/Renderer.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/Window.h>

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>

// What the renderer needs from the device (owned by Dx12PtDevice, which outlives the renderer).
struct Dx12PtContext
{
	Microsoft::WRL::ComPtr<ID3D12Device5> device;
	Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
};

// Path tracer on DXR: the integrator is shaders/hlsl/pathtrace.hlsl, a port of shaders/glsl/pathtrace.rgen
// and cr/PathTracing.h. Progressive like `pt`, `cuda` and `vkpt`: one sample per pixel per Render().
class Dx12PathTracer final : public cr::IRenderer
{
public:
	Dx12PathTracer(const Dx12PtContext& context,
	               cr::IWindow& window,
	               cr::CpuFramebuffer& framebuffer);
	~Dx12PathTracer() override;
	Dx12PathTracer(const Dx12PathTracer&) = delete;
	Dx12PathTracer& operator=(const Dx12PathTracer&) = delete;

	bool Init() override;
	void SetScene(const cr::Scene& scene) override;
	void Render(const cr::Camera& camera) override;
	std::string Status() const override;

private:
	template<typename T>
	using ComPtr = Microsoft::WRL::ComPtr<T>;

	// Read-only buffers, in shader register order (t1...); the acceleration structure is t0.
	enum Slot
	{
		kTriangles,
		kEdges,
		kMaterials,
		kLights,
		kImages,
		kTexels,
		kSrgb,
		kEnvironment,
		kEnvironmentCdf,
		kSlotCount
	};
	enum class Heap
	{
		Default,
		Upload,
		Readback
	};

	bool CreateBuffer(ComPtr<ID3D12Resource>& out,
	                  UINT64 size,
	                  Heap heap,
	                  D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
	                  D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON);
	// Default-heap buffer holding `data`, left in the shader-read state.
	bool UploadBuffer(ComPtr<ID3D12Resource>& out, const void* data, UINT64 size);
	template<typename Record>
	bool Submit(Record&& record); // records, executes and waits
	bool BuildAccel(ComPtr<ID3D12Resource>& out,
	                const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs);
	bool CreatePipeline();

	const Dx12PtContext& m_context;
	cr::IWindow& m_window;
	cr::CpuFramebuffer& m_framebuffer;

	ComPtr<ID3D12CommandAllocator> m_allocator;
	ComPtr<ID3D12GraphicsCommandList4> m_commands;
	ComPtr<ID3D12Fence> m_fence;
	HANDLE m_event = nullptr;
	UINT64 m_fenceValue = 0;
	ComPtr<ID3D12RootSignature> m_rootSignature;
	ComPtr<ID3D12StateObject> m_pipeline;
	ComPtr<ID3D12Resource> m_shaderTable;

	cr::PtScene m_scene;
	std::array<ComPtr<ID3D12Resource>, kSlotCount> m_buffers;
	ComPtr<ID3D12Resource> m_accum, m_pixels, m_readback; // accumulation, packed output, host copy
	ComPtr<ID3D12Resource> m_blas, m_tlas;
	UINT64 m_lightCapacity = 0;
	bool m_sceneReady = false;

	cr::PtView m_view;
	uint32_t m_sampleCount = 0;
	double m_totalMs = 0.0;
};
