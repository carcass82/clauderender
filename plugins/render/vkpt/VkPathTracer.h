#pragma once

#include "VulkanCommon.h"
#include "VulkanTimer.h"

#include <cr/PtScene.h>
#include <cr/Renderer.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/Types.h>
#include <cr/Window.h>
#include <cr/base/Containers.h>
#include <cr/base/String.h>

// What the renderer needs from the device (owned by VkPtDevice, which outlives the renderer).
struct VkPtContext
{
	VkPhysicalDevice PhysicalDevice = VK_NULL_HANDLE;
	VkDevice Device = VK_NULL_HANDLE;
	VkQueue Queue = VK_NULL_HANDLE;
	u32 QueueFamily = 0;
	VmaAllocator Allocator = VK_NULL_HANDLE;
};

struct VkPtBuffer
{
	VkBuffer Buffer = VK_NULL_HANDLE;
	VmaAllocation Allocation = VK_NULL_HANDLE;
	void* Mapped = nullptr; // host-visible buffers only
	VkDeviceSize Size = 0;
	VkDeviceAddress Address = 0;
};

struct VkPtAccel
{
	VkAccelerationStructureKHR Handle = VK_NULL_HANDLE;
	VkPtBuffer Storage;
};

// Path tracer on VK_KHR_ray_tracing_pipeline: the integrator is shaders/glsl/pathtrace.rgen, a port of
// cr/PathTracing.h. Progressive like `swpt` and `cudapt`: one sample per pixel per Render().
class VkPathTracer final : public cr::IRenderer
{
public:
	VkPathTracer(const VkPtContext& inContext, cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer);
	~VkPathTracer() override;
	VkPathTracer(const VkPathTracer&) = delete;
	VkPathTracer& operator=(const VkPathTracer&) = delete;

	bool Init() override;
	void SetScene(const cr::Scene& inScene) override;
	void Render(const cr::Camera& inCamera) override;
	cr::String Status() const override;
	bool ReadRadiance(cr::Array<f32>& outRgb, i32& outWidth, i32& outHeight) override;

private:
	// Storage buffers, in shader binding order (binding 0 is the acceleration structure).
	static constexpr u32 kTRIANGLES = 0;
	static constexpr u32 kEDGES = 1;
	static constexpr u32 kMATERIALS = 2;
	static constexpr u32 kLIGHTS = 3;
	static constexpr u32 kTEXTURES = 4;
	static constexpr u32 kTEXELS = 5;
	static constexpr u32 kSRGB = 6;
	static constexpr u32 kACCUM = 7;
	static constexpr u32 kPIXELS = 8;
	static constexpr u32 kENVIRONMENT = 9;
	static constexpr u32 kENVIRONMENT_CDF = 10;
	static constexpr u32 kDFG = 11;
	static constexpr u32 kSLOT_COUNT = 12;
	enum class Memory
	{
		eDEVICE,
		eUPLOAD,
		eREADBACK
	};

	bool CreateBuffer(VkPtBuffer& outBuffer, VkDeviceSize inSize, VkBufferUsageFlags inUsage, Memory inMemory, VkDeviceSize inAlignment = 0);
	void DestroyBuffer(VkPtBuffer& inoutBuffer);
	bool UploadBuffer(VkPtBuffer& outBuffer, const void* inData, VkDeviceSize inSize, VkBufferUsageFlags inUsage);
	template<typename Record>
	bool Submit(Record&& inRecord); // records, submits and waits
	bool BuildAccel(VkPtAccel& outAccel,
	                VkAccelerationStructureTypeKHR inType,
	                const VkAccelerationStructureGeometryKHR& inGeometry,
	                u32 inPrimitiveCount);
	void DestroyAccel(VkPtAccel& inoutAccel);
	void WriteBufferDescriptor(u32 inSlot);

	const VkPtContext& Context;
	cr::IWindow& Window;
	cr::CpuFramebuffer& Framebuffer;

	VkCommandPool CommandPool = VK_NULL_HANDLE;
	VkCommandBuffer Commands = VK_NULL_HANDLE;
	VkFence Fence = VK_NULL_HANDLE;
	VulkanTimer Timer;
	VkDescriptorSetLayout SetLayout = VK_NULL_HANDLE;
	VkPipelineLayout PipelineLayout = VK_NULL_HANDLE;
	VkPipeline Pipeline = VK_NULL_HANDLE;
	VkDescriptorPool DescriptorPool = VK_NULL_HANDLE;
	VkDescriptorSet Set = VK_NULL_HANDLE;
	VkPtBuffer ShaderTable;
	VkStridedDeviceAddressRegionKHR RaygenRegion{}, MissRegion{}, HitRegion{}, CallableRegion{};
	u32 ScratchAlignment = 1;

	cr::PtScene Scene;
	cr::StaticArray<VkPtBuffer, kSLOT_COUNT> Buffers;
	VkPtBuffer Readback;
	VkPtBuffer AccumReadback; // the accumulation buffer for ReadRadiance(), created on first use
	VkPtAccel Blas, Tlas;
	bool SceneReady = false;

	cr::PtView View;
	u32 SampleCount = 0;
	f64 TotalMs = 0.0;
	u32 LastSamples = 0; // samples of the last dispatch and its GPU time: the next one is sized from them (cr::PtChooseSamples)
	f32 LastGpuMs = 0.0f;
};
