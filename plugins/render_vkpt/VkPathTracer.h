#pragma once

#include "VulkanCommon.h"

#include <cr/PtScene.h>
#include <cr/Renderer.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/Window.h>

#include <array>
#include <cstdint>

// What the renderer needs from the device (owned by VkPtDevice, which outlives the renderer).
struct VkPtContext
{
	VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	uint32_t queueFamily = 0;
	VmaAllocator allocator = VK_NULL_HANDLE;
};

struct VkPtBuffer
{
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr; // host-visible buffers only
	VkDeviceSize size = 0;
	VkDeviceAddress address = 0;
};

struct VkPtAccel
{
	VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
	VkPtBuffer storage;
};

// Path tracer on VK_KHR_ray_tracing_pipeline: the integrator is shaders/glsl/pathtrace.rgen, a port of
// cr/PathTracing.h. Progressive like `pt` and `cuda`: one sample per pixel per Render().
class VkPathTracer final : public cr::IRenderer
{
public:
	VkPathTracer(const VkPtContext& context, cr::IWindow& window, cr::CpuFramebuffer& framebuffer);
	~VkPathTracer() override;
	VkPathTracer(const VkPathTracer&) = delete;
	VkPathTracer& operator=(const VkPathTracer&) = delete;

	bool Init() override;
	void SetScene(const cr::Scene& scene) override;
	void Render(const cr::Camera& camera) override;
	std::string Status() const override;

private:
	// Storage buffers, in shader binding order (binding 0 is the acceleration structure).
	enum Slot
	{
		kTriangles,
		kEdges,
		kMaterials,
		kLights,
		kTextures,
		kTexels,
		kSrgb,
		kAccum,
		kPixels,
		kEnvironment,
		kEnvironmentCdf,
		kSlotCount
	};
	enum class Memory
	{
		Device,
		Upload,
		Readback
	};

	bool CreateBuffer(VkPtBuffer& out,
	                  VkDeviceSize size,
	                  VkBufferUsageFlags usage,
	                  Memory memory,
	                  VkDeviceSize alignment = 0);
	void DestroyBuffer(VkPtBuffer& buffer);
	bool UploadBuffer(VkPtBuffer& out,
	                  const void* data,
	                  VkDeviceSize size,
	                  VkBufferUsageFlags usage);
	template<typename Record>
	bool Submit(Record&& record); // records, submits and waits
	bool BuildAccel(VkPtAccel& out,
	                VkAccelerationStructureTypeKHR type,
	                const VkAccelerationStructureGeometryKHR& geometry,
	                uint32_t primitiveCount);
	void DestroyAccel(VkPtAccel& accel);
	void WriteBufferDescriptor(Slot slot);

	const VkPtContext& m_context;
	cr::IWindow& m_window;
	cr::CpuFramebuffer& m_framebuffer;

	VkCommandPool m_commandPool = VK_NULL_HANDLE;
	VkCommandBuffer m_commands = VK_NULL_HANDLE;
	VkFence m_fence = VK_NULL_HANDLE;
	VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
	VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
	VkPipeline m_pipeline = VK_NULL_HANDLE;
	VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
	VkDescriptorSet m_set = VK_NULL_HANDLE;
	VkPtBuffer m_shaderTable;
	VkStridedDeviceAddressRegionKHR m_raygenRegion{}, m_missRegion{}, m_hitRegion{},
		m_callableRegion{};
	uint32_t m_scratchAlignment = 1;

	cr::PtScene m_scene;
	std::array<VkPtBuffer, kSlotCount> m_buffers;
	VkPtBuffer m_readback;
	VkPtAccel m_blas, m_tlas;
	bool m_sceneReady = false;

	cr::PtView m_view;
	uint32_t m_sampleCount = 0;
	double m_totalMs = 0.0;
};
