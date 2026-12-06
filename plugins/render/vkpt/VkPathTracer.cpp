#include "VkPathTracer.h"

#include <GlslCompiler.h>
#include <cr/Log.h>
#include <cr/ShaderLibrary.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>
#include <vector>

namespace
{

// Structs shared with pathtrace.rgen (scalar block layout: 4-byte aligned, no padding).
// cr::PtTriangle and cr::BvhTriangle are uploaded as they are.
static_assert(sizeof(cr::PtTriangle) == 19 * 4 && sizeof(cr::BvhTriangle) == 10 * 4);

struct GpuMaterial
{
	glm::vec3 diffuse, specular, emissive;
	float shininess, diffuseProbability;
	int diffuseTexture;
	float opacity;
	int blend;
	float transmission, ior;
	glm::vec3 tint;
};
struct GpuLight
{
	int type;
	glm::vec3 color;
	float intensity;
	glm::vec3 position, direction;
	float range;
	int castShadows;
};
struct GpuTexture
{
	int width, height;
	uint32_t offset; // first texel
};
struct PushConstants
{
	glm::vec3 position, forward, right, up;
	int width, height;
	uint32_t sampleIndex, lightCount;
	glm::vec3 background;
	float epsilon;
	int hasTranslucent;
	int environmentSize;
	float exposure;
	int environmentRes; // 0 = no importance sampling
};
static_assert(sizeof(PushConstants) <= 128); // guaranteed push constant size

VkDeviceSize AlignUp(VkDeviceSize value, VkDeviceSize alignment)
{
	return (value + alignment - 1) / alignment * alignment;
}

void FullBarrier(VkCommandBuffer commands)
{
	VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
	barrier.srcStageMask = barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers = &barrier;
	vkCmdPipelineBarrier2(commands, &dependency);
}

} // namespace

VkPathTracer::VkPathTracer(const VkPtContext& context,
                           cr::IWindow& window,
                           cr::CpuFramebuffer& framebuffer)
	: m_context(context)
	, m_window(window)
	, m_framebuffer(framebuffer)
{
}

VkPathTracer::~VkPathTracer()
{
	// Every submit waits for completion, so nothing is in flight.
	const VkDevice device = m_context.device;
	DestroyAccel(m_tlas);
	DestroyAccel(m_blas);
	for (VkPtBuffer& buffer : m_buffers)
	{
		DestroyBuffer(buffer);
	}
	DestroyBuffer(m_readback);
	DestroyBuffer(m_shaderTable);
	vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
	vkDestroyPipeline(device, m_pipeline, nullptr);
	vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
	vkDestroyDescriptorSetLayout(device, m_setLayout, nullptr);
	vkDestroyFence(device, m_fence, nullptr);
	vkDestroyCommandPool(device, m_commandPool, nullptr);
}

bool VkPathTracer::Init()
{
	const VkDevice device = m_context.device;

	VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
	poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	poolInfo.queueFamilyIndex = m_context.queueFamily;
	if (!VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &m_commandPool)))
	{
		return false;
	}
	VkCommandBufferAllocateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
	commandInfo.commandPool = m_commandPool;
	commandInfo.commandBufferCount = 1;
	if (!VK_CHECK(vkAllocateCommandBuffers(device, &commandInfo, &m_commands)))
	{
		return false;
	}
	VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	if (!VK_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &m_fence)))
	{
		return false;
	}

	// --- Layout ---
	std::array<VkDescriptorSetLayoutBinding, kSlotCount + 1> bindings{};
	for (uint32_t i = 0; i < bindings.size(); ++i)
	{
		bindings[i] = {i,
		               i == 0 ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
		                      : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		               1,
		               VK_SHADER_STAGE_RAYGEN_BIT_KHR,
		               nullptr};
	}
	VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
	setInfo.bindingCount = uint32_t(bindings.size());
	setInfo.pBindings = bindings.data();
	if (!VK_CHECK(vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &m_setLayout)))
	{
		return false;
	}

	VkPushConstantRange range{VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, sizeof(PushConstants)};
	VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	layoutInfo.setLayoutCount = 1;
	layoutInfo.pSetLayouts = &m_setLayout;
	layoutInfo.pushConstantRangeCount = 1;
	layoutInfo.pPushConstantRanges = &range;
	if (!VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_pipelineLayout)))
	{
		return false;
	}

	const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
	                                      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSlotCount}};
	VkDescriptorPoolCreateInfo descriptorPoolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
	descriptorPoolInfo.maxSets = 1;
	descriptorPoolInfo.poolSizeCount = 2;
	descriptorPoolInfo.pPoolSizes = sizes;
	if (!VK_CHECK(vkCreateDescriptorPool(device, &descriptorPoolInfo, nullptr, &m_descriptorPool)))
	{
		return false;
	}
	VkDescriptorSetAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
	allocateInfo.descriptorPool = m_descriptorPool;
	allocateInfo.descriptorSetCount = 1;
	allocateInfo.pSetLayouts = &m_setLayout;
	if (!VK_CHECK(vkAllocateDescriptorSets(device, &allocateInfo, &m_set)))
	{
		return false;
	}

	// --- Pipeline: group 0 ray generation, 1 miss, 2 closest hit ---
	struct Stage
	{
		const char* file;
		ShaderStage stage;
		VkShaderStageFlagBits vkStage;
	};
	const Stage stages[] = {{"pathtrace.rgen", ShaderStage::RayGen, VK_SHADER_STAGE_RAYGEN_BIT_KHR},
	                        {"pathtrace.rmiss", ShaderStage::Miss, VK_SHADER_STAGE_MISS_BIT_KHR},
	                        {"pathtrace.rchit",
	                         ShaderStage::ClosestHit,
	                         VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR}};
	constexpr uint32_t kGroups = 3;
	VkPipelineShaderStageCreateInfo stageInfos[kGroups]{};
	VkRayTracingShaderGroupCreateInfoKHR groups[kGroups]{};
	bool ok = true;
	const std::string dir = std::string(CR_SHADER_DIR) + "/glsl";
	for (uint32_t i = 0; i < kGroups; ++i)
	{
		const std::string source = cr::LoadShaderSource(dir + "/" + stages[i].file, dir);
		const std::vector<uint32_t> spirv = source.empty() ? std::vector<uint32_t>{}
		                                                   : CompileGlsl(source,
		                                                                 stages[i].stage,
		                                                                 stages[i].file);
		stageInfos[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stageInfos[i].stage = stages[i].vkStage;
		stageInfos[i].pName = "main";
		VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
		moduleInfo.codeSize = spirv.size() * sizeof(uint32_t);
		moduleInfo.pCode = spirv.data();
		ok = ok && !spirv.empty()
		     && VK_CHECK(vkCreateShaderModule(device, &moduleInfo, nullptr, &stageInfos[i].module));

		VkRayTracingShaderGroupCreateInfoKHR& group = groups[i];
		group.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
		const bool hit = stages[i].stage == ShaderStage::ClosestHit;
		group.type = hit ? VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR
		                 : VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
		group.generalShader = hit ? VK_SHADER_UNUSED_KHR : i;
		group.closestHitShader = hit ? i : VK_SHADER_UNUSED_KHR;
		group.anyHitShader = group.intersectionShader = VK_SHADER_UNUSED_KHR;
	}
	if (ok)
	{
		VkRayTracingPipelineCreateInfoKHR info{
			VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
		info.stageCount = info.groupCount = kGroups;
		info.pStages = stageInfos;
		info.pGroups = groups;
		info.maxPipelineRayRecursionDepth = 1; // the path loop is in the ray generation shader
		info.layout = m_pipelineLayout;
		ok = VK_CHECK(vkCreateRayTracingPipelinesKHR(
			device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &info, nullptr, &m_pipeline));
	}
	for (const VkPipelineShaderStageCreateInfo& stage : stageInfos)
	{
		vkDestroyShaderModule(device, stage.module, nullptr);
	}
	if (!ok)
	{
		return false;
	}

	// --- Shader binding table: one record per group, each starting on a base-aligned address ---
	VkPhysicalDeviceAccelerationStructurePropertiesKHR accelProps{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
	VkPhysicalDeviceRayTracingPipelinePropertiesKHR
		rtProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR, &accelProps};
	VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &rtProps};
	vkGetPhysicalDeviceProperties2(m_context.physicalDevice, &props);
	m_scratchAlignment = std::max(accelProps.minAccelerationStructureScratchOffsetAlignment, 1u);

	const uint32_t handleSize = rtProps.shaderGroupHandleSize;
	const VkDeviceSize stride = AlignUp(handleSize, rtProps.shaderGroupBaseAlignment);
	std::vector<uint8_t> handles(size_t(handleSize) * kGroups);
	if (!VK_CHECK(vkGetRayTracingShaderGroupHandlesKHR(
			device, m_pipeline, 0, kGroups, handles.size(), handles.data()))
	    || !CreateBuffer(m_shaderTable,
	                     stride * kGroups,
	                     VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR,
	                     Memory::Upload,
	                     rtProps.shaderGroupBaseAlignment))
	{
		return false;
	}
	for (uint32_t i = 0; i < kGroups; ++i)
	{
		std::memcpy(static_cast<uint8_t*>(m_shaderTable.mapped) + i * stride,
		            &handles[size_t(i) * handleSize],
		            handleSize);
	}
	if (!VK_CHECK(
			vmaFlushAllocation(m_context.allocator, m_shaderTable.allocation, 0, VK_WHOLE_SIZE)))
	{
		return false;
	}
	m_raygenRegion = {m_shaderTable.address, stride, stride};
	m_missRegion = {m_shaderTable.address + stride, stride, stride};
	m_hitRegion = {m_shaderTable.address + 2 * stride, stride, stride};
	return true;
}

bool VkPathTracer::CreateBuffer(VkPtBuffer& out,
                                VkDeviceSize size,
                                VkBufferUsageFlags usage,
                                Memory memory,
                                VkDeviceSize alignment)
{
	DestroyBuffer(out);
	VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	info.size = std::max<VkDeviceSize>(size, 256); // empty arrays still need a bindable buffer
	info.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	VmaAllocationCreateInfo allocation{};
	allocation.usage = VMA_MEMORY_USAGE_AUTO;
	if (memory == Memory::Upload)
	{
		allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
		                   | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	}
	else if (memory == Memory::Readback)
	{
		allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
		                   | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	}
	VmaAllocationInfo result{};
	if (!VK_CHECK(vmaCreateBufferWithAlignment(m_context.allocator,
	                                           &info,
	                                           &allocation,
	                                           std::max<VkDeviceSize>(alignment, 1),
	                                           &out.buffer,
	                                           &out.allocation,
	                                           &result)))
	{
		return false;
	}
	out.mapped = result.pMappedData;
	out.size = info.size;
	VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
	addressInfo.buffer = out.buffer;
	out.address = vkGetBufferDeviceAddress(m_context.device, &addressInfo);
	return true;
}

void VkPathTracer::DestroyBuffer(VkPtBuffer& buffer)
{
	if (buffer.buffer)
	{
		vmaDestroyBuffer(m_context.allocator, buffer.buffer, buffer.allocation);
	}
	buffer = {};
}

template<typename Record>
bool VkPathTracer::Submit(Record&& record)
{
	VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if (!VK_CHECK(vkBeginCommandBuffer(m_commands, &begin)))
	{
		return false;
	}
	record(m_commands);
	if (!VK_CHECK(vkEndCommandBuffer(m_commands)))
	{
		return false;
	}
	VkCommandBufferSubmitInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
	commandInfo.commandBuffer = m_commands;
	VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
	submit.commandBufferInfoCount = 1;
	submit.pCommandBufferInfos = &commandInfo;
	return VK_CHECK(vkResetFences(m_context.device, 1, &m_fence))
	       && VK_CHECK(vkQueueSubmit2(m_context.queue, 1, &submit, m_fence))
	       && VK_CHECK(vkWaitForFences(m_context.device, 1, &m_fence, VK_TRUE, UINT64_MAX));
}

bool VkPathTracer::UploadBuffer(VkPtBuffer& out,
                                const void* data,
                                VkDeviceSize size,
                                VkBufferUsageFlags usage)
{
	if (!CreateBuffer(out, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Device))
	{
		return false;
	}
	if (size == 0)
	{
		return true;
	}
	VkPtBuffer staging;
	bool ok = CreateBuffer(staging, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Upload);
	if (ok)
	{
		std::memcpy(staging.mapped, data, size);
		ok = VK_CHECK(vmaFlushAllocation(m_context.allocator, staging.allocation, 0, VK_WHOLE_SIZE))
		     && Submit(
				 [&](VkCommandBuffer commands)
				 {
					 const VkBufferCopy copy{0, 0, size};
					 vkCmdCopyBuffer(commands, staging.buffer, out.buffer, 1, &copy);
					 FullBarrier(commands);
				 });
	}
	DestroyBuffer(staging);
	return ok;
}

bool VkPathTracer::BuildAccel(VkPtAccel& out,
                              VkAccelerationStructureTypeKHR type,
                              const VkAccelerationStructureGeometryKHR& geometry,
                              uint32_t primitiveCount)
{
	DestroyAccel(out);
	VkAccelerationStructureBuildGeometryInfoKHR build{
		VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
	build.type = type;
	build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
	build.geometryCount = 1;
	build.pGeometries = &geometry;
	VkAccelerationStructureBuildSizesInfoKHR sizes{
		VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
	vkGetAccelerationStructureBuildSizesKHR(m_context.device,
	                                        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
	                                        &build,
	                                        &primitiveCount,
	                                        &sizes);

	if (!CreateBuffer(out.storage,
	                  sizes.accelerationStructureSize,
	                  VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
	                  Memory::Device))
	{
		return false;
	}
	VkAccelerationStructureCreateInfoKHR info{
		VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
	info.buffer = out.storage.buffer;
	info.size = sizes.accelerationStructureSize;
	info.type = type;
	if (!VK_CHECK(vkCreateAccelerationStructureKHR(m_context.device, &info, nullptr, &out.handle)))
	{
		return false;
	}

	VkPtBuffer scratch;
	if (!CreateBuffer(scratch,
	                  sizes.buildScratchSize,
	                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                  Memory::Device,
	                  m_scratchAlignment))
	{
		return false;
	}
	build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	build.dstAccelerationStructure = out.handle;
	build.scratchData.deviceAddress = scratch.address;
	const VkAccelerationStructureBuildRangeInfoKHR range{primitiveCount, 0, 0, 0};
	const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
	const bool ok = Submit(
		[&](VkCommandBuffer commands)
		{
			vkCmdBuildAccelerationStructuresKHR(commands, 1, &build, &ranges);
			FullBarrier(commands);
		});
	DestroyBuffer(scratch);
	return ok;
}

void VkPathTracer::DestroyAccel(VkPtAccel& accel)
{
	if (accel.handle)
	{
		vkDestroyAccelerationStructureKHR(m_context.device, accel.handle, nullptr);
	}
	accel.handle = VK_NULL_HANDLE;
	DestroyBuffer(accel.storage);
}

void VkPathTracer::WriteBufferDescriptor(Slot slot)
{
	const VkDescriptorBufferInfo info{m_buffers[slot].buffer, 0, VK_WHOLE_SIZE};
	VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
	write.dstSet = m_set;
	write.dstBinding = uint32_t(slot) + 1;
	write.descriptorCount = 1;
	write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	write.pBufferInfo = &info;
	vkUpdateDescriptorSets(m_context.device, 1, &write, 0, nullptr);
}

void VkPathTracer::SetScene(const cr::Scene& scene)
{
	m_scene.Build(scene);
	m_view = {}; // restart accumulation
	m_sceneReady = false;

	// Triangle edges in the order of PtScene::triangles, which is the primitive order of the BLAS.
	std::vector<cr::BvhTriangle> edges(m_scene.bvh.TriangleCount());
	for (const cr::BvhTriangle& tri : m_scene.bvh.Triangles())
	{
		edges[tri.id] = tri;
	}
	std::vector<glm::vec3> positions;
	positions.reserve(edges.size() * 3);
	for (const cr::BvhTriangle& tri : edges)
	{
		positions.insert(positions.end(), {tri.v0, tri.v0 + tri.edge1, tri.v0 + tri.edge2});
	}

	std::vector<GpuMaterial> materials;
	for (const cr::PtMaterial& m : m_scene.materials)
	{
		materials.push_back({m.diffuse,
		                     m.specular,
		                     m.emissive,
		                     m.shininess,
		                     m.diffuseProbability,
		                     m.diffuseTexture,
		                     m.opacity,
		                     m.blend ? 1 : 0,
		                     m.transmission,
		                     m.ior,
		                     m.tint});
	}

	std::vector<GpuTexture> textures;
	std::vector<uint32_t> texels;
	for (const cr::PtTexture& t : m_scene.textures)
	{
		textures.push_back({t.width, t.height, uint32_t(texels.size())});
		const size_t count = size_t(t.width) * t.height;
		texels.resize(texels.size() + count);
		if (count)
		{
			std::memcpy(texels.data() + texels.size() - count, t.rgba, count * 4);
		}
	}

	auto upload = [&](Slot slot, const auto& data)
	{
		if (!UploadBuffer(m_buffers[slot],
		                  data.data(),
		                  data.size() * sizeof(data[0]),
		                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
		{
			return false;
		}
		WriteBufferDescriptor(slot);
		return true;
	};
	if (!upload(kTriangles, m_scene.triangles) || !upload(kEdges, edges)
	    || !upload(kMaterials, materials) || !upload(kTextures, textures)
	    || !upload(kTexels, texels) || !upload(kSrgb, m_scene.srgbToLinear)
	    || !upload(kEnvironment, scene.environment.texels)
	    || !upload(kEnvironmentCdf, m_scene.environmentCdf))
	{
		return;
	}

	// --- Acceleration structures: one BLAS with every world-space triangle, one instance of it ---
	VkPtBuffer vertices, instances;
	const VkBufferUsageFlags buildInput
	    = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
	bool ok = UploadBuffer(vertices,
	                       positions.data(),
	                       positions.size() * sizeof(glm::vec3),
	                       buildInput);
	if (ok)
	{
		VkAccelerationStructureGeometryKHR geometry{
			VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
		geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
		geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR; // transparency is handled by the integrator
		VkAccelerationStructureGeometryTrianglesDataKHR& triangles = geometry.geometry.triangles;
		triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
		triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
		triangles.vertexData.deviceAddress = vertices.address;
		triangles.vertexStride = sizeof(glm::vec3);
		triangles.maxVertex = positions.empty() ? 0 : uint32_t(positions.size() - 1);
		triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
		ok = BuildAccel(m_blas,
		                VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
		                geometry,
		                uint32_t(edges.size()));
	}
	if (ok)
	{
		VkAccelerationStructureDeviceAddressInfoKHR addressInfo{
			VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
		addressInfo.accelerationStructure = m_blas.handle;
		VkAccelerationStructureInstanceKHR instance{};
		instance.transform.matrix[0][0] = instance.transform.matrix[1][1]
		    = instance.transform.matrix[2][2] = 1.0f;
		instance.mask = 0xff;
		instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
		instance.accelerationStructureReference
		    = vkGetAccelerationStructureDeviceAddressKHR(m_context.device, &addressInfo);
		ok = UploadBuffer(instances, &instance, sizeof(instance), buildInput);
	}
	if (ok)
	{
		VkAccelerationStructureGeometryKHR geometry{
			VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
		geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
		geometry.geometry.instances.sType
		    = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
		geometry.geometry.instances.data.deviceAddress = instances.address;
		ok = BuildAccel(m_tlas, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, geometry, 1);
	}
	DestroyBuffer(vertices);
	DestroyBuffer(instances);
	if (!ok)
	{
		return;
	}

	VkWriteDescriptorSetAccelerationStructureKHR accelInfo{
		VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
	accelInfo.accelerationStructureCount = 1;
	accelInfo.pAccelerationStructures = &m_tlas.handle;
	VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &accelInfo};
	write.dstSet = m_set;
	write.descriptorCount = 1;
	write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	vkUpdateDescriptorSets(m_context.device, 1, &write, 0, nullptr);
	m_sceneReady = true;
}

void VkPathTracer::Render(const cr::Camera& camera)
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
	const bool restart = !(view == m_view); // camera moved or window resized
	if (restart)
	{
		m_view = {};
		if (!CreateBuffer(m_buffers[kAccum],
		                  pixelCount * sizeof(glm::vec3),
		                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		                  Memory::Device)
		    || !CreateBuffer(m_buffers[kPixels],
		                     pixelCount * sizeof(uint32_t),
		                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		                     Memory::Device)
		    || !CreateBuffer(m_readback,
		                     pixelCount * sizeof(uint32_t),
		                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		                     Memory::Readback))
		{
			return;
		}
		WriteBufferDescriptor(kAccum);
		WriteBufferDescriptor(kPixels);
		m_view = view;
		m_framebuffer.width = size.x;
		m_framebuffer.height = size.y;
		m_framebuffer.pixels.assign(pixelCount, 0xff000000u);
		m_sampleCount = 0;
		m_totalMs = 0.0;
	}

	auto start = std::chrono::steady_clock::now();
	std::vector<GpuLight> lights; // re-uploaded every frame: lights may change
	for (const cr::Light& l : m_scene.scene->lights)
	{
		lights.push_back({l.type == cr::LightType::Directional ? 0 : 1,
		                  l.color,
		                  l.intensity,
		                  l.position,
		                  l.direction,
		                  l.range,
		                  l.castShadows ? 1 : 0});
	}
	const VkDeviceSize lightBytes = lights.size() * sizeof(GpuLight);
	VkPtBuffer& lightBuffer = m_buffers[kLights];
	if (!lightBuffer.buffer || lightBuffer.size < lightBytes)
	{
		if (!CreateBuffer(lightBuffer,
		                  lightBytes,
		                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		                  Memory::Upload))
		{
			return;
		}
		WriteBufferDescriptor(kLights);
	}
	if (lightBytes)
	{
		std::memcpy(lightBuffer.mapped, lights.data(), lightBytes);
	}
	if (!VK_CHECK(vmaFlushAllocation(m_context.allocator, lightBuffer.allocation, 0, VK_WHOLE_SIZE)))
	{
		return;
	}

	const PushConstants push{m_view.position,
	                         m_view.forward,
	                         m_view.right,
	                         m_view.up,
	                         m_view.width,
	                         m_view.height,
	                         m_sampleCount,
	                         uint32_t(lights.size()),
	                         m_scene.background,
	                         m_scene.epsilon,
	                         m_scene.hasTranslucent ? 1 : 0,
	                         m_scene.scene->environment.IsValid() ? m_scene.scene->environment.size
	                                                              : 0,
	                         m_scene.scene->exposure,
	                         m_scene.HostView().environmentRes};
	const bool ok = Submit(
		[&](VkCommandBuffer commands)
		{
			if (m_sampleCount == 0)
			{
				vkCmdFillBuffer(commands, m_buffers[kAccum].buffer, 0, VK_WHOLE_SIZE, 0);
				FullBarrier(commands);
			}
			vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_pipeline);
			vkCmdBindDescriptorSets(commands,
			                        VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
			                        m_pipelineLayout,
			                        0,
			                        1,
			                        &m_set,
			                        0,
			                        nullptr);
			vkCmdPushConstants(commands,
			                   m_pipelineLayout,
			                   VK_SHADER_STAGE_RAYGEN_BIT_KHR,
			                   0,
			                   sizeof(push),
			                   &push);
			vkCmdTraceRaysKHR(commands,
			                  &m_raygenRegion,
			                  &m_missRegion,
			                  &m_hitRegion,
			                  &m_callableRegion,
			                  uint32_t(m_view.width),
			                  uint32_t(m_view.height),
			                  1);
			FullBarrier(commands);
			const VkBufferCopy copy{0, 0, pixelCount * sizeof(uint32_t)};
			vkCmdCopyBuffer(commands, m_buffers[kPixels].buffer, m_readback.buffer, 1, &copy);
			FullBarrier(commands);
		});
	if (!ok
	    || !VK_CHECK(
			vmaInvalidateAllocation(m_context.allocator, m_readback.allocation, 0, VK_WHOLE_SIZE)))
	{
		return;
	}
	std::memcpy(m_framebuffer.pixels.data(), m_readback.mapped, pixelCount * sizeof(uint32_t));
	++m_sampleCount;

	m_totalMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
	                 .count();
}

std::string VkPathTracer::Status() const
{
	if (m_sampleCount == 0)
	{
		return {};
	}
	return std::format("{} spp - {:.2f} ms/spp", m_sampleCount, m_totalMs / m_sampleCount);
}
