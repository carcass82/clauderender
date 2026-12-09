#include "VkPathTracer.h"

#include <GlslCompiler.h>
#include <cr/Log.h>
#include <cr/ShaderLibrary.h>
#include <cr/Types.h>
#include <cr/base/Containers.h>
#include <cr/base/Math.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>
#include <cr/base/Time.h>

namespace
{

// Structs shared with pathtrace.rgen (scalar block layout: 4-byte aligned, no padding).
// cr::PtTriangle and cr::BvhTriangle are uploaded as they are.
static_assert(sizeof(cr::PtTriangle) == 31 * 4 && sizeof(cr::BvhTriangle) == 10 * 4);

struct GpuMaterial
{
	cr::Float3 BaseColor, Emissive;
	f32 Metallic, Roughness, Reflectance, Opacity;
	i32 Blend;
	f32 Transmission, Ior;
	i32 BaseColorTexture, MetallicRoughnessTexture, EmissiveTexture, NormalTexture;
	f32 AmbientOcclusion;
	i32 OcclusionTexture;
};
struct GpuLight
{
	i32 Type;
	cr::Float3 Color;
	f32 Intensity;
	cr::Float3 Position, Direction;
	f32 Range;
	i32 CastShadows;
};
struct GpuTexture
{
	i32 Width, Height;
	u32 Offset; // first texel
};
struct PushConstants
{
	cr::Float3 Position, Forward, Right, Up;
	i32 Width, Height;
	u32 SampleIndex, LightCount;
	cr::Float3 Background;
	f32 Epsilon;
	i32 HasTranslucent;
	i32 EnvironmentSize;
	f32 Exposure;
	i32 EnvironmentRes; // 0 = no importance sampling
	f32 InvGamma;
	i32 DebugMode;  // cr::DebugView, 0 = lit
	i32 ToneMapper; // cr::ToneMapper
	u32 Samples;    // samples per pixel in this dispatch
};
static_assert(sizeof(PushConstants) <= 128); // guaranteed push constant size

VkDeviceSize AlignUp(VkDeviceSize inValue, VkDeviceSize inAlignment)
{
	return (inValue + inAlignment - 1) / inAlignment * inAlignment;
}

void FullBarrier(VkCommandBuffer inCommands)
{
	VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
	barrier.srcStageMask = barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers = &barrier;
	vkCmdPipelineBarrier2(inCommands, &dependency);
}

} // namespace

VkPathTracer::VkPathTracer(const VkPtContext& inContext, cr::IWindow& inWindow, cr::CpuFramebuffer& inFramebuffer)
	: Context(inContext)
	, Window(inWindow)
	, Framebuffer(inFramebuffer)
{
}

VkPathTracer::~VkPathTracer()
{
	// Every submit waits for completion, so nothing is in flight.
	const VkDevice device = Context.Device;
	DestroyAccel(Tlas);
	DestroyAccel(Blas);
	for (VkPtBuffer& buffer : Buffers)
	{
		DestroyBuffer(buffer);
	}
	DestroyBuffer(Readback);
	DestroyBuffer(AccumReadback);
	DestroyBuffer(ShaderTable);
	vkDestroyDescriptorPool(device, DescriptorPool, nullptr);
	vkDestroyPipeline(device, Pipeline, nullptr);
	vkDestroyPipelineLayout(device, PipelineLayout, nullptr);
	vkDestroyDescriptorSetLayout(device, SetLayout, nullptr);
	vkDestroyFence(device, Fence, nullptr);
	Timer.Destroy(device);
	vkDestroyCommandPool(device, CommandPool, nullptr);
}

bool VkPathTracer::Init()
{
	const VkDevice device = Context.Device;

	VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
	poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	poolInfo.queueFamilyIndex = Context.QueueFamily;
	if (!VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &CommandPool)))
	{
		return false;
	}
	VkCommandBufferAllocateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
	commandInfo.commandPool = CommandPool;
	commandInfo.commandBufferCount = 1;
	if (!VK_CHECK(vkAllocateCommandBuffers(device, &commandInfo, &Commands)))
	{
		return false;
	}
	VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	Timer.Create(Context.PhysicalDevice, device, Context.QueueFamily, 1);
	if (!VK_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &Fence)))
	{
		return false;
	}

	// --- Layout ---
	cr::StaticArray<VkDescriptorSetLayoutBinding, kSLOT_COUNT + 1> bindings{};
	for (u32 i = 0; i < bindings.size(); ++i)
	{
		bindings[i] = {i,
		               i == 0 ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		               1,
		               VK_SHADER_STAGE_RAYGEN_BIT_KHR,
		               nullptr};
	}
	VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
	setInfo.bindingCount = u32(bindings.size());
	setInfo.pBindings = bindings.data();
	if (!VK_CHECK(vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &SetLayout)))
	{
		return false;
	}

	VkPushConstantRange range{VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, sizeof(PushConstants)};
	VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	layoutInfo.setLayoutCount = 1;
	layoutInfo.pSetLayouts = &SetLayout;
	layoutInfo.pushConstantRangeCount = 1;
	layoutInfo.pPushConstantRanges = &range;
	if (!VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &PipelineLayout)))
	{
		return false;
	}

	const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSLOT_COUNT}};
	VkDescriptorPoolCreateInfo descriptorPoolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
	descriptorPoolInfo.maxSets = 1;
	descriptorPoolInfo.poolSizeCount = 2;
	descriptorPoolInfo.pPoolSizes = sizes;
	if (!VK_CHECK(vkCreateDescriptorPool(device, &descriptorPoolInfo, nullptr, &DescriptorPool)))
	{
		return false;
	}
	VkDescriptorSetAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
	allocateInfo.descriptorPool = DescriptorPool;
	allocateInfo.descriptorSetCount = 1;
	allocateInfo.pSetLayouts = &SetLayout;
	if (!VK_CHECK(vkAllocateDescriptorSets(device, &allocateInfo, &Set)))
	{
		return false;
	}

	// --- Pipeline: group 0 ray generation, 1 miss, 2 closest hit ---
	struct Stage
	{
		const char* File;
		ShaderStage Stage;
		VkShaderStageFlagBits VkStage;
	};
	const Stage stages[] = {{"pathtrace.rgen", ShaderStage::eRAY_GEN, VK_SHADER_STAGE_RAYGEN_BIT_KHR},
	                        {"pathtrace.rmiss", ShaderStage::eMISS, VK_SHADER_STAGE_MISS_BIT_KHR},
	                        {"pathtrace.rchit", ShaderStage::eCLOSEST_HIT, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR}};
	constexpr u32 kGROUPS = 3;
	VkPipelineShaderStageCreateInfo stageInfos[kGROUPS]{};
	VkRayTracingShaderGroupCreateInfoKHR groups[kGROUPS]{};
	bool ok = true;
	const cr::String dir = cr::String(CR_SHADER_DIR) + "/glsl";
	for (u32 i = 0; i < kGROUPS; ++i)
	{
		const cr::String source = cr::LoadShaderSource(dir + "/" + stages[i].File, dir);
		const cr::Array<u32> spirv = source.empty() ? cr::Array<u32>{} : CompileGlsl(source, stages[i].Stage, stages[i].File);
		stageInfos[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stageInfos[i].stage = stages[i].VkStage;
		stageInfos[i].pName = "main";
		VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
		moduleInfo.codeSize = spirv.size() * sizeof(u32);
		moduleInfo.pCode = spirv.data();
		ok = ok && !spirv.empty() && VK_CHECK(vkCreateShaderModule(device, &moduleInfo, nullptr, &stageInfos[i].module));

		VkRayTracingShaderGroupCreateInfoKHR& group = groups[i];
		group.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
		const bool hit = stages[i].Stage == ShaderStage::eCLOSEST_HIT;
		group.type = hit ? VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR : VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
		group.generalShader = hit ? VK_SHADER_UNUSED_KHR : i;
		group.closestHitShader = hit ? i : VK_SHADER_UNUSED_KHR;
		group.anyHitShader = group.intersectionShader = VK_SHADER_UNUSED_KHR;
	}
	if (ok)
	{
		VkRayTracingPipelineCreateInfoKHR info{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
		info.stageCount = info.groupCount = kGROUPS;
		info.pStages = stageInfos;
		info.pGroups = groups;
		info.maxPipelineRayRecursionDepth = 1; // the path loop is in the ray generation shader
		info.layout = PipelineLayout;
		ok = VK_CHECK(vkCreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &info, nullptr, &Pipeline));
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
	VkPhysicalDeviceAccelerationStructurePropertiesKHR accelProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
	VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR, &accelProps};
	VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &rtProps};
	vkGetPhysicalDeviceProperties2(Context.PhysicalDevice, &props);
	ScratchAlignment = cr::Max(accelProps.minAccelerationStructureScratchOffsetAlignment, 1u);

	const u32 handleSize = rtProps.shaderGroupHandleSize;
	const VkDeviceSize stride = AlignUp(handleSize, rtProps.shaderGroupBaseAlignment);
	cr::Array<u8> handles(usize(handleSize) * kGROUPS);
	if (!VK_CHECK(vkGetRayTracingShaderGroupHandlesKHR(device, Pipeline, 0, kGROUPS, handles.size(), handles.data()))
	    || !CreateBuffer(ShaderTable,
	                     stride * kGROUPS,
	                     VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR,
	                     Memory::eUPLOAD,
	                     rtProps.shaderGroupBaseAlignment))
	{
		return false;
	}
	for (u32 i = 0; i < kGROUPS; ++i)
	{
		cr::MemCopy(static_cast<u8*>(ShaderTable.Mapped) + i * stride, &handles[usize(i) * handleSize], handleSize);
	}
	if (!VK_CHECK(vmaFlushAllocation(Context.Allocator, ShaderTable.Allocation, 0, VK_WHOLE_SIZE)))
	{
		return false;
	}
	RaygenRegion = {ShaderTable.Address, stride, stride};
	MissRegion = {ShaderTable.Address + stride, stride, stride};
	HitRegion = {ShaderTable.Address + 2 * stride, stride, stride};
	return true;
}

bool VkPathTracer::CreateBuffer(VkPtBuffer& outBuffer, VkDeviceSize inSize, VkBufferUsageFlags inUsage, Memory inMemory, VkDeviceSize inAlignment)
{
	DestroyBuffer(outBuffer);
	VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	info.size = cr::Max<VkDeviceSize>(inSize, 256); // empty arrays still need a bindable buffer
	info.usage = inUsage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	VmaAllocationCreateInfo allocation{};
	allocation.usage = VMA_MEMORY_USAGE_AUTO;
	if (inMemory == Memory::eUPLOAD)
	{
		allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	}
	else if (inMemory == Memory::eREADBACK)
	{
		allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	}
	VmaAllocationInfo result{};
	if (!VK_CHECK(vmaCreateBufferWithAlignment(
			Context.Allocator, &info, &allocation, cr::Max<VkDeviceSize>(inAlignment, 1), &outBuffer.Buffer, &outBuffer.Allocation, &result)))
	{
		return false;
	}
	outBuffer.Mapped = result.pMappedData;
	outBuffer.Size = info.size;
	VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
	addressInfo.buffer = outBuffer.Buffer;
	outBuffer.Address = vkGetBufferDeviceAddress(Context.Device, &addressInfo);
	return true;
}

void VkPathTracer::DestroyBuffer(VkPtBuffer& inoutBuffer)
{
	if (inoutBuffer.Buffer)
	{
		vmaDestroyBuffer(Context.Allocator, inoutBuffer.Buffer, inoutBuffer.Allocation);
	}
	inoutBuffer = {};
}

template<typename Record>
bool VkPathTracer::Submit(Record&& inRecord)
{
	VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if (!VK_CHECK(vkBeginCommandBuffer(Commands, &begin)))
	{
		return false;
	}
	inRecord(Commands);
	if (!VK_CHECK(vkEndCommandBuffer(Commands)))
	{
		return false;
	}
	VkCommandBufferSubmitInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
	commandInfo.commandBuffer = Commands;
	VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
	submit.commandBufferInfoCount = 1;
	submit.pCommandBufferInfos = &commandInfo;
	return VK_CHECK(vkResetFences(Context.Device, 1, &Fence)) && VK_CHECK(vkQueueSubmit2(Context.Queue, 1, &submit, Fence))
	       && VK_CHECK(vkWaitForFences(Context.Device, 1, &Fence, VK_TRUE, UINT64_MAX));
}

bool VkPathTracer::UploadBuffer(VkPtBuffer& outBuffer, const void* inData, VkDeviceSize inSize, VkBufferUsageFlags inUsage)
{
	if (!CreateBuffer(outBuffer, inSize, inUsage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::eDEVICE))
	{
		return false;
	}
	if (inSize == 0)
	{
		return true;
	}
	VkPtBuffer staging;
	bool ok = CreateBuffer(staging, inSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::eUPLOAD);
	if (ok)
	{
		cr::MemCopy(staging.Mapped, inData, inSize);
		ok = VK_CHECK(vmaFlushAllocation(Context.Allocator, staging.Allocation, 0, VK_WHOLE_SIZE))
		     && Submit(
				 [&](VkCommandBuffer inCommands)
				 {
					 const VkBufferCopy copy{0, 0, inSize};
					 vkCmdCopyBuffer(inCommands, staging.Buffer, outBuffer.Buffer, 1, &copy);
					 FullBarrier(inCommands);
				 });
	}
	DestroyBuffer(staging);
	return ok;
}

bool VkPathTracer::BuildAccel(VkPtAccel& outAccel,
                              VkAccelerationStructureTypeKHR inType,
                              const VkAccelerationStructureGeometryKHR& inGeometry,
                              u32 inPrimitiveCount)
{
	DestroyAccel(outAccel);
	VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
	build.type = inType;
	build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
	build.geometryCount = 1;
	build.pGeometries = &inGeometry;
	VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
	vkGetAccelerationStructureBuildSizesKHR(Context.Device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &inPrimitiveCount, &sizes);

	if (!CreateBuffer(outAccel.Storage, sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, Memory::eDEVICE))
	{
		return false;
	}
	VkAccelerationStructureCreateInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
	info.buffer = outAccel.Storage.Buffer;
	info.size = sizes.accelerationStructureSize;
	info.type = inType;
	if (!VK_CHECK(vkCreateAccelerationStructureKHR(Context.Device, &info, nullptr, &outAccel.Handle)))
	{
		return false;
	}

	VkPtBuffer scratch;
	if (!CreateBuffer(scratch, sizes.buildScratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::eDEVICE, ScratchAlignment))
	{
		return false;
	}
	build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	build.dstAccelerationStructure = outAccel.Handle;
	build.scratchData.deviceAddress = scratch.Address;
	const VkAccelerationStructureBuildRangeInfoKHR range{inPrimitiveCount, 0, 0, 0};
	const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
	const bool ok = Submit(
		[&](VkCommandBuffer inCommands)
		{
			vkCmdBuildAccelerationStructuresKHR(inCommands, 1, &build, &ranges);
			FullBarrier(inCommands);
		});
	DestroyBuffer(scratch);
	return ok;
}

void VkPathTracer::DestroyAccel(VkPtAccel& inoutAccel)
{
	if (inoutAccel.Handle)
	{
		vkDestroyAccelerationStructureKHR(Context.Device, inoutAccel.Handle, nullptr);
	}
	inoutAccel.Handle = VK_NULL_HANDLE;
	DestroyBuffer(inoutAccel.Storage);
}

void VkPathTracer::WriteBufferDescriptor(u32 inSlot)
{
	const VkDescriptorBufferInfo info{Buffers[inSlot].Buffer, 0, VK_WHOLE_SIZE};
	VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
	write.dstSet = Set;
	write.dstBinding = u32(inSlot) + 1;
	write.descriptorCount = 1;
	write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	write.pBufferInfo = &info;
	vkUpdateDescriptorSets(Context.Device, 1, &write, 0, nullptr);
}

void VkPathTracer::SetScene(const cr::Scene& inScene)
{
	Scene.Build(inScene);
	View = {}; // restart accumulation
	SceneReady = false;

	// Triangle edges in the order of PtScene::triangles, which is the primitive order of the BLAS.
	cr::Array<cr::BvhTriangle> edges(Scene.Bvh.TriangleCount());
	for (const cr::BvhTriangle& tri : Scene.Bvh.Triangles())
	{
		edges[tri.Id] = tri;
	}
	cr::Array<cr::Float3> positions;
	positions.reserve(edges.size() * 3);
	for (const cr::BvhTriangle& tri : edges)
	{
		positions.insert(positions.end(), {tri.V0, tri.V0 + tri.Edge1, tri.V0 + tri.Edge2});
	}

	cr::Array<GpuMaterial> materials;
	for (const cr::PtMaterial& m : Scene.Materials)
	{
		materials.push_back({m.BaseColor,
		                     m.Emissive,
		                     m.Metallic,
		                     m.Roughness,
		                     m.Reflectance,
		                     m.Opacity,
		                     m.Blend ? 1 : 0,
		                     m.Transmission,
		                     m.Ior,
		                     m.BaseColorTexture,
		                     m.MetallicRoughnessTexture,
		                     m.EmissiveTexture,
		                     m.NormalTexture,
		                     m.AmbientOcclusion,
		                     m.OcclusionTexture});
	}

	cr::Array<GpuTexture> textures;
	cr::Array<u32> texels;
	for (const cr::PtTexture& t : Scene.Textures)
	{
		textures.push_back({t.Width, t.Height, u32(texels.size())});
		const usize count = usize(t.Width) * t.Height;
		texels.resize(texels.size() + count);
		if (count)
		{
			cr::MemCopy(texels.data() + texels.size() - count, t.Rgba, count * 4);
		}
	}

	auto upload = [&](u32 inSlot, const auto& inData)
	{
		if (!UploadBuffer(Buffers[inSlot], inData.data(), inData.size() * sizeof(inData[0]), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
		{
			return false;
		}
		WriteBufferDescriptor(inSlot);
		return true;
	};
	if (!upload(kTRIANGLES, Scene.Triangles) || !upload(kEDGES, edges) || !upload(kMATERIALS, materials) || !upload(kTEXTURES, textures)
	    || !upload(kTEXELS, texels) || !upload(kSRGB, Scene.SrgbToLinear) || !upload(kENVIRONMENT, inScene.Sky.Texels)
	    || !upload(kENVIRONMENT_CDF, Scene.EnvironmentCdf) || !upload(kDFG, Scene.Dfg))
	{
		return;
	}

	// --- Acceleration structures: one BLAS with every world-space triangle, one instance of it ---
	VkPtBuffer vertices, instances;
	const VkBufferUsageFlags buildInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
	bool ok = UploadBuffer(vertices, positions.data(), positions.size() * sizeof(cr::Float3), buildInput);
	if (ok)
	{
		VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
		geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
		geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR; // transparency is handled by the integrator
		VkAccelerationStructureGeometryTrianglesDataKHR& triangles = geometry.geometry.triangles;
		triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
		triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
		triangles.vertexData.deviceAddress = vertices.Address;
		triangles.vertexStride = sizeof(cr::Float3);
		triangles.maxVertex = positions.empty() ? 0 : u32(positions.size() - 1);
		triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
		ok = BuildAccel(Blas, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, geometry, u32(edges.size()));
	}
	if (ok)
	{
		VkAccelerationStructureDeviceAddressInfoKHR addressInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
		addressInfo.accelerationStructure = Blas.Handle;
		VkAccelerationStructureInstanceKHR instance{};
		instance.transform.matrix[0][0] = instance.transform.matrix[1][1] = instance.transform.matrix[2][2] = 1.0f;
		instance.mask = 0xff;
		instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
		instance.accelerationStructureReference = vkGetAccelerationStructureDeviceAddressKHR(Context.Device, &addressInfo);
		ok = UploadBuffer(instances, &instance, sizeof(instance), buildInput);
	}
	if (ok)
	{
		VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
		geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
		geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
		geometry.geometry.instances.data.deviceAddress = instances.Address;
		ok = BuildAccel(Tlas, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, geometry, 1);
	}
	DestroyBuffer(vertices);
	DestroyBuffer(instances);
	if (!ok)
	{
		return;
	}

	VkWriteDescriptorSetAccelerationStructureKHR accelInfo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
	accelInfo.accelerationStructureCount = 1;
	accelInfo.pAccelerationStructures = &Tlas.Handle;
	VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &accelInfo};
	write.dstSet = Set;
	write.descriptorCount = 1;
	write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	vkUpdateDescriptorSets(Context.Device, 1, &write, 0, nullptr);
	SceneReady = true;
}

void VkPathTracer::Render(const cr::Camera& inCamera)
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
	const bool restart = !(view == View); // camera moved, window resized or debug view changed
	if (restart)
	{
		// The buffers depend on the size only: a camera move just starts counting samples again (the first sample ignores the old sums).
		const bool resized = !Buffers[kACCUM].Buffer || View.Width != view.Width || View.Height != view.Height;
		View = {};
		if (resized)
		{
			if (!CreateBuffer(Buffers[kACCUM],
			                  pixelCount * sizeof(cr::Float3),
			                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			                  Memory::eDEVICE)
			    || !CreateBuffer(Buffers[kPIXELS],
			                     pixelCount * sizeof(u32),
			                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			                     Memory::eDEVICE)
			    || !CreateBuffer(Readback, pixelCount * sizeof(u32), VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::eREADBACK))
			{
				return;
			}
			WriteBufferDescriptor(kACCUM);
			WriteBufferDescriptor(kPIXELS);
			Framebuffer.Width = size.x;
			Framebuffer.Height = size.y;
			Framebuffer.Pixels.assign(pixelCount, 0xff000000u);
		}
		View = view;
		SampleCount = 0;
		TotalMs = 0.0;
		LastSamples = 0;
	}

	auto start = cr::Now();
	cr::Array<GpuLight> lights; // re-uploaded every frame: lights may change
	for (const cr::Light& l : Scene.Source->Lights)
	{
		lights.push_back(
			{l.Type == cr::LightType::eDIRECTIONAL ? 0 : 1, l.Color, l.Intensity, l.Position, l.Direction, l.Range, l.CastShadows ? 1 : 0});
	}
	const VkDeviceSize lightBytes = lights.size() * sizeof(GpuLight);
	VkPtBuffer& lightBuffer = Buffers[kLIGHTS];
	if (!lightBuffer.Buffer || lightBuffer.Size < lightBytes)
	{
		if (!CreateBuffer(lightBuffer, lightBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::eUPLOAD))
		{
			return;
		}
		WriteBufferDescriptor(kLIGHTS);
	}
	if (lightBytes)
	{
		cr::MemCopy(lightBuffer.Mapped, lights.data(), lightBytes);
	}
	if (!VK_CHECK(vmaFlushAllocation(Context.Allocator, lightBuffer.Allocation, 0, VK_WHOLE_SIZE)))
	{
		return;
	}

	// Debug views hold one value, not a sum: one "sample".
	const u32 samples = View.DebugMode != 0 ? 1 : cr::PtChooseSamples(Scene.Source->SamplesPerFrame, SampleCount == 0, LastGpuMs, LastSamples);
	const PushConstants push{View.Position,
	                         View.Forward,
	                         View.Right,
	                         View.Up,
	                         View.Width,
	                         View.Height,
	                         SampleCount,
	                         u32(lights.size()),
	                         Scene.Background,
	                         Scene.Epsilon,
	                         Scene.HasTranslucent ? 1 : 0,
	                         Scene.Source->Sky.IsValid() ? Scene.Source->Sky.Size : 0,
	                         Scene.Source->Exposure,
	                         Scene.HostView().EnvironmentRes,
	                         1.0f / Scene.Source->Gamma,
	                         View.DebugMode,
	                         i32(Scene.Source->ToneMapping),
	                         samples};
	const bool ok = Submit(
		[&](VkCommandBuffer inCommands)
		{
			vkCmdBindPipeline(inCommands, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, Pipeline);
			vkCmdBindDescriptorSets(inCommands, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, PipelineLayout, 0, 1, &Set, 0, nullptr);
			vkCmdPushConstants(inCommands, PipelineLayout, VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, sizeof(push), &push);
			Timer.Reset(inCommands, 0);
			Timer.Begin(inCommands, 0);
			vkCmdTraceRaysKHR(inCommands, &RaygenRegion, &MissRegion, &HitRegion, &CallableRegion, u32(View.Width), u32(View.Height), 1);
			Timer.End(inCommands, 0);
			FullBarrier(inCommands);
			const VkBufferCopy copy{0, 0, pixelCount * sizeof(u32)};
			vkCmdCopyBuffer(inCommands, Buffers[kPIXELS].Buffer, Readback.Buffer, 1, &copy);
			FullBarrier(inCommands);
		});
	if (!ok || !VK_CHECK(vmaInvalidateAllocation(Context.Allocator, Readback.Allocation, 0, VK_WHOLE_SIZE)))
	{
		return;
	}
	cr::MemCopy(Framebuffer.Pixels.data(), Readback.Mapped, pixelCount * sizeof(u32));
	Framebuffer.GpuMs = Timer.Read(Context.Device, 0); // Submit() waited for the commands
	SampleCount += samples;
	LastSamples = samples;
	LastGpuMs = Framebuffer.GpuMs > 0.0f ? Framebuffer.GpuMs : f32(cr::ElapsedMs(start)); // no GPU timer: the CPU time of the frame

	TotalMs += cr::ElapsedMs(start);
}

bool VkPathTracer::ReadRadiance(cr::Array<f32>& outRgb, i32& outWidth, i32& outHeight)
{
	if (SampleCount == 0 || View.DebugMode != 0 || !Buffers[kACCUM].Buffer) // a debug view holds a value, not a sum
	{
		return false;
	}
	const usize pixelCount = usize(View.Width) * View.Height;
	const VkDeviceSize bytes = pixelCount * sizeof(cr::Float3);
	if (!AccumReadback.Buffer || AccumReadback.Size < bytes)
	{
		DestroyBuffer(AccumReadback);
		if (!CreateBuffer(AccumReadback, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::eREADBACK))
		{
			return false;
		}
	}
	const bool ok = Submit(
		[&](VkCommandBuffer inCommands)
		{
			const VkBufferCopy copy{0, 0, bytes};
			vkCmdCopyBuffer(inCommands, Buffers[kACCUM].Buffer, AccumReadback.Buffer, 1, &copy);
			FullBarrier(inCommands);
		});
	if (!ok || !VK_CHECK(vmaInvalidateAllocation(Context.Allocator, AccumReadback.Allocation, 0, VK_WHOLE_SIZE)))
	{
		return false;
	}
	outWidth = View.Width;
	outHeight = View.Height;
	outRgb.resize(pixelCount * 3);
	const f32 scale = 1.0f / f32(SampleCount);
	const auto* sums = static_cast<const f32*>(AccumReadback.Mapped);
	for (usize i = 0; i < pixelCount * 3; ++i)
	{
		outRgb[i] = sums[i] * scale;
	}
	return true;
}

cr::String VkPathTracer::Status() const
{
	if (SampleCount == 0)
	{
		return {};
	}
	return cr::FormatString("{} spp - {:.2f} ms/spp", SampleCount, TotalMs / SampleCount);
}
