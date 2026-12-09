// Vulkan render kernel: implements the immediate-mode IRenderDevice on top of Vulkan 1.3.
//
// How the GL-style interface maps onto Vulkan:
// - Pipelines: VkPipelines are created lazily at the first draw, one per (pipeline, attachment formats),
//   because PipelineDesc does not know the render target formats. Rendering uses dynamic rendering.
// - Bindings: one fixed pipeline layout with a push-descriptor set. Slots are pushed at draw time.
//   Binding ranges per resource kind are in plugins/common/glsl/GlslCompiler.h.
// - Conventions match the GL kernel: clip-space depth is [-1, 1] (VK_EXT_depth_clip_control) and the
//   back buffer viewport is flipped, so the same matrices and shaders give the same image. Offscreen
//   targets are *not* flipped: their rows are stored bottom-up as in GL, so sampling them with
//   GL-style UVs (e.g. shadow maps) works unchanged.
// - Updates: UpdateBuffer/UpdateTexture record a copy in order with the draws (suspending the
//   current pass if needed). Outside a frame they are submitted at once and waited for.
// - Layouts: outside a pass every texture stays in its "rest" layout (see RestLayout()).
// - Synchronization is deliberately coarse (ALL_COMMANDS barriers): simple and correct, not fastest.

#include "GlslCompiler.h"
#include "VulkanContext.h"
#include "VulkanFormats.h"
#include "VulkanSwapchain.h"
#include "VulkanTimer.h"

#include <cr/HandlePool.h>
#include <cr/Plugin.h>
#include <cr/RenderDevice.h>
#include <cr/Types.h>
#include <cr/base/Algorithm.h>
#include <cr/base/Containers.h>
#include <cr/base/Math.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>

using namespace cr;

namespace
{

constexpr u32 kFRAMES_IN_FLIGHT = 2;
constexpr VkDeviceSize kSTAGING_SIZE = 16u << 20; // per frame; bigger uploads get their own buffer

struct VulkanBuffer
{
	VkBuffer Buffer = VK_NULL_HANDLE;
	VmaAllocation Allocation = VK_NULL_HANDLE;
	VkDeviceSize Size = 0;
};

struct VulkanTexture
{
	TextureDesc Desc;
	VkImage Image = VK_NULL_HANDLE;
	VmaAllocation Allocation = VK_NULL_HANDLE;
	VkFormat Format = VK_FORMAT_UNDEFINED;
	VkImageView View = VK_NULL_HANDLE; // sampled view: all mips and layers
	cr::Array<VkImageView> MipViews;   // storage views, created on first BindImage
	VkImageLayout RestLayout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct VulkanShader
{
	VkShaderModule Vertex = VK_NULL_HANDLE;
	VkShaderModule Fragment = VK_NULL_HANDLE;
	VkPipeline Compute = VK_NULL_HANDLE;
	cr::Array<u32> VertexInputs; // locations the vertex shader reads
	cr::String Name;
};

struct PipelineVariant
{
	cr::Array<VkFormat> Colors;
	VkFormat Depth = VK_FORMAT_UNDEFINED;
	VkPipeline Pipeline = VK_NULL_HANDLE;
};

struct VulkanPipeline
{
	PipelineDesc Desc;
	cr::Array<PipelineVariant> Variants; // one per set of attachment formats it was used with
};

struct FramebufferAttachment
{
	u32 Texture = 0;
	VkImageView View = VK_NULL_HANDLE; // mip 0, one layer
	i32 Layer = -1;                    // -1: the whole texture
};

struct VulkanFramebuffer
{
	cr::Array<FramebufferAttachment> Colors;
	FramebufferAttachment Depth;
	u32 Width = 0, Height = 0;
};

struct Frame
{
	VkCommandPool Pool = VK_NULL_HANDLE;
	VkCommandBuffer Cmd = VK_NULL_HANDLE;
	VkFence Fence = VK_NULL_HANDLE;
	VkSemaphore ImageAcquired = VK_NULL_HANDLE;
	VulkanBuffer Staging;
	void* StagingPtr = nullptr;
	VkDeviceSize StagingUsed = 0;
	cr::Array<cr::Function<void()>> Deletions; // run once the GPU finished this frame
	bool Timed = false;                        // this frame wrote its pair of timestamps
};

// The attachments of the current pass, kept so the pass can be suspended and resumed.
struct ActivePass
{
	cr::Array<VkImageView> Colors;
	cr::Array<VkFormat> ColorFormats;
	VkImageView Depth = VK_NULL_HANDLE;
	VkFormat DepthFormat = VK_FORMAT_UNDEFINED;
	VkExtent2D Extent{};
	bool ClearColor = false, ClearDepth = false;
	VkClearColorValue Color{};
	f32 ClearDepthValue = 1.0f;
	cr::Array<FramebufferAttachment> Textures; // attachments to transition back at EndPass
	bool Backbuffer = false;
};

struct SlotBinding
{
	u32 Id = 0;      // buffer or texture id
	u32 Sampler = 0; // textures
	VkDeviceSize Offset = 0, Size = 0;
	i32 Mip = 0;
};

VkImageAspectFlags AspectOf(VkFormat inF)
{
	if (inF == VK_FORMAT_D32_SFLOAT)
	{
		return VK_IMAGE_ASPECT_DEPTH_BIT;
	}
	if (HasStencil(inF))
	{
		return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
	}
	return VK_IMAGE_ASPECT_COLOR_BIT;
}

// Coarse but always-correct barrier: everything before -> everything after.
void FullBarrier(VkCommandBuffer inCmd)
{
	VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
	barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
	barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
	dep.memoryBarrierCount = 1;
	dep.pMemoryBarriers = &barrier;
	vkCmdPipelineBarrier2(inCmd, &dep);
}

void ImageBarrier(VkCommandBuffer inCmd,
                  VkImage inImage,
                  VkImageAspectFlags inAspect,
                  VkImageLayout inFrom,
                  VkImageLayout inTo,
                  u32 inBaseMip = 0,
                  u32 inMipCount = VK_REMAINING_MIP_LEVELS,
                  u32 inBaseLayer = 0,
                  u32 inLayerCount = VK_REMAINING_ARRAY_LAYERS)
{
	VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
	barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
	barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	barrier.oldLayout = inFrom;
	barrier.newLayout = inTo;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = inImage;
	barrier.subresourceRange = {inAspect, inBaseMip, inMipCount, inBaseLayer, inLayerCount};
	VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &barrier;
	vkCmdPipelineBarrier2(inCmd, &dep);
}

class VulkanDevice final : public IRenderDevice
{
public:
	GraphicsApi RequiredApi() const override { return GraphicsApi::eVULKAN; }
	const DeviceCaps& Caps() const override { return CapsInfo; }
	cr::String ShaderLanguage() const override { return "glsl"; } // compiled to SPIR-V at runtime
	cr::Int2 BackbufferSize() const override { return Window->GetFramebufferSize(); }

	bool Init(IWindow& inWindow, const DeviceOptions& inOptions) override
	{
		Window = &inWindow;
		Vsync = inOptions.Vsync;
		if (!Ctx.Create(inWindow, inOptions))
		{
			return false;
		}
		DebugNames = Ctx.Messenger != VK_NULL_HANDLE;

		// One descriptor set layout for everything.
		static_assert(kUNIFORM_SLOTS + kTEXTURE_SLOTS + kSTORAGE_BUFFER_SLOTS + kIMAGE_SLOTS <= 32, "the guaranteed maxPushDescriptors");
		cr::Array<VkDescriptorSetLayoutBinding> bindings;
		auto addRange = [&](u32 inBase, u32 inCount, VkDescriptorType inType)
		{
			for (u32 i = 0; i < inCount; ++i)
			{
				bindings.push_back({inBase + i, inType, 1, VK_SHADER_STAGE_ALL, nullptr});
			}
		};
		addRange(kUNIFORM_BINDING_BASE, kUNIFORM_SLOTS, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
		addRange(kTEXTURE_BINDING_BASE, kTEXTURE_SLOTS, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
		addRange(kSTORAGE_BUFFER_BINDING_BASE, kSTORAGE_BUFFER_SLOTS, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
		addRange(kIMAGE_BINDING_BASE, kIMAGE_SLOTS, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
		VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
		setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
		setInfo.bindingCount = u32(bindings.size());
		setInfo.pBindings = bindings.data();
		if (!VK_CHECK(vkCreateDescriptorSetLayout(Ctx.Device, &setInfo, nullptr, &SetLayout)))
		{
			return false;
		}
		VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
		layoutInfo.setLayoutCount = 1;
		layoutInfo.pSetLayouts = &SetLayout;
		if (!VK_CHECK(vkCreatePipelineLayout(Ctx.Device, &layoutInfo, nullptr, &PipelineLayout)))
		{
			return false;
		}

		VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
		poolInfo.queueFamilyIndex = Ctx.QueueFamily;
		poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
		for (Frame& f : Frames)
		{
			VK_CHECK(vkCreateCommandPool(Ctx.Device, &poolInfo, nullptr, &f.Pool));
			f.Cmd = AllocateCommandBuffer(f.Pool);
			VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
			fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
			VK_CHECK(vkCreateFence(Ctx.Device, &fenceInfo, nullptr, &f.Fence));
			VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
			VK_CHECK(vkCreateSemaphore(Ctx.Device, &semInfo, nullptr, &f.ImageAcquired));
			f.Staging = CreateHostBuffer(kSTAGING_SIZE, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, &f.StagingPtr);
		}
		VK_CHECK(vkCreateCommandPool(Ctx.Device, &poolInfo, nullptr, &UploadPool));
		UploadCmd = AllocateCommandBuffer(UploadPool);
		VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		VK_CHECK(vkCreateFence(Ctx.Device, &fenceInfo, nullptr, &UploadFence));

		cr::Int2 size = inWindow.GetFramebufferSize();
		if (!CreateSwapchain(u32(size.x), u32(size.y)))
		{
			return false;
		}

		CapsInfo.ApiName = "Vulkan";
		CapsInfo.DeviceName = Ctx.Properties.deviceName;
		CapsInfo.Rasterization = true;
		CapsInfo.ComputeShaders = true;
		CapsInfo.MaxTextureSize = i32(Ctx.Properties.limits.maxImageDimension2D);
		Timer.Create(Ctx.PhysicalDevice, Ctx.Device, Ctx.QueueFamily, kFRAMES_IN_FLIGHT);
		return true;
	}

	void Shutdown() override
	{
		if (!Ctx.Device)
		{
			Ctx.Destroy(); // Init failed after the instance/surface were created
			return;
		}
		vkDeviceWaitIdle(Ctx.Device);
		for (Frame& f : Frames)
		{
			RunDeletions(f);
		}

		Buffers.ForEach([&](VulkanBuffer& inB) { vmaDestroyBuffer(Ctx.Allocator, inB.Buffer, inB.Allocation); });
		Textures.ForEach([&](VulkanTexture& inT) { DestroyTextureObjects(inT); });
		Samplers.ForEach([&](VkSampler& inS) { vkDestroySampler(Ctx.Device, inS, nullptr); });
		Shaders.ForEach([&](VulkanShader& inS) { DestroyShaderObjects(inS); });
		Pipelines.ForEach([&](VulkanPipeline& inP) { DestroyPipelineObjects(inP); });
		Framebuffers.ForEach([&](VulkanFramebuffer& inF) { DestroyFramebufferObjects(inF); });
		Buffers.Clear();
		Textures.Clear();
		Samplers.Clear();
		Shaders.Clear();
		Pipelines.Clear();
		Framebuffers.Clear();

		for (Frame& f : Frames)
		{
			vmaDestroyBuffer(Ctx.Allocator, f.Staging.Buffer, f.Staging.Allocation);
			vkDestroyCommandPool(Ctx.Device, f.Pool, nullptr);
			vkDestroyFence(Ctx.Device, f.Fence, nullptr);
			vkDestroySemaphore(Ctx.Device, f.ImageAcquired, nullptr);
			f = {};
		}
		if (Readback.Buffer)
		{
			vmaDestroyBuffer(Ctx.Allocator, Readback.Buffer, Readback.Allocation);
		}
		Readback = {};
		vkDestroyCommandPool(Ctx.Device, UploadPool, nullptr);
		vkDestroyFence(Ctx.Device, UploadFence, nullptr);
		Timer.Destroy(Ctx.Device);
		DestroySwapchain();
		vkDestroyPipelineLayout(Ctx.Device, PipelineLayout, nullptr);
		vkDestroyDescriptorSetLayout(Ctx.Device, SetLayout, nullptr);
		Ctx.Destroy();
		if (VulkanContext::SValidationMessages > 0)
		{
			LogWarning("Vulkan: {} validation messages were reported", VulkanContext::SValidationMessages);
		}
	}

	// --- Buffers ---------------------------------------------------------------------------------

	BufferHandle CreateBuffer(const BufferDesc& inDesc) override
	{
		VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		switch (inDesc.Type)
		{
		case BufferType::eVERTEX:
			usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
			break;
		case BufferType::eINDEX:
			usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
			break;
		case BufferType::eUNIFORM:
			usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
			break;
		case BufferType::eSTORAGE:
			usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
			break;
		}
		VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
		info.size = cr::Max<VkDeviceSize>(inDesc.Size, 4);
		info.usage = usage;
		VmaAllocationCreateInfo alloc{};
		alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		VulkanBuffer buffer;
		buffer.Size = info.size;
		if (!VK_CHECK(vmaCreateBuffer(Ctx.Allocator, &info, &alloc, &buffer.Buffer, &buffer.Allocation, nullptr)))
		{
			return {};
		}
		SetName(VK_OBJECT_TYPE_BUFFER, u64(buffer.Buffer), inDesc.DebugName);
		BufferHandle handle{Buffers.Add(buffer)};
		if (inDesc.Data)
		{
			UpdateBuffer(handle, inDesc.Data, inDesc.Size, 0);
		}
		return handle;
	}

	void UpdateBuffer(BufferHandle inHandle, const void* inData, usize inSize, usize inOffset) override
	{
		VulkanBuffer* b = Buffers.Get(inHandle.Id);
		if (!b || inSize == 0)
		{
			return;
		}
		Staging staging = AllocateStaging(inSize);
		cr::MemCopy(staging.Ptr, inData, inSize);
		VkBuffer dst = b->Buffer;
		RecordTransfer(
			[&](VkCommandBuffer inCmd)
			{
				VkBufferCopy region{staging.Offset, inOffset, inSize};
				FullBarrier(inCmd); // earlier draws may still read the old contents
				vkCmdCopyBuffer(inCmd, staging.Buffer, dst, 1, &region);
				FullBarrier(inCmd);
			});
	}

	void DestroyBuffer(BufferHandle inHandle) override
	{
		if (VulkanBuffer* b = Buffers.Get(inHandle.Id))
		{
			Defer([this, buffer = *b] { vmaDestroyBuffer(Ctx.Allocator, buffer.Buffer, buffer.Allocation); });
		}
		Buffers.Remove(inHandle.Id);
	}

	// --- Textures --------------------------------------------------------------------------------

	TextureHandle CreateTexture(const TextureDesc& inDesc) override
	{
		VulkanTexture tex;
		tex.Desc = inDesc;
		tex.Desc.Data = nullptr;
		if (tex.Desc.MipLevels <= 0)
		{
			tex.Desc.MipLevels = i32(cr::BitWidth(u32(cr::Max(inDesc.Width, inDesc.Height))));
		}
		tex.Format = ToVk(inDesc.Format, Ctx.DepthStencilFormat);
		const bool depth = IsDepthFormat(inDesc.Format);
		const bool cube = inDesc.Type == TextureType::eCUBE;
		const u32 layers = cube ? 6 : u32(cr::Max(1, inDesc.Layers));

		VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
		info.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
		info.imageType = VK_IMAGE_TYPE_2D;
		info.format = tex.Format;
		info.extent = {u32(inDesc.Width), u32(inDesc.Height), 1};
		info.mipLevels = u32(tex.Desc.MipLevels);
		info.arrayLayers = layers;
		info.samples = VK_SAMPLE_COUNT_1_BIT;
		info.tiling = VK_IMAGE_TILING_OPTIMAL;
		info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		if (HasUsage(inDesc.Usage, TextureUsage::eSAMPLED))
		{
			info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
		}
		if (HasUsage(inDesc.Usage, TextureUsage::eSTORAGE))
		{
			info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
		}
		if (HasUsage(inDesc.Usage, TextureUsage::eRENDER_TARGET))
		{
			info.usage |= depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
		}
		VmaAllocationCreateInfo alloc{};
		alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		if (!VK_CHECK(vmaCreateImage(Ctx.Allocator, &info, &alloc, &tex.Image, &tex.Allocation, nullptr)))
		{
			return {};
		}

		VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
		view.image = tex.Image;
		view.viewType = cube                                        ? VK_IMAGE_VIEW_TYPE_CUBE
		                : inDesc.Type == TextureType::eTEX2_D_ARRAY ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
		                                                            : VK_IMAGE_VIEW_TYPE_2D;
		view.format = tex.Format;
		// Sampling a depth/stencil image reads depth only.
		view.subresourceRange = {VkImageAspectFlags(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT),
		                         0,
		                         VK_REMAINING_MIP_LEVELS,
		                         0,
		                         VK_REMAINING_ARRAY_LAYERS};
		VK_CHECK(vkCreateImageView(Ctx.Device, &view, nullptr, &tex.View));

		tex.RestLayout = (HasUsage(inDesc.Usage, TextureUsage::eSTORAGE))   ? VK_IMAGE_LAYOUT_GENERAL
		                 : (HasUsage(inDesc.Usage, TextureUsage::eSAMPLED)) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
		                                                                    : VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
		SetName(VK_OBJECT_TYPE_IMAGE, u64(tex.Image), inDesc.DebugName);

		RecordTransfer([&](VkCommandBuffer inCmd)
		               { ImageBarrier(inCmd, tex.Image, AspectOf(tex.Format), VK_IMAGE_LAYOUT_UNDEFINED, tex.RestLayout); });
		TextureHandle handle{Textures.Add(tex)};
		if (inDesc.Data)
		{
			UpdateTexture(handle, inDesc.Data, 0, 0);
		}
		return handle;
	}

	void UpdateTexture(TextureHandle inHandle, const void* inData, i32 inMip, i32 inLayer) override
	{
		VulkanTexture* tex = Textures.Get(inHandle.Id);
		if (!tex)
		{
			return;
		}
		const u32 texel = TexelSize(tex->Desc.Format);
		if (texel == 0 || HasStencil(tex->Format))
		{
			LogError("Vulkan: UpdateTexture does not support the format of '{}'", tex->Desc.DebugName);
			return;
		}
		const u32 w = u32(cr::Max(1, tex->Desc.Width >> inMip));
		const u32 h = u32(cr::Max(1, tex->Desc.Height >> inMip));
		const usize size = usize(w) * h * texel;
		Staging staging = AllocateStaging(size);
		cr::MemCopy(staging.Ptr, inData, size);
		const VulkanTexture t = *tex;
		RecordTransfer(
			[&](VkCommandBuffer inCmd)
			{
				const VkImageAspectFlags aspect = AspectOf(t.Format);
				ImageBarrier(inCmd, t.Image, aspect, t.RestLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
				VkBufferImageCopy region{};
				region.bufferOffset = staging.Offset;
				region.imageSubresource = {aspect, u32(inMip), u32(inLayer), 1};
				region.imageExtent = {w, h, 1};
				vkCmdCopyBufferToImage(inCmd, staging.Buffer, t.Image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
				ImageBarrier(inCmd, t.Image, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, t.RestLayout);
			});
	}

	void GenerateMips(TextureHandle inHandle) override
	{
		VulkanTexture* tex = Textures.Get(inHandle.Id);
		if (!tex || tex->Desc.MipLevels <= 1)
		{
			return;
		}
		VkFormatProperties props;
		vkGetPhysicalDeviceFormatProperties(Ctx.PhysicalDevice, tex->Format, &props);
		if (!(props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
		{
			LogWarning("Vulkan: cannot generate mips for '{}' (format not filterable)", tex->Desc.DebugName);
			return;
		}
		const VulkanTexture t = *tex;
		const u32 layers = t.Desc.Type == TextureType::eCUBE ? 6u : u32(cr::Max(1, t.Desc.Layers));
		RecordTransfer(
			[&](VkCommandBuffer inCmd)
			{
				const VkImageAspectFlags aspect = AspectOf(t.Format);
				ImageBarrier(inCmd, t.Image, aspect, t.RestLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
				i32 w = t.Desc.Width, h = t.Desc.Height;
				for (i32 mip = 1; mip < t.Desc.MipLevels; ++mip)
				{
					ImageBarrier(inCmd, t.Image, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, u32(mip - 1), 1);
					const i32 nw = cr::Max(1, w / 2), nh = cr::Max(1, h / 2);
					VkImageBlit blit{};
					blit.srcSubresource = {aspect, u32(mip - 1), 0, layers};
					blit.srcOffsets[1] = {w, h, 1};
					blit.dstSubresource = {aspect, u32(mip), 0, layers};
					blit.dstOffsets[1] = {nw, nh, 1};
					vkCmdBlitImage(inCmd,
					               t.Image,
					               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
					               t.Image,
					               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					               1,
					               &blit,
					               VK_FILTER_LINEAR);
					w = nw;
					h = nh;
				}
				ImageBarrier(inCmd, t.Image, aspect, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.RestLayout, 0, u32(t.Desc.MipLevels - 1));
				ImageBarrier(inCmd, t.Image, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, t.RestLayout, u32(t.Desc.MipLevels - 1), 1);
			});
	}

	void DestroyTexture(TextureHandle inHandle) override
	{
		if (VulkanTexture* t = Textures.Get(inHandle.Id))
		{
			Defer([this, tex = *t] { DestroyTextureObjects(tex); });
		}
		Textures.Remove(inHandle.Id);
	}

	SamplerHandle CreateSampler(const SamplerDesc& inDesc) override
	{
		VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
		info.magFilter = inDesc.MagFilter == Filter::eLINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
		info.minFilter = inDesc.MinFilter == Filter::eLINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
		info.mipmapMode = inDesc.MinFilter == Filter::eLINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
		info.addressModeU = info.addressModeV = info.addressModeW = ToVk(inDesc.Address);
		info.maxLod = inDesc.Mipmaps ? VK_LOD_CLAMP_NONE : 0.0f; // GL_LINEAR (no mipmaps) samples mip 0 only
		if (Ctx.Anisotropy && inDesc.MaxAnisotropy > 1.0f)
		{
			info.anisotropyEnable = VK_TRUE;
			info.maxAnisotropy = cr::Min(inDesc.MaxAnisotropy, Ctx.Properties.limits.maxSamplerAnisotropy);
		}
		info.compareEnable = inDesc.Compare;
		info.compareOp = ToVk(inDesc.CompareFunc);
		// shortcut: only the three standard border colors; custom ones need VK_EXT_custom_border_color.
		const cr::Float4& c = inDesc.BorderColor;
		info.borderColor = c == cr::Float4(0.0f)               ? VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK
		                   : cr::Float3(c) == cr::Float3(0.0f) ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
		                                                       : VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
		VkSampler sampler = VK_NULL_HANDLE;
		if (!VK_CHECK(vkCreateSampler(Ctx.Device, &info, nullptr, &sampler)))
		{
			return {};
		}
		return {Samplers.Add(sampler)};
	}

	void DestroySampler(SamplerHandle inHandle) override
	{
		if (VkSampler* s = Samplers.Get(inHandle.Id))
		{
			Defer([this, sampler = *s] { vkDestroySampler(Ctx.Device, sampler, nullptr); });
		}
		Samplers.Remove(inHandle.Id);
	}

	// --- Shaders and pipelines -------------------------------------------------------------------

	ShaderHandle CreateShader(const ShaderDesc& inDesc) override
	{
		VulkanShader shader;
		shader.Name = inDesc.DebugName;
		auto module = [&](const cr::String& inSource, ShaderStage inStage) -> VkShaderModule
		{
			cr::Array<u32>* inputs = inStage == ShaderStage::eVERTEX ? &shader.VertexInputs : nullptr;
			cr::Array<u32> spirv = CompileGlsl(inSource, inStage, inDesc.DebugName, inputs);
			if (spirv.empty())
			{
				return VK_NULL_HANDLE;
			}
			VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
			info.codeSize = spirv.size() * sizeof(u32);
			info.pCode = spirv.data();
			VkShaderModule m = VK_NULL_HANDLE;
			VK_CHECK(vkCreateShaderModule(Ctx.Device, &info, nullptr, &m));
			return m;
		};
		if (!inDesc.Compute.empty())
		{
			VkShaderModule cs = module(inDesc.Compute, ShaderStage::eCOMPUTE);
			if (!cs)
			{
				return {};
			}
			VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
			info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cs, "main", nullptr};
			info.layout = PipelineLayout;
			VkResult result = vkCreateComputePipelines(Ctx.Device, VK_NULL_HANDLE, 1, &info, nullptr, &shader.Compute);
			vkDestroyShaderModule(Ctx.Device, cs, nullptr);
			if (!VK_CHECK(result))
			{
				return {};
			}
		}
		else
		{
			shader.Vertex = module(inDesc.Vertex, ShaderStage::eVERTEX);
			shader.Fragment = module(inDesc.Fragment, ShaderStage::eFRAGMENT);
			if (!shader.Vertex || !shader.Fragment)
			{
				DestroyShaderObjects(shader);
				return {};
			}
		}
		return {Shaders.Add(shader)};
	}

	void DestroyShader(ShaderHandle inHandle) override
	{
		if (VulkanShader* s = Shaders.Get(inHandle.Id))
		{
			Defer([this, shader = *s] { DestroyShaderObjects(shader); });
		}
		Shaders.Remove(inHandle.Id);
	}

	PipelineHandle CreatePipeline(const PipelineDesc& inDesc) override
	{
		const VulkanShader* shader = Shaders.Get(inDesc.Shader.Id);
		if (!shader || !shader->Vertex)
		{
			LogError("Vulkan: pipeline '{}' has no valid graphics shader", inDesc.DebugName);
			return {};
		}
		// The VkPipeline itself is created at the first draw, when the attachment formats are known.
		return {Pipelines.Add({inDesc, {}})};
	}

	void DestroyPipeline(PipelineHandle inHandle) override
	{
		if (VulkanPipeline* p = Pipelines.Get(inHandle.Id))
		{
			Defer([this, pipeline = *p] { DestroyPipelineObjects(pipeline); });
		}
		Pipelines.Remove(inHandle.Id);
	}

	FramebufferHandle CreateFramebuffer(const FramebufferDesc& inDesc) override
	{
		VulkanFramebuffer fb;
		auto attach = [&](TextureHandle inHandle, i32 inLayer) -> FramebufferAttachment
		{
			VulkanTexture* tex = Textures.Get(inHandle.Id);
			if (!tex || !(HasUsage(tex->Desc.Usage, TextureUsage::eRENDER_TARGET)))
			{
				LogError("Framebuffer '{}': attachment is not a render target texture", inDesc.DebugName);
				return {};
			}
			VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
			info.image = tex->Image;
			const bool array = tex->Desc.Type != TextureType::eTEX2_D && inLayer < 0;
			info.viewType = array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
			info.format = tex->Format;
			info.subresourceRange = {AspectOf(tex->Format), 0, 1, u32(cr::Max(inLayer, 0)), inLayer >= 0 ? 1u : VK_REMAINING_ARRAY_LAYERS};
			FramebufferAttachment a{inHandle.Id, VK_NULL_HANDLE, inLayer};
			VK_CHECK(vkCreateImageView(Ctx.Device, &info, nullptr, &a.View));
			fb.Width = u32(tex->Desc.Width);
			fb.Height = u32(tex->Desc.Height);
			return a;
		};
		for (TextureHandle color : inDesc.Colors)
		{
			fb.Colors.push_back(attach(color, -1));
			if (!fb.Colors.back().View)
			{
				DestroyFramebufferObjects(fb);
				return {};
			}
		}
		if (inDesc.Depth)
		{
			fb.Depth = attach(inDesc.Depth, inDesc.DepthLayer);
			if (!fb.Depth.View)
			{
				DestroyFramebufferObjects(fb);
				return {};
			}
		}
		return {Framebuffers.Add(fb)};
	}

	void DestroyFramebuffer(FramebufferHandle inHandle) override
	{
		if (VulkanFramebuffer* f = Framebuffers.Get(inHandle.Id))
		{
			Defer([this, fb = *f] { DestroyFramebufferObjects(fb); });
		}
		Framebuffers.Remove(inHandle.Id);
	}

	// --- Frame -----------------------------------------------------------------------------------

	void BeginFrame() override
	{
		Frame& f = Frames[FrameIndex];
		vkWaitForFences(Ctx.Device, 1, &f.Fence, VK_TRUE, UINT64_MAX);
		RunDeletions(f);
		f.StagingUsed = 0;
		if (f.Timed) // the fence says its timestamps are there
		{
			GpuMs = Timer.Read(Ctx.Device, FrameIndex);
			f.Timed = false;
		}

		// Recreate the swapchain when the window size changed or presenting reported it out of date.
		cr::Int2 size = Window->GetFramebufferSize();
		if (size.x > 0 && size.y > 0 && (SwapchainDirty || u32(size.x) != SwapchainRequested.width || u32(size.y) != SwapchainRequested.height))
		{
			vkDeviceWaitIdle(Ctx.Device);
			if (!CreateSwapchain(u32(size.x), u32(size.y)))
			{
				SwapchainDirty = true; // retry next frame
			}
		}

		// No image (minimized window, failed swapchain): the frame still runs, back buffer passes are skipped.
		ImageIndex = UINT32_MAX;
		WaitForImage = false;
		SkipPass = false;
		if (size.x > 0 && size.y > 0 && Swapchain.Swapchain && Depth.Image)
		{
			VkResult r = vkAcquireNextImageKHR(Ctx.Device, Swapchain.Swapchain, UINT64_MAX, f.ImageAcquired, VK_NULL_HANDLE, &ImageIndex);
			if (r == VK_ERROR_OUT_OF_DATE_KHR || r < 0)
			{
				if (r != VK_ERROR_OUT_OF_DATE_KHR)
				{
					VK_CHECK(r);
				}
				SwapchainDirty = true;
				ImageIndex = UINT32_MAX;
			}
			else
			{
				WaitForImage = true;
				if (r == VK_SUBOPTIMAL_KHR)
				{
					SwapchainDirty = true;
				}
			}
		}

		vkResetCommandPool(Ctx.Device, f.Pool, 0);
		BeginCommandBuffer(f.Cmd);
		Recording = true;
		Timer.Reset(f.Cmd, FrameIndex);
		if (ImageIndex != UINT32_MAX)
		{
			// The previous contents are not needed (as after a GL swap).
			ImageBarrier(f.Cmd, Swapchain.Images[ImageIndex], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL);
			ImageBarrier(f.Cmd, Depth.Image, AspectOf(Depth.Format), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL);
		}
	}

	void EndFrame() override
	{
		if (!Recording)
		{
			return;
		}
		if (Pass)
		{
			EndPass();
		}
		Frame& f = Frames[FrameIndex];
		if (ImageIndex != UINT32_MAX)
		{
			ImageBarrier(f.Cmd,
			             Swapchain.Images[ImageIndex],
			             VK_IMAGE_ASPECT_COLOR_BIT,
			             VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
			             VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
		}
		const bool present = ImageIndex != UINT32_MAX;
		Submit(present);
		Recording = false;

		if (present)
		{
			VkPresentInfoKHR info{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
			info.waitSemaphoreCount = 1;
			info.pWaitSemaphores = &Swapchain.RenderFinished[ImageIndex];
			info.swapchainCount = 1;
			info.pSwapchains = &Swapchain.Swapchain;
			info.pImageIndices = &ImageIndex;
			VkResult r = vkQueuePresentKHR(Ctx.Queue, &info);
			if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
			{
				SwapchainDirty = true;
			}
			else
			{
				VK_CHECK(r);
			}
		}
		FrameIndex = (FrameIndex + 1) % kFRAMES_IN_FLIGHT;
		BoundPipeline = VK_NULL_HANDLE;
	}

	void BeginGpuTimer() override
	{
		if (Recording)
		{
			Timer.Begin(CurrentCmd(), FrameIndex);
		}
	}

	void EndGpuTimer() override
	{
		if (Recording && Timer.Pool)
		{
			Timer.End(CurrentCmd(), FrameIndex);
			Frames[FrameIndex].Timed = true;
		}
	}

	f32 GpuTimeMs() const override { return GpuMs; }

	void BeginPass(const PassDesc& inPass) override
	{
		if (!Recording)
		{
			LogError("Vulkan: BeginPass outside BeginFrame/EndFrame");
			return;
		}
		if (Pass)
		{
			EndPass();
		}
		SkipPass = false;
		VkCommandBuffer cmd = CurrentCmd();
		ActivePass p;
		p.ClearColor = inPass.ClearColor;
		p.ClearDepth = inPass.ClearDepth;
		p.Color = {{inPass.Color.r, inPass.Color.g, inPass.Color.b, inPass.Color.a}};
		p.ClearDepthValue = inPass.Depth;

		if (VulkanFramebuffer* fb = Framebuffers.Get(inPass.Framebuffer.Id))
		{
			auto use = [&](const FramebufferAttachment& inA, bool inIsDepth)
			{
				VulkanTexture* tex = Textures.Get(inA.Texture);
				if (!tex)
				{
					return;
				}
				ImageBarrier(cmd,
				             tex->Image,
				             AspectOf(tex->Format),
				             tex->RestLayout,
				             VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
				             0,
				             1,
				             u32(cr::Max(inA.Layer, 0)),
				             inA.Layer >= 0 ? 1u : VK_REMAINING_ARRAY_LAYERS);
				p.Textures.push_back(inA);
				if (inIsDepth)
				{
					p.Depth = inA.View;
					p.DepthFormat = tex->Format;
				}
				else
				{
					p.Colors.push_back(inA.View);
					p.ColorFormats.push_back(tex->Format);
				}
			};
			for (const FramebufferAttachment& a : fb->Colors)
			{
				use(a, false);
			}
			if (fb->Depth.View)
			{
				use(fb->Depth, true);
			}
			p.Extent = {fb->Width, fb->Height};
		}
		else
		{
			if (ImageIndex == UINT32_MAX)
			{
				SkipPass = true; // nothing to render into this frame
				return;
			}
			FullBarrier(cmd); // previous back buffer pass writes
			p.Backbuffer = true;
			p.Colors = {Swapchain.Views[ImageIndex]};
			p.ColorFormats = {Swapchain.Format};
			p.Depth = Depth.View;
			p.DepthFormat = Depth.Format;
			p.Extent = Swapchain.Extent;
		}

		Pass = cr::Move(p);
		if (DebugNames && !inPass.DebugName.empty())
		{
			VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
			label.pLabelName = inPass.DebugName.c_str();
			vkCmdBeginDebugUtilsLabelEXT(cmd, &label);
			InLabel = true;
		}
		BeginRendering(false);

		// GL viewport: origin bottom-left. The back buffer is flipped (negative height) so the image
		// is upright; offscreen targets keep GL's bottom-up rows. Winding flips with the viewport.
		const Viewport& vp = inPass.ViewRect;
		const f32 w = f32(vp.Width > 0 ? vp.Width : i32(Pass->Extent.width));
		const f32 h = f32(vp.Height > 0 ? vp.Height : i32(Pass->Extent.height));
		VkViewport viewport{f32(vp.X), f32(vp.Y), w, h, 0.0f, 1.0f};
		if (Pass->Backbuffer)
		{
			viewport.y = f32(Pass->Extent.height) - f32(vp.Y);
			viewport.height = -h;
		}
		vkCmdSetViewport(cmd, 0, 1, &viewport);
		VkRect2D scissor{{0, 0}, Pass->Extent}; // GL: scissor test off
		vkCmdSetScissor(cmd, 0, 1, &scissor);
		BoundPipeline = VK_NULL_HANDLE;
		BindingsDirty = true;
	}

	void SetScissor(i32 inX, i32 inY, i32 inWidth, i32 inHeight) override
	{
		if (!Pass)
		{
			return;
		}
		// Rows as in BeginPass: the back buffer is stored top first, offscreen targets bottom-up.
		const i32 top = Pass->Backbuffer ? i32(Pass->Extent.height) - (inY + inHeight) : inY;
		const VkRect2D scissor{{inX, top}, {u32(inWidth), u32(inHeight)}};
		vkCmdSetScissor(CurrentCmd(), 0, 1, &scissor);
	}

	void EndPass() override
	{
		if (SkipPass)
		{
			SkipPass = false;
			return;
		}
		if (!Pass)
		{
			return;
		}
		VkCommandBuffer cmd = CurrentCmd();
		vkCmdEndRendering(cmd);
		for (const FramebufferAttachment& a : Pass->Textures)
		{
			if (VulkanTexture* tex = Textures.Get(a.Texture))
			{
				ImageBarrier(cmd,
				             tex->Image,
				             AspectOf(tex->Format),
				             VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
				             tex->RestLayout,
				             0,
				             1,
				             u32(cr::Max(a.Layer, 0)),
				             a.Layer >= 0 ? 1u : VK_REMAINING_ARRAY_LAYERS);
			}
		}
		if (InLabel)
		{
			vkCmdEndDebugUtilsLabelEXT(cmd);
		}
		InLabel = false;
		Pass.reset();
	}

	// --- Commands --------------------------------------------------------------------------------

	void SetPipeline(PipelineHandle inHandle) override
	{
		PipelineId = inHandle.Id;
		BoundPipeline = VK_NULL_HANDLE; // resolved at the next draw
	}

	void SetVertexBuffer(BufferHandle inHandle, usize inOffset) override
	{
		if (!Recording)
		{
			return;
		}
		if (VulkanBuffer* b = Buffers.Get(inHandle.Id))
		{
			VkDeviceSize o = inOffset;
			vkCmdBindVertexBuffers(CurrentCmd(), 0, 1, &b->Buffer, &o);
		}
	}

	void SetIndexBuffer(BufferHandle inHandle, IndexType inType, usize inOffset) override
	{
		if (!Recording)
		{
			return;
		}
		if (VulkanBuffer* b = Buffers.Get(inHandle.Id))
		{
			vkCmdBindIndexBuffer(CurrentCmd(), b->Buffer, inOffset, inType == IndexType::eU_INT32 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
		}
	}

	void BindUniformBuffer(u32 inSlot, BufferHandle inBuffer, usize inOffset, usize inSize) override
	{
		Bind(Uniforms, inSlot, {inBuffer.Id, 0, inOffset, inSize});
	}

	void BindStorageBuffer(u32 inSlot, BufferHandle inBuffer, usize inOffset, usize inSize) override
	{
		Bind(StorageBuffers, inSlot, {inBuffer.Id, 0, inOffset, inSize});
	}

	void BindTexture(u32 inSlot, TextureHandle inTexture, SamplerHandle inSampler) override { Bind(Sampled, inSlot, {inTexture.Id, inSampler.Id}); }

	void BindImage(u32 inSlot, TextureHandle inTexture, i32 inMip, bool /*write*/) override { Bind(Images, inSlot, {inTexture.Id, 0, 0, 0, inMip}); }

	void Draw(u32 inVertexCount, u32 inFirstVertex, u32 inInstanceCount) override
	{
		if (!PrepareDraw())
		{
			return;
		}
		vkCmdDraw(CurrentCmd(), inVertexCount, inInstanceCount, inFirstVertex, 0);
	}

	void DrawIndexed(u32 inIndexCount, u32 inFirstIndex, i32 inBaseVertex, u32 inInstanceCount) override
	{
		if (!PrepareDraw())
		{
			return;
		}
		vkCmdDrawIndexed(CurrentCmd(), inIndexCount, inInstanceCount, inFirstIndex, inBaseVertex, 0);
	}

	void SetComputePipeline(ShaderHandle inShader) override
	{
		ComputeShader = inShader.Id;
		PipelineId = 0;
		BoundPipeline = VK_NULL_HANDLE;
	}

	void Dispatch(u32 inX, u32 inY, u32 inZ) override
	{
		VulkanShader* shader = Shaders.Get(ComputeShader);
		if (!Recording || Pass || !shader || !shader->Compute)
		{
			LogError("Vulkan: Dispatch needs a compute shader, inside a frame and outside a pass");
			return;
		}
		VkCommandBuffer cmd = CurrentCmd();
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shader->Compute);
		PushBindings(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
		vkCmdDispatch(cmd, inX, inY, inZ);
	}

	void Barrier() override
	{
		if (Recording && !Pass)
		{
			FullBarrier(CurrentCmd());
		}
	}

	bool ReadBackbuffer(cr::Array<u8>& outRgba, i32& outWidth, i32& outHeight) override
	{
		if (!Recording || ImageIndex == UINT32_MAX)
		{
			return false;
		}
		const VkFormat format = Swapchain.Format;
		if (format != VK_FORMAT_B8G8R8A8_UNORM && format != VK_FORMAT_B8G8R8A8_SRGB && format != VK_FORMAT_R8G8B8A8_UNORM
		    && format != VK_FORMAT_R8G8B8A8_SRGB)
		{
			LogError("Vulkan: cannot read back swapchain format {}", i32(format));
			return false;
		}
		if (Pass)
		{
			EndPass();
		}
		outWidth = i32(Swapchain.Extent.width);
		outHeight = i32(Swapchain.Extent.height);
		const VkDeviceSize size = VkDeviceSize(outWidth) * outHeight * 4;
		if (Readback.Size < size)
		{
			if (Readback.Buffer)
			{
				vmaDestroyBuffer(Ctx.Allocator, Readback.Buffer, Readback.Allocation);
			}
			Readback = CreateHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &ReadbackPtr);
		}

		Frame& f = Frames[FrameIndex];
		VkImage image = Swapchain.Images[ImageIndex];
		ImageBarrier(f.Cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		VkBufferImageCopy region{};
		region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
		region.imageExtent = {Swapchain.Extent.width, Swapchain.Extent.height, 1};
		vkCmdCopyImageToBuffer(f.Cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, Readback.Buffer, 1, &region);
		ImageBarrier(f.Cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL);

		// Submit what was recorded so far, wait, then keep recording the same frame.
		Submit(false);
		vkWaitForFences(Ctx.Device, 1, &f.Fence, VK_TRUE, UINT64_MAX);
		vkResetCommandPool(Ctx.Device, f.Pool, 0);
		BeginCommandBuffer(f.Cmd);
		BoundPipeline = VK_NULL_HANDLE;

		vmaInvalidateAllocation(Ctx.Allocator, Readback.Allocation, 0, size);
		outRgba.resize(usize(size));
		cr::MemCopy(outRgba.data(), ReadbackPtr, usize(size));
		if (format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB)
		{
			for (usize i = 0; i < outRgba.size(); i += 4)
			{
				cr::Swap(outRgba[i], outRgba[i + 2]);
			}
		}
		return true;
	}

private:
	struct Staging
	{
		VkBuffer Buffer = VK_NULL_HANDLE;
		VkDeviceSize Offset = 0;
		void* Ptr = nullptr;
	};

	VkCommandBuffer CurrentCmd() const { return Frames[FrameIndex].Cmd; }

	VkCommandBuffer AllocateCommandBuffer(VkCommandPool inPool)
	{
		VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
		info.commandPool = inPool;
		info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		info.commandBufferCount = 1;
		VkCommandBuffer cmd = VK_NULL_HANDLE;
		VK_CHECK(vkAllocateCommandBuffers(Ctx.Device, &info, &cmd));
		return cmd;
	}

	static void BeginCommandBuffer(VkCommandBuffer inCmd)
	{
		VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		VK_CHECK(vkBeginCommandBuffer(inCmd, &info));
	}

	// Ends and submits the frame command buffer. The first submit of a frame waits for the swapchain
	// image; `present` signals the semaphore vkQueuePresentKHR waits on.
	void Submit(bool inPresent)
	{
		Frame& f = Frames[FrameIndex];
		VK_CHECK(vkEndCommandBuffer(f.Cmd));
		VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
		VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
		info.commandBufferCount = 1;
		info.pCommandBuffers = &f.Cmd;
		if (WaitForImage)
		{
			info.waitSemaphoreCount = 1;
			info.pWaitSemaphores = &f.ImageAcquired;
			info.pWaitDstStageMask = &waitStage;
			WaitForImage = false;
		}
		if (inPresent)
		{
			info.signalSemaphoreCount = 1;
			info.pSignalSemaphores = &Swapchain.RenderFinished[ImageIndex];
		}
		vkResetFences(Ctx.Device, 1, &f.Fence);
		VK_CHECK(vkQueueSubmit(Ctx.Queue, 1, &info, f.Fence));
	}

	// Records a transfer in order with the frame's commands, or runs it at once outside a frame.
	template<typename F>
	void RecordTransfer(F&& inRecord)
	{
		if (Recording)
		{
			VkCommandBuffer cmd = CurrentCmd();
			if (Pass)
			{
				vkCmdEndRendering(cmd); // copies are not allowed inside rendering
			}
			inRecord(cmd);
			if (Pass)
			{
				BeginRendering(true);
			}
			return;
		}
		BeginCommandBuffer(UploadCmd);
		inRecord(UploadCmd);
		VK_CHECK(vkEndCommandBuffer(UploadCmd));
		VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
		info.commandBufferCount = 1;
		info.pCommandBuffers = &UploadCmd;
		VK_CHECK(vkQueueSubmit(Ctx.Queue, 1, &info, UploadFence));
		vkWaitForFences(Ctx.Device, 1, &UploadFence, VK_TRUE, UINT64_MAX);
		vkResetFences(Ctx.Device, 1, &UploadFence);
		vkResetCommandPool(Ctx.Device, UploadPool, 0);
		for (auto& del : UploadDeletions)
		{
			del();
		}
		UploadDeletions.clear();
	}

	// Host-visible memory for one upload: from the frame's ring, else a buffer of its own.
	Staging AllocateStaging(VkDeviceSize inSize)
	{
		Frame& f = Frames[FrameIndex];
		const VkDeviceSize offset = (f.StagingUsed + 15) & ~VkDeviceSize(15);
		if (Recording && offset + inSize <= kSTAGING_SIZE)
		{
			f.StagingUsed = offset + inSize;
			return {f.Staging.Buffer, offset, static_cast<u8*>(f.StagingPtr) + offset};
		}
		void* ptr = nullptr;
		VulkanBuffer temp = CreateHostBuffer(inSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, &ptr);
		auto destroy = [this, temp] { vmaDestroyBuffer(Ctx.Allocator, temp.Buffer, temp.Allocation); };
		if (Recording)
		{
			Frames[FrameIndex].Deletions.push_back(destroy);
		}
		else
		{
			UploadDeletions.push_back(destroy); // freed after the upload submit (RecordTransfer)
		}
		return {temp.Buffer, 0, ptr};
	}

	VulkanBuffer CreateHostBuffer(VkDeviceSize inSize, VkBufferUsageFlags inUsage, bool inReadback, void** outMapped)
	{
		VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
		info.size = inSize;
		info.usage = inUsage;
		VmaAllocationCreateInfo alloc{};
		alloc.usage = VMA_MEMORY_USAGE_AUTO;
		alloc.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT
		              | (inReadback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
		VulkanBuffer buffer;
		buffer.Size = inSize;
		VmaAllocationInfo result{};
		VK_CHECK(vmaCreateBuffer(Ctx.Allocator, &info, &alloc, &buffer.Buffer, &buffer.Allocation, &result));
		*outMapped = result.pMappedData;
		return buffer;
	}

	// Destruction waits until the GPU no longer uses the object.
	void Defer(cr::Function<void()> inDestroy)
	{
		// Between frames, the last submitted frame is the one to wait for.
		const u32 frame = Recording ? FrameIndex : (FrameIndex + kFRAMES_IN_FLIGHT - 1) % kFRAMES_IN_FLIGHT;
		Frames[frame].Deletions.push_back(cr::Move(inDestroy));
	}

	static void RunDeletions(Frame& inoutFrame)
	{
		for (auto& del : inoutFrame.Deletions)
		{
			del();
		}
		inoutFrame.Deletions.clear();
	}

	void BeginRendering(bool inResume)
	{
		const ActivePass& p = *Pass;
		cr::Array<VkRenderingAttachmentInfo> colors;
		for (VkImageView view : p.Colors)
		{
			VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
			a.imageView = view;
			a.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
			a.loadOp = p.ClearColor && !inResume ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
			a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
			a.clearValue.color = p.Color;
			colors.push_back(a);
		}
		VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
		depth.imageView = p.Depth;
		depth.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
		depth.loadOp = p.ClearDepth && !inResume ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
		depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		depth.clearValue.depthStencil = {p.ClearDepthValue, 0};

		VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
		info.renderArea = {{0, 0}, p.Extent};
		info.layerCount = 1;
		info.colorAttachmentCount = u32(colors.size());
		info.pColorAttachments = colors.data();
		if (p.Depth)
		{
			info.pDepthAttachment = &depth;
			if (HasStencil(p.DepthFormat))
			{
				info.pStencilAttachment = &depth;
			}
		}
		vkCmdBeginRendering(CurrentCmd(), &info);
	}

	template<usize N>
	void Bind(cr::StaticArray<SlotBinding, N>& inoutSlots, u32 inSlot, SlotBinding inBinding)
	{
		if (inSlot >= N)
		{
			LogError("Vulkan: binding slot {} out of range (max {})", inSlot, N - 1);
			return;
		}
		inoutSlots[inSlot] = inBinding;
		BindingsDirty = true;
	}

	bool PrepareDraw()
	{
		if (SkipPass)
		{
			return false;
		}
		if (!Pass)
		{
			LogError("Vulkan: draw outside a pass");
			return false;
		}
		VkCommandBuffer cmd = CurrentCmd();
		if (!BoundPipeline)
		{
			VulkanPipeline* p = Pipelines.Get(PipelineId);
			if (!p)
			{
				return false;
			}
			BoundPipeline = GetVariant(*p);
			if (!BoundPipeline)
			{
				return false;
			}
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, BoundPipeline);
			vkCmdSetFrontFace(cmd, Pass->Backbuffer ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE);
			BindingsDirty = true;
		}
		if (BindingsDirty)
		{
			PushBindings(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
		}
		return true;
	}

	// Pushes every bound slot whose object still exists.
	void PushBindings(VkCommandBuffer inCmd, VkPipelineBindPoint inBindPoint)
	{
		cr::Array<VkWriteDescriptorSet> writes;
		cr::StaticArray<VkDescriptorBufferInfo, kUNIFORM_SLOTS + kSTORAGE_BUFFER_SLOTS> buffers{};
		cr::StaticArray<VkDescriptorImageInfo, kTEXTURE_SLOTS + kIMAGE_SLOTS> images{};
		usize bufferCount = 0, imageCount = 0;
		auto write = [&](u32 inBinding, VkDescriptorType inType) -> VkWriteDescriptorSet&
		{
			VkWriteDescriptorSet& w = writes.emplace_back(VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET});
			w.dstBinding = inBinding;
			w.descriptorCount = 1;
			w.descriptorType = inType;
			return w;
		};
		auto pushBuffers = [&](const auto& inSlots, u32 inBase, VkDescriptorType inType)
		{
			for (u32 i = 0; i < inSlots.size(); ++i)
			{
				const VulkanBuffer* b = Buffers.Get(inSlots[i].Id);
				if (!b)
				{
					continue;
				}
				VkDescriptorBufferInfo& info = buffers[bufferCount++];
				info = {b->Buffer, inSlots[i].Offset, inSlots[i].Size ? inSlots[i].Size : VK_WHOLE_SIZE};
				write(inBase + i, inType).pBufferInfo = &info;
			}
		};
		pushBuffers(Uniforms, kUNIFORM_BINDING_BASE, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
		pushBuffers(StorageBuffers, kSTORAGE_BUFFER_BINDING_BASE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
		for (u32 i = 0; i < kTEXTURE_SLOTS; ++i)
		{
			const VulkanTexture* t = Textures.Get(Sampled[i].Id);
			const VkSampler* s = Samplers.Get(Sampled[i].Sampler);
			if (!t || !s)
			{
				continue;
			}
			VkDescriptorImageInfo& info = images[imageCount++];
			info = {*s, t->View, t->RestLayout};
			write(kTEXTURE_BINDING_BASE + i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).pImageInfo = &info;
		}
		for (u32 i = 0; i < kIMAGE_SLOTS; ++i)
		{
			VulkanTexture* t = Textures.Get(Images[i].Id);
			if (!t || !(HasUsage(t->Desc.Usage, TextureUsage::eSTORAGE)))
			{
				continue;
			}
			VkDescriptorImageInfo& info = images[imageCount++];
			info = {VK_NULL_HANDLE, MipView(*t, Images[i].Mip), VK_IMAGE_LAYOUT_GENERAL};
			write(kIMAGE_BINDING_BASE + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &info;
		}
		if (!writes.empty())
		{
			vkCmdPushDescriptorSetKHR(inCmd, inBindPoint, PipelineLayout, 0, u32(writes.size()), writes.data());
		}
		BindingsDirty = false;
	}

	VkImageView MipView(VulkanTexture& inoutTexture, i32 inMip)
	{
		if (inoutTexture.MipViews.empty())
		{
			inoutTexture.MipViews.resize(usize(inoutTexture.Desc.MipLevels), VK_NULL_HANDLE);
		}
		inMip = cr::Clamp(inMip, 0, inoutTexture.Desc.MipLevels - 1);
		if (!inoutTexture.MipViews[inMip])
		{
			VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
			info.image = inoutTexture.Image;
			info.viewType = inoutTexture.Desc.Type == TextureType::eTEX2_D ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
			info.format = inoutTexture.Format;
			info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, u32(inMip), 1, 0, VK_REMAINING_ARRAY_LAYERS};
			VK_CHECK(vkCreateImageView(Ctx.Device, &info, nullptr, &inoutTexture.MipViews[inMip]));
		}
		return inoutTexture.MipViews[inMip];
	}

	// The VkPipeline of `p` for the current pass's attachment formats (created on first use).
	VkPipeline GetVariant(VulkanPipeline& inoutPipeline)
	{
		for (const PipelineVariant& v : inoutPipeline.Variants)
		{
			if (v.Colors == Pass->ColorFormats && v.Depth == Pass->DepthFormat)
			{
				return v.Pipeline;
			}
		}

		const PipelineDesc& d = inoutPipeline.Desc;
		const VulkanShader* shader = Shaders.Get(d.Shader.Id);
		if (!shader || !shader->Vertex)
		{
			return VK_NULL_HANDLE;
		}

		VkPipelineShaderStageCreateInfo stages[2] = {
			{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, shader->Vertex, "main", nullptr},
			{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, shader->Fragment, "main", nullptr},
		};

		VkVertexInputBindingDescription binding{0, d.VertexInput.Stride, VK_VERTEX_INPUT_RATE_VERTEX};
		cr::Array<VkVertexInputAttributeDescription> attributes;
		for (const VertexAttribute& a : d.VertexInput.Attributes)
		{
			if (cr::Find(shader->VertexInputs.begin(), shader->VertexInputs.end(), a.Location) != shader->VertexInputs.end())
			{
				attributes.push_back({a.Location, 0, ToVk(a.Format), a.Offset});
			}
		}
		VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
		if (!attributes.empty())
		{
			vertexInput.vertexBindingDescriptionCount = 1;
			vertexInput.pVertexBindingDescriptions = &binding;
			vertexInput.vertexAttributeDescriptionCount = u32(attributes.size());
			vertexInput.pVertexAttributeDescriptions = attributes.data();
		}

		VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
		assembly.topology = ToVk(d.Primitive);

		VkPipelineViewportDepthClipControlCreateInfoEXT clip{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
		clip.negativeOneToOne = VK_TRUE; // GL clip-space depth
		VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
		viewport.pNext = &clip;
		viewport.viewportCount = 1;
		viewport.scissorCount = 1;

		VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
		raster.polygonMode = VK_POLYGON_MODE_FILL;
		raster.cullMode = ToVk(d.Cull);
		raster.lineWidth = 1.0f;
		raster.depthBiasEnable = d.DepthBiasConstant != 0.0f || d.DepthBiasSlope != 0.0f;
		raster.depthBiasConstantFactor = d.DepthBiasConstant;
		raster.depthBiasSlopeFactor = d.DepthBiasSlope;

		VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
		multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

		VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
		depth.depthTestEnable = d.DepthTest;
		depth.depthWriteEnable = d.DepthTest && d.DepthWrite; // GL: no depth writes without the test
		depth.depthCompareOp = ToVk(d.DepthCompare);

		VkPipelineColorBlendAttachmentState blend{};
		blend.colorWriteMask = d.ColorWrite
		                           ? VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT
		                           : 0;
		if (d.Blend != BlendMode::eOPAQUE)
		{
			const bool alpha = d.Blend == BlendMode::eALPHA;
			blend.blendEnable = VK_TRUE;
			blend.srcColorBlendFactor = alpha ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_ONE;
			blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
			blend.dstColorBlendFactor = blend.dstAlphaBlendFactor = alpha ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE;
			blend.colorBlendOp = blend.alphaBlendOp = VK_BLEND_OP_ADD;
		}
		cr::Array<VkPipelineColorBlendAttachmentState> blends(Pass->ColorFormats.size(), blend);
		VkPipelineColorBlendStateCreateInfo colorBlend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
		colorBlend.attachmentCount = u32(blends.size());
		colorBlend.pAttachments = blends.data();

		const VkDynamicState dynamics[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_FRONT_FACE};
		VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
		dynamic.dynamicStateCount = u32(cr::Size(dynamics));
		dynamic.pDynamicStates = dynamics;

		VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
		rendering.colorAttachmentCount = u32(Pass->ColorFormats.size());
		rendering.pColorAttachmentFormats = Pass->ColorFormats.data();
		rendering.depthAttachmentFormat = Pass->DepthFormat;
		if (HasStencil(Pass->DepthFormat))
		{
			rendering.stencilAttachmentFormat = Pass->DepthFormat;
		}

		VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
		info.pNext = &rendering;
		info.stageCount = 2;
		info.pStages = stages;
		info.pVertexInputState = &vertexInput;
		info.pInputAssemblyState = &assembly;
		info.pViewportState = &viewport;
		info.pRasterizationState = &raster;
		info.pMultisampleState = &multisample;
		info.pDepthStencilState = &depth;
		info.pColorBlendState = &colorBlend;
		info.pDynamicState = &dynamic;
		info.layout = PipelineLayout;
		PipelineVariant variant{Pass->ColorFormats, Pass->DepthFormat, VK_NULL_HANDLE};
		if (!VK_CHECK(vkCreateGraphicsPipelines(Ctx.Device, VK_NULL_HANDLE, 1, &info, nullptr, &variant.Pipeline)))
		{
			LogError("Vulkan: could not create pipeline '{}'", d.DebugName);
			return VK_NULL_HANDLE;
		}
		SetName(VK_OBJECT_TYPE_PIPELINE, u64(variant.Pipeline), d.DebugName);
		inoutPipeline.Variants.push_back(variant);
		return variant.Pipeline;
	}

	bool CreateSwapchain(u32 inWidth, u32 inHeight)
	{
		// On failure the old swapchain and depth buffer stay usable.
		if (!Swapchain.Create(Ctx, inWidth, inHeight, Vsync))
		{
			return false;
		}
		SwapchainDirty = false;
		SwapchainRequested = {inWidth, inHeight};
		DestroyTextureObjects(Depth);
		Depth = {};

		// The window's depth buffer (GL gives the default framebuffer one).
		Depth.Format = Ctx.DepthStencilFormat;
		VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
		info.imageType = VK_IMAGE_TYPE_2D;
		info.format = Depth.Format;
		info.extent = {Swapchain.Extent.width, Swapchain.Extent.height, 1};
		info.mipLevels = 1;
		info.arrayLayers = 1;
		info.samples = VK_SAMPLE_COUNT_1_BIT;
		info.tiling = VK_IMAGE_TILING_OPTIMAL;
		info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
		VmaAllocationCreateInfo alloc{};
		alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		if (!VK_CHECK(vmaCreateImage(Ctx.Allocator, &info, &alloc, &Depth.Image, &Depth.Allocation, nullptr)))
		{
			return false;
		}
		VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
		view.image = Depth.Image;
		view.viewType = VK_IMAGE_VIEW_TYPE_2D;
		view.format = Depth.Format;
		view.subresourceRange = {AspectOf(Depth.Format), 0, 1, 0, 1};
		return VK_CHECK(vkCreateImageView(Ctx.Device, &view, nullptr, &Depth.View));
	}

	void DestroySwapchain()
	{
		DestroyTextureObjects(Depth);
		Depth = {};
		Swapchain.Destroy(Ctx);
	}

	void DestroyTextureObjects(const VulkanTexture& inT)
	{
		for (VkImageView v : inT.MipViews)
		{
			if (v)
			{
				vkDestroyImageView(Ctx.Device, v, nullptr);
			}
		}
		if (inT.View)
		{
			vkDestroyImageView(Ctx.Device, inT.View, nullptr);
		}
		if (inT.Image)
		{
			vmaDestroyImage(Ctx.Allocator, inT.Image, inT.Allocation);
		}
	}

	void DestroyShaderObjects(const VulkanShader& inS)
	{
		if (inS.Vertex)
		{
			vkDestroyShaderModule(Ctx.Device, inS.Vertex, nullptr);
		}
		if (inS.Fragment)
		{
			vkDestroyShaderModule(Ctx.Device, inS.Fragment, nullptr);
		}
		if (inS.Compute)
		{
			vkDestroyPipeline(Ctx.Device, inS.Compute, nullptr);
		}
	}

	void DestroyPipelineObjects(const VulkanPipeline& inP)
	{
		for (const PipelineVariant& v : inP.Variants)
		{
			vkDestroyPipeline(Ctx.Device, v.Pipeline, nullptr);
		}
	}

	void DestroyFramebufferObjects(const VulkanFramebuffer& inF)
	{
		for (const FramebufferAttachment& a : inF.Colors)
		{
			if (a.View)
			{
				vkDestroyImageView(Ctx.Device, a.View, nullptr);
			}
		}
		if (inF.Depth.View)
		{
			vkDestroyImageView(Ctx.Device, inF.Depth.View, nullptr);
		}
	}

	void SetName(VkObjectType inType, u64 inHandle, const cr::String& inName)
	{
		if (!DebugNames || inName.empty())
		{
			return;
		}
		VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
		info.objectType = inType;
		info.objectHandle = inHandle;
		info.pObjectName = inName.c_str();
		vkSetDebugUtilsObjectNameEXT(Ctx.Device, &info);
	}

	IWindow* Window = nullptr;
	VulkanContext Ctx;
	VulkanSwapchain Swapchain;
	VulkanTexture Depth; // back buffer depth (only image/view/format used)
	DeviceCaps CapsInfo;
	bool Vsync = true;
	bool DebugNames = false;
	bool SwapchainDirty = false;
	VkExtent2D SwapchainRequested{}; // window size at the last swapchain creation (extent may differ)

	VkDescriptorSetLayout SetLayout = VK_NULL_HANDLE;
	VkPipelineLayout PipelineLayout = VK_NULL_HANDLE;

	cr::StaticArray<Frame, kFRAMES_IN_FLIGHT> Frames{};
	u32 FrameIndex = 0;
	u32 ImageIndex = UINT32_MAX;
	VulkanTimer Timer;
	f32 GpuMs = -1.0f;
	bool Recording = false;    // between BeginFrame and EndFrame
	bool WaitForImage = false; // the next submit must wait for imageAcquired
	VkCommandPool UploadPool = VK_NULL_HANDLE;
	VkCommandBuffer UploadCmd = VK_NULL_HANDLE;
	VkFence UploadFence = VK_NULL_HANDLE;
	cr::Array<cr::Function<void()>> UploadDeletions;
	VulkanBuffer Readback;
	void* ReadbackPtr = nullptr;

	cr::Optional<ActivePass> Pass;
	bool SkipPass = false;
	bool InLabel = false;
	u32 PipelineId = 0;
	u32 ComputeShader = 0;
	VkPipeline BoundPipeline = VK_NULL_HANDLE;
	bool BindingsDirty = true;
	cr::StaticArray<SlotBinding, kUNIFORM_SLOTS> Uniforms{};
	cr::StaticArray<SlotBinding, kTEXTURE_SLOTS> Sampled{};
	cr::StaticArray<SlotBinding, kSTORAGE_BUFFER_SLOTS> StorageBuffers{};
	cr::StaticArray<SlotBinding, kIMAGE_SLOTS> Images{};

	HandlePool<VulkanBuffer> Buffers;
	HandlePool<VulkanTexture> Textures;
	HandlePool<VkSampler> Samplers;
	HandlePool<VulkanShader> Shaders;
	HandlePool<VulkanPipeline> Pipelines;
	HandlePool<VulkanFramebuffer> Framebuffers;
};

} // namespace

CR_DECLARE_PLUGIN(eRENDER, "vk", "Vulkan", VulkanDevice)
