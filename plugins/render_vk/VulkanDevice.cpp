// Vulkan render kernel: implements the immediate-mode IRenderDevice on top of Vulkan 1.3.
//
// How the GL-style interface maps onto Vulkan:
// - Pipelines: VkPipelines are created lazily at the first draw, one per (pipeline, attachment formats),
//   because PipelineDesc does not know the render target formats. Rendering uses dynamic rendering.
// - Bindings: one fixed pipeline layout with a push-descriptor set. Slots are pushed at draw time.
//   Binding ranges per resource kind are in plugins/common/GlslCompiler.h.
// - Conventions match the GL kernel: clip-space depth is [-1, 1] (VK_EXT_depth_clip_control) and the
//   back buffer viewport is flipped, so the same matrices and shaders give the same image. Offscreen
//   targets are *not* flipped: their rows are stored bottom-up as in GL, so sampling them with
//   GL-style UVs (e.g. shadow maps) works unchanged.
// - Updates: UpdateBuffer/UpdateTexture record a copy in order with the draws (suspending the
//   current pass if needed). Outside a frame they are submitted at once and waited for.
// - Layouts: outside a pass every texture stays in its "rest" layout (see RestLayout()).
// - Synchronization is deliberately coarse (ALL_COMMANDS barriers): simple and correct, not fastest.

#include "VulkanContext.h"
#include "VulkanFormats.h"
#include "GlslCompiler.h"
#include "VulkanSwapchain.h"

#include <cr/HandlePool.h>
#include <cr/Plugin.h>
#include <cr/RenderDevice.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <functional>
#include <optional>
#include <vector>

using namespace cr;

namespace {

constexpr uint32_t kFramesInFlight = 2;
constexpr VkDeviceSize kStagingSize = 16u << 20;   // per frame; bigger uploads get their own buffer

struct VulkanBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

struct VulkanTexture {
    TextureDesc desc;
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageView view = VK_NULL_HANDLE;   // sampled view: all mips and layers
    std::vector<VkImageView> mipViews;   // storage views, created on first BindImage
    VkImageLayout restLayout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct VulkanShader {
    VkShaderModule vertex = VK_NULL_HANDLE;
    VkShaderModule fragment = VK_NULL_HANDLE;
    VkPipeline compute = VK_NULL_HANDLE;
    std::vector<uint32_t> vertexInputs;   // locations the vertex shader reads
    std::string name;
};

struct PipelineVariant {
    std::vector<VkFormat> colors;
    VkFormat depth = VK_FORMAT_UNDEFINED;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

struct VulkanPipeline {
    PipelineDesc desc;
    std::vector<PipelineVariant> variants;   // one per set of attachment formats it was used with
};

struct FramebufferAttachment {
    uint32_t texture = 0;
    VkImageView view = VK_NULL_HANDLE;   // mip 0, one layer
    int layer = -1;                      // -1: the whole texture
};

struct VulkanFramebuffer {
    std::vector<FramebufferAttachment> colors;
    FramebufferAttachment depth;
    uint32_t width = 0, height = 0;
};

struct Frame {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore imageAcquired = VK_NULL_HANDLE;
    VulkanBuffer staging;
    void* stagingPtr = nullptr;
    VkDeviceSize stagingUsed = 0;
    std::vector<std::function<void()>> deletions;   // run once the GPU finished this frame
};

// The attachments of the current pass, kept so the pass can be suspended and resumed.
struct ActivePass {
    std::vector<VkImageView> colors;
    std::vector<VkFormat> colorFormats;
    VkImageView depth = VK_NULL_HANDLE;
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    bool clearColor = false, clearDepth = false;
    VkClearColorValue color{};
    float clearDepthValue = 1.0f;
    std::vector<FramebufferAttachment> textures;   // attachments to transition back at EndPass
    bool backbuffer = false;
};

struct SlotBinding {
    uint32_t id = 0;        // buffer or texture id
    uint32_t sampler = 0;   // textures
    VkDeviceSize offset = 0, size = 0;
    int mip = 0;
};

VkImageAspectFlags AspectOf(VkFormat f)
{
    if (f == VK_FORMAT_D32_SFLOAT) return VK_IMAGE_ASPECT_DEPTH_BIT;
    if (HasStencil(f)) return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    return VK_IMAGE_ASPECT_COLOR_BIT;
}

// Coarse but always-correct barrier: everything before -> everything after.
void FullBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void ImageBarrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to,
                  uint32_t baseMip = 0, uint32_t mipCount = VK_REMAINING_MIP_LEVELS, uint32_t baseLayer = 0,
                  uint32_t layerCount = VK_REMAINING_ARRAY_LAYERS)
{
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {aspect, baseMip, mipCount, baseLayer, layerCount};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

class VulkanDevice final : public IRenderDevice {
public:
    GraphicsApi RequiredApi() const override { return GraphicsApi::Vulkan; }
    const DeviceCaps& Caps() const override { return m_caps; }
    std::string ShaderLanguage() const override { return "glsl"; }   // compiled to SPIR-V at runtime
    glm::ivec2 BackbufferSize() const override { return m_window->GetFramebufferSize(); }

    bool Init(IWindow& window, const DeviceOptions& options) override
    {
        m_window = &window;
        m_vsync = options.vsync;
        if (!m_ctx.Create(window, options)) return false;
        m_debugNames = m_ctx.messenger != VK_NULL_HANDLE;

        // One descriptor set layout for everything: 8 slots per resource kind.
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        auto addRange = [&](uint32_t base, VkDescriptorType type) {
            for (uint32_t i = 0; i < kSlotsPerKind; ++i)
                bindings.push_back({base + i, type, 1, VK_SHADER_STAGE_ALL, nullptr});
        };
        addRange(kUniformBindingBase, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        addRange(kTextureBindingBase, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        addRange(kStorageBufferBindingBase, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        addRange(kImageBindingBase, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        setInfo.bindingCount = uint32_t(bindings.size());
        setInfo.pBindings = bindings.data();
        if (!VK_CHECK(vkCreateDescriptorSetLayout(m_ctx.device, &setInfo, nullptr, &m_setLayout))) return false;
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &m_setLayout;
        if (!VK_CHECK(vkCreatePipelineLayout(m_ctx.device, &layoutInfo, nullptr, &m_pipelineLayout))) return false;

        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.queueFamilyIndex = m_ctx.queueFamily;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        for (Frame& f : m_frames) {
            VK_CHECK(vkCreateCommandPool(m_ctx.device, &poolInfo, nullptr, &f.pool));
            f.cmd = AllocateCommandBuffer(f.pool);
            VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            VK_CHECK(vkCreateFence(m_ctx.device, &fenceInfo, nullptr, &f.fence));
            VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VK_CHECK(vkCreateSemaphore(m_ctx.device, &semInfo, nullptr, &f.imageAcquired));
            f.staging = CreateHostBuffer(kStagingSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, &f.stagingPtr);
        }
        VK_CHECK(vkCreateCommandPool(m_ctx.device, &poolInfo, nullptr, &m_uploadPool));
        m_uploadCmd = AllocateCommandBuffer(m_uploadPool);
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(vkCreateFence(m_ctx.device, &fenceInfo, nullptr, &m_uploadFence));

        glm::ivec2 size = window.GetFramebufferSize();
        if (!CreateSwapchain(uint32_t(size.x), uint32_t(size.y))) return false;

        m_caps.apiName = "Vulkan";
        m_caps.deviceName = m_ctx.properties.deviceName;
        m_caps.rasterization = true;
        m_caps.computeShaders = true;
        m_caps.maxTextureSize = int(m_ctx.properties.limits.maxImageDimension2D);
        return true;
    }

    void Shutdown() override
    {
        if (!m_ctx.device) {
            m_ctx.Destroy();   // Init failed after the instance/surface were created
            return;
        }
        vkDeviceWaitIdle(m_ctx.device);
        for (Frame& f : m_frames) RunDeletions(f);

        m_buffers.ForEach([&](VulkanBuffer& b) { vmaDestroyBuffer(m_ctx.allocator, b.buffer, b.allocation); });
        m_textures.ForEach([&](VulkanTexture& t) { DestroyTextureObjects(t); });
        m_samplers.ForEach([&](VkSampler& s) { vkDestroySampler(m_ctx.device, s, nullptr); });
        m_shaders.ForEach([&](VulkanShader& s) { DestroyShaderObjects(s); });
        m_pipelines.ForEach([&](VulkanPipeline& p) { DestroyPipelineObjects(p); });
        m_framebuffers.ForEach([&](VulkanFramebuffer& f) { DestroyFramebufferObjects(f); });
        m_buffers.Clear();
        m_textures.Clear();
        m_samplers.Clear();
        m_shaders.Clear();
        m_pipelines.Clear();
        m_framebuffers.Clear();

        for (Frame& f : m_frames) {
            vmaDestroyBuffer(m_ctx.allocator, f.staging.buffer, f.staging.allocation);
            vkDestroyCommandPool(m_ctx.device, f.pool, nullptr);
            vkDestroyFence(m_ctx.device, f.fence, nullptr);
            vkDestroySemaphore(m_ctx.device, f.imageAcquired, nullptr);
            f = {};
        }
        if (m_readback.buffer) vmaDestroyBuffer(m_ctx.allocator, m_readback.buffer, m_readback.allocation);
        m_readback = {};
        vkDestroyCommandPool(m_ctx.device, m_uploadPool, nullptr);
        vkDestroyFence(m_ctx.device, m_uploadFence, nullptr);
        DestroySwapchain();
        vkDestroyPipelineLayout(m_ctx.device, m_pipelineLayout, nullptr);
        vkDestroyDescriptorSetLayout(m_ctx.device, m_setLayout, nullptr);
        m_ctx.Destroy();
        if (VulkanContext::s_validationMessages > 0)
            LogWarning("Vulkan: {} validation messages were reported", VulkanContext::s_validationMessages);
    }

    // --- Buffers ---------------------------------------------------------------------------------

    BufferHandle CreateBuffer(const BufferDesc& desc) override
    {
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        switch (desc.type) {
        case BufferType::Vertex: usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT; break;
        case BufferType::Index: usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT; break;
        case BufferType::Uniform: usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT; break;
        case BufferType::Storage: usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; break;
        }
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = std::max<VkDeviceSize>(desc.size, 4);
        info.usage = usage;
        VmaAllocationCreateInfo alloc{};
        alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VulkanBuffer buffer;
        buffer.size = info.size;
        if (!VK_CHECK(vmaCreateBuffer(m_ctx.allocator, &info, &alloc, &buffer.buffer, &buffer.allocation, nullptr)))
            return {};
        SetName(VK_OBJECT_TYPE_BUFFER, uint64_t(buffer.buffer), desc.debugName);
        BufferHandle handle{m_buffers.Add(buffer)};
        if (desc.data) UpdateBuffer(handle, desc.data, desc.size, 0);
        return handle;
    }

    void UpdateBuffer(BufferHandle handle, const void* data, size_t size, size_t offset) override
    {
        VulkanBuffer* b = m_buffers.Get(handle.id);
        if (!b || size == 0) return;
        Staging staging = AllocateStaging(size);
        std::memcpy(staging.ptr, data, size);
        VkBuffer dst = b->buffer;
        RecordTransfer([&](VkCommandBuffer cmd) {
            VkBufferCopy region{staging.offset, offset, size};
            FullBarrier(cmd);   // earlier draws may still read the old contents
            vkCmdCopyBuffer(cmd, staging.buffer, dst, 1, &region);
            FullBarrier(cmd);
        });
    }

    void DestroyBuffer(BufferHandle handle) override
    {
        if (VulkanBuffer* b = m_buffers.Get(handle.id))
            Defer([this, buffer = *b] { vmaDestroyBuffer(m_ctx.allocator, buffer.buffer, buffer.allocation); });
        m_buffers.Remove(handle.id);
    }

    // --- Textures --------------------------------------------------------------------------------

    TextureHandle CreateTexture(const TextureDesc& desc) override
    {
        VulkanTexture tex;
        tex.desc = desc;
        tex.desc.data = nullptr;
        if (tex.desc.mipLevels <= 0)
            tex.desc.mipLevels = int(std::bit_width(unsigned(std::max(desc.width, desc.height))));
        tex.format = ToVk(desc.format, m_ctx.depthStencilFormat);
        const bool depth = IsDepthFormat(desc.format);
        const bool cube = desc.type == TextureType::Cube;
        const uint32_t layers = cube ? 6 : uint32_t(std::max(1, desc.layers));

        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = tex.format;
        info.extent = {uint32_t(desc.width), uint32_t(desc.height), 1};
        info.mipLevels = uint32_t(tex.desc.mipLevels);
        info.arrayLayers = layers;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (desc.usage & TextureUsage_Sampled) info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        if (desc.usage & TextureUsage_Storage) info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        if (desc.usage & TextureUsage_RenderTarget)
            info.usage |= depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VmaAllocationCreateInfo alloc{};
        alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (!VK_CHECK(vmaCreateImage(m_ctx.allocator, &info, &alloc, &tex.image, &tex.allocation, nullptr)))
            return {};

        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = tex.image;
        view.viewType = cube                                    ? VK_IMAGE_VIEW_TYPE_CUBE
                        : desc.type == TextureType::Tex2DArray ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                                : VK_IMAGE_VIEW_TYPE_2D;
        view.format = tex.format;
        // Sampling a depth/stencil image reads depth only.
        view.subresourceRange = {VkImageAspectFlags(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT),
                                 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        VK_CHECK(vkCreateImageView(m_ctx.device, &view, nullptr, &tex.view));

        tex.restLayout = (desc.usage & TextureUsage_Storage)   ? VK_IMAGE_LAYOUT_GENERAL
                         : (desc.usage & TextureUsage_Sampled) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                               : VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
        SetName(VK_OBJECT_TYPE_IMAGE, uint64_t(tex.image), desc.debugName);

        RecordTransfer([&](VkCommandBuffer cmd) {
            ImageBarrier(cmd, tex.image, AspectOf(tex.format), VK_IMAGE_LAYOUT_UNDEFINED, tex.restLayout);
        });
        TextureHandle handle{m_textures.Add(tex)};
        if (desc.data) UpdateTexture(handle, desc.data, 0, 0);
        return handle;
    }

    void UpdateTexture(TextureHandle handle, const void* data, int mip, int layer) override
    {
        VulkanTexture* tex = m_textures.Get(handle.id);
        if (!tex) return;
        const uint32_t texel = TexelSize(tex->desc.format);
        if (texel == 0 || HasStencil(tex->format)) {
            LogError("Vulkan: UpdateTexture does not support the format of '{}'", tex->desc.debugName);
            return;
        }
        const uint32_t w = uint32_t(std::max(1, tex->desc.width >> mip));
        const uint32_t h = uint32_t(std::max(1, tex->desc.height >> mip));
        const size_t size = size_t(w) * h * texel;
        Staging staging = AllocateStaging(size);
        std::memcpy(staging.ptr, data, size);
        const VulkanTexture t = *tex;
        RecordTransfer([&](VkCommandBuffer cmd) {
            const VkImageAspectFlags aspect = AspectOf(t.format);
            ImageBarrier(cmd, t.image, aspect, t.restLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy region{};
            region.bufferOffset = staging.offset;
            region.imageSubresource = {aspect, uint32_t(mip), uint32_t(layer), 1};
            region.imageExtent = {w, h, 1};
            vkCmdCopyBufferToImage(cmd, staging.buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            ImageBarrier(cmd, t.image, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, t.restLayout);
        });
    }

    void GenerateMips(TextureHandle handle) override
    {
        VulkanTexture* tex = m_textures.Get(handle.id);
        if (!tex || tex->desc.mipLevels <= 1) return;
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(m_ctx.physicalDevice, tex->format, &props);
        if (!(props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
            LogWarning("Vulkan: cannot generate mips for '{}' (format not filterable)", tex->desc.debugName);
            return;
        }
        const VulkanTexture t = *tex;
        const uint32_t layers = t.desc.type == TextureType::Cube ? 6u : uint32_t(std::max(1, t.desc.layers));
        RecordTransfer([&](VkCommandBuffer cmd) {
            const VkImageAspectFlags aspect = AspectOf(t.format);
            ImageBarrier(cmd, t.image, aspect, t.restLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            int w = t.desc.width, h = t.desc.height;
            for (int mip = 1; mip < t.desc.mipLevels; ++mip) {
                ImageBarrier(cmd, t.image, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, uint32_t(mip - 1), 1);
                const int nw = std::max(1, w / 2), nh = std::max(1, h / 2);
                VkImageBlit blit{};
                blit.srcSubresource = {aspect, uint32_t(mip - 1), 0, layers};
                blit.srcOffsets[1] = {w, h, 1};
                blit.dstSubresource = {aspect, uint32_t(mip), 0, layers};
                blit.dstOffsets[1] = {nw, nh, 1};
                vkCmdBlitImage(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
                w = nw;
                h = nh;
            }
            ImageBarrier(cmd, t.image, aspect, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.restLayout, 0,
                         uint32_t(t.desc.mipLevels - 1));
            ImageBarrier(cmd, t.image, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, t.restLayout,
                         uint32_t(t.desc.mipLevels - 1), 1);
        });
    }

    void DestroyTexture(TextureHandle handle) override
    {
        if (VulkanTexture* t = m_textures.Get(handle.id)) Defer([this, tex = *t] { DestroyTextureObjects(tex); });
        m_textures.Remove(handle.id);
    }

    SamplerHandle CreateSampler(const SamplerDesc& desc) override
    {
        VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        info.magFilter = desc.magFilter == Filter::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        info.minFilter = desc.minFilter == Filter::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        info.mipmapMode = desc.minFilter == Filter::Linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                                                            : VK_SAMPLER_MIPMAP_MODE_NEAREST;
        info.addressModeU = info.addressModeV = info.addressModeW = ToVk(desc.address);
        info.maxLod = desc.mipmaps ? VK_LOD_CLAMP_NONE : 0.0f;   // GL_LINEAR (no mipmaps) samples mip 0 only
        if (m_ctx.anisotropy && desc.maxAnisotropy > 1.0f) {
            info.anisotropyEnable = VK_TRUE;
            info.maxAnisotropy = std::min(desc.maxAnisotropy, m_ctx.properties.limits.maxSamplerAnisotropy);
        }
        info.compareEnable = desc.compare;
        info.compareOp = ToVk(desc.compareOp);
        // shortcut: only the three standard border colors; custom ones need VK_EXT_custom_border_color.
        const glm::vec4& c = desc.borderColor;
        info.borderColor = c == glm::vec4(0.0f)                 ? VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK
                           : glm::vec3(c) == glm::vec3(0.0f) ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
                                                             : VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        VkSampler sampler = VK_NULL_HANDLE;
        if (!VK_CHECK(vkCreateSampler(m_ctx.device, &info, nullptr, &sampler))) return {};
        return {m_samplers.Add(sampler)};
    }

    void DestroySampler(SamplerHandle handle) override
    {
        if (VkSampler* s = m_samplers.Get(handle.id))
            Defer([this, sampler = *s] { vkDestroySampler(m_ctx.device, sampler, nullptr); });
        m_samplers.Remove(handle.id);
    }

    // --- Shaders and pipelines -------------------------------------------------------------------

    ShaderHandle CreateShader(const ShaderDesc& desc) override
    {
        VulkanShader shader;
        shader.name = desc.debugName;
        auto module = [&](const std::string& source, ShaderStage stage) -> VkShaderModule {
            std::vector<uint32_t>* inputs = stage == ShaderStage::Vertex ? &shader.vertexInputs : nullptr;
            std::vector<uint32_t> spirv = CompileGlsl(source, stage, desc.debugName, inputs);
            if (spirv.empty()) return VK_NULL_HANDLE;
            VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            info.codeSize = spirv.size() * sizeof(uint32_t);
            info.pCode = spirv.data();
            VkShaderModule m = VK_NULL_HANDLE;
            VK_CHECK(vkCreateShaderModule(m_ctx.device, &info, nullptr, &m));
            return m;
        };
        if (!desc.compute.empty()) {
            VkShaderModule cs = module(desc.compute, ShaderStage::Compute);
            if (!cs) return {};
            VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                          VK_SHADER_STAGE_COMPUTE_BIT, cs, "main", nullptr};
            info.layout = m_pipelineLayout;
            VkResult result = vkCreateComputePipelines(m_ctx.device, VK_NULL_HANDLE, 1, &info, nullptr, &shader.compute);
            vkDestroyShaderModule(m_ctx.device, cs, nullptr);
            if (!VK_CHECK(result)) return {};
        } else {
            shader.vertex = module(desc.vertex, ShaderStage::Vertex);
            shader.fragment = module(desc.fragment, ShaderStage::Fragment);
            if (!shader.vertex || !shader.fragment) {
                DestroyShaderObjects(shader);
                return {};
            }
        }
        return {m_shaders.Add(shader)};
    }

    void DestroyShader(ShaderHandle handle) override
    {
        if (VulkanShader* s = m_shaders.Get(handle.id)) Defer([this, shader = *s] { DestroyShaderObjects(shader); });
        m_shaders.Remove(handle.id);
    }

    PipelineHandle CreatePipeline(const PipelineDesc& desc) override
    {
        const VulkanShader* shader = m_shaders.Get(desc.shader.id);
        if (!shader || !shader->vertex) {
            LogError("Vulkan: pipeline '{}' has no valid graphics shader", desc.debugName);
            return {};
        }
        // The VkPipeline itself is created at the first draw, when the attachment formats are known.
        return {m_pipelines.Add({desc, {}})};
    }

    void DestroyPipeline(PipelineHandle handle) override
    {
        if (VulkanPipeline* p = m_pipelines.Get(handle.id))
            Defer([this, pipeline = *p] { DestroyPipelineObjects(pipeline); });
        m_pipelines.Remove(handle.id);
    }

    FramebufferHandle CreateFramebuffer(const FramebufferDesc& desc) override
    {
        VulkanFramebuffer fb;
        auto attach = [&](TextureHandle handle, int layer) -> FramebufferAttachment {
            VulkanTexture* tex = m_textures.Get(handle.id);
            if (!tex || !(tex->desc.usage & TextureUsage_RenderTarget)) {
                LogError("Framebuffer '{}': attachment is not a render target texture", desc.debugName);
                return {};
            }
            VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            info.image = tex->image;
            const bool array = tex->desc.type != TextureType::Tex2D && layer < 0;
            info.viewType = array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
            info.format = tex->format;
            info.subresourceRange = {AspectOf(tex->format), 0, 1, uint32_t(std::max(layer, 0)),
                                     layer >= 0 ? 1u : VK_REMAINING_ARRAY_LAYERS};
            FramebufferAttachment a{handle.id, VK_NULL_HANDLE, layer};
            VK_CHECK(vkCreateImageView(m_ctx.device, &info, nullptr, &a.view));
            fb.width = uint32_t(tex->desc.width);
            fb.height = uint32_t(tex->desc.height);
            return a;
        };
        for (TextureHandle color : desc.colors) {
            fb.colors.push_back(attach(color, -1));
            if (!fb.colors.back().view) {
                DestroyFramebufferObjects(fb);
                return {};
            }
        }
        if (desc.depth) {
            fb.depth = attach(desc.depth, desc.depthLayer);
            if (!fb.depth.view) {
                DestroyFramebufferObjects(fb);
                return {};
            }
        }
        return {m_framebuffers.Add(fb)};
    }

    void DestroyFramebuffer(FramebufferHandle handle) override
    {
        if (VulkanFramebuffer* f = m_framebuffers.Get(handle.id))
            Defer([this, fb = *f] { DestroyFramebufferObjects(fb); });
        m_framebuffers.Remove(handle.id);
    }

    // --- Frame -----------------------------------------------------------------------------------

    void BeginFrame() override
    {
        Frame& f = m_frames[m_frameIndex];
        vkWaitForFences(m_ctx.device, 1, &f.fence, VK_TRUE, UINT64_MAX);
        RunDeletions(f);
        f.stagingUsed = 0;

        // Recreate the swapchain when the window size changed or presenting reported it out of date.
        glm::ivec2 size = m_window->GetFramebufferSize();
        if (size.x > 0 && size.y > 0 &&
            (m_swapchainDirty || uint32_t(size.x) != m_swapchainRequested.width ||
             uint32_t(size.y) != m_swapchainRequested.height)) {
            vkDeviceWaitIdle(m_ctx.device);
            if (!CreateSwapchain(uint32_t(size.x), uint32_t(size.y)))
                m_swapchainDirty = true;   // retry next frame
        }

        // No image (minimized window, failed swapchain): the frame still runs, back buffer passes are skipped.
        m_imageIndex = UINT32_MAX;
        m_waitForImage = false;
        m_skipPass = false;
        if (size.x > 0 && size.y > 0 && m_swapchain.swapchain && m_depth.image) {
            VkResult r = vkAcquireNextImageKHR(m_ctx.device, m_swapchain.swapchain, UINT64_MAX, f.imageAcquired,
                                               VK_NULL_HANDLE, &m_imageIndex);
            if (r == VK_ERROR_OUT_OF_DATE_KHR || r < 0) {
                if (r != VK_ERROR_OUT_OF_DATE_KHR) VK_CHECK(r);
                m_swapchainDirty = true;
                m_imageIndex = UINT32_MAX;
            } else {
                m_waitForImage = true;
                if (r == VK_SUBOPTIMAL_KHR) m_swapchainDirty = true;
            }
        }

        vkResetCommandPool(m_ctx.device, f.pool, 0);
        BeginCommandBuffer(f.cmd);
        m_recording = true;
        if (m_imageIndex != UINT32_MAX) {
            // The previous contents are not needed (as after a GL swap).
            ImageBarrier(f.cmd, m_swapchain.images[m_imageIndex], VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL);
            ImageBarrier(f.cmd, m_depth.image, AspectOf(m_depth.format), VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL);
        }
    }

    void EndFrame() override
    {
        if (!m_recording) return;
        if (m_pass) EndPass();
        Frame& f = m_frames[m_frameIndex];
        if (m_imageIndex != UINT32_MAX)
            ImageBarrier(f.cmd, m_swapchain.images[m_imageIndex], VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        const bool present = m_imageIndex != UINT32_MAX;
        Submit(present);
        m_recording = false;

        if (present) {
            VkPresentInfoKHR info{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            info.waitSemaphoreCount = 1;
            info.pWaitSemaphores = &m_swapchain.renderFinished[m_imageIndex];
            info.swapchainCount = 1;
            info.pSwapchains = &m_swapchain.swapchain;
            info.pImageIndices = &m_imageIndex;
            VkResult r = vkQueuePresentKHR(m_ctx.queue, &info);
            if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
                m_swapchainDirty = true;
            else
                VK_CHECK(r);
        }
        m_frameIndex = (m_frameIndex + 1) % kFramesInFlight;
        m_boundPipeline = VK_NULL_HANDLE;
    }

    void BeginPass(const PassDesc& pass) override
    {
        if (!m_recording) {
            LogError("Vulkan: BeginPass outside BeginFrame/EndFrame");
            return;
        }
        if (m_pass) EndPass();
        m_skipPass = false;
        VkCommandBuffer cmd = CurrentCmd();
        ActivePass p;
        p.clearColor = pass.clearColor;
        p.clearDepth = pass.clearDepth;
        p.color = {{pass.color.r, pass.color.g, pass.color.b, pass.color.a}};
        p.clearDepthValue = pass.depth;

        if (VulkanFramebuffer* fb = m_framebuffers.Get(pass.framebuffer.id)) {
            auto use = [&](const FramebufferAttachment& a, bool isDepth) {
                VulkanTexture* tex = m_textures.Get(a.texture);
                if (!tex) return;
                ImageBarrier(cmd, tex->image, AspectOf(tex->format), tex->restLayout,
                             VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL, 0, 1, uint32_t(std::max(a.layer, 0)),
                             a.layer >= 0 ? 1u : VK_REMAINING_ARRAY_LAYERS);
                p.textures.push_back(a);
                if (isDepth) {
                    p.depth = a.view;
                    p.depthFormat = tex->format;
                } else {
                    p.colors.push_back(a.view);
                    p.colorFormats.push_back(tex->format);
                }
            };
            for (const FramebufferAttachment& a : fb->colors) use(a, false);
            if (fb->depth.view) use(fb->depth, true);
            p.extent = {fb->width, fb->height};
        } else {
            if (m_imageIndex == UINT32_MAX) {
                m_skipPass = true;   // nothing to render into this frame
                return;
            }
            FullBarrier(cmd);   // previous back buffer pass writes
            p.backbuffer = true;
            p.colors = {m_swapchain.views[m_imageIndex]};
            p.colorFormats = {m_swapchain.format};
            p.depth = m_depth.view;
            p.depthFormat = m_depth.format;
            p.extent = m_swapchain.extent;
        }

        m_pass = std::move(p);
        if (m_debugNames && !pass.debugName.empty()) {
            VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
            label.pLabelName = pass.debugName.c_str();
            vkCmdBeginDebugUtilsLabelEXT(cmd, &label);
            m_inLabel = true;
        }
        BeginRendering(false);

        // GL viewport: origin bottom-left. The back buffer is flipped (negative height) so the image
        // is upright; offscreen targets keep GL's bottom-up rows. Winding flips with the viewport.
        const Viewport& vp = pass.viewport;
        const float w = float(vp.width > 0 ? vp.width : int(m_pass->extent.width));
        const float h = float(vp.height > 0 ? vp.height : int(m_pass->extent.height));
        VkViewport viewport{float(vp.x), float(vp.y), w, h, 0.0f, 1.0f};
        if (m_pass->backbuffer) {
            viewport.y = float(m_pass->extent.height) - float(vp.y);
            viewport.height = -h;
        }
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        VkRect2D scissor{{0, 0}, m_pass->extent};   // GL: scissor test off
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        m_boundPipeline = VK_NULL_HANDLE;
        m_bindingsDirty = true;
    }

    void EndPass() override
    {
        if (m_skipPass) {
            m_skipPass = false;
            return;
        }
        if (!m_pass) return;
        VkCommandBuffer cmd = CurrentCmd();
        vkCmdEndRendering(cmd);
        for (const FramebufferAttachment& a : m_pass->textures)
            if (VulkanTexture* tex = m_textures.Get(a.texture))
                ImageBarrier(cmd, tex->image, AspectOf(tex->format), VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                             tex->restLayout, 0, 1, uint32_t(std::max(a.layer, 0)),
                             a.layer >= 0 ? 1u : VK_REMAINING_ARRAY_LAYERS);
        if (m_inLabel) vkCmdEndDebugUtilsLabelEXT(cmd);
        m_inLabel = false;
        m_pass.reset();
    }

    // --- Commands --------------------------------------------------------------------------------

    void SetPipeline(PipelineHandle handle) override
    {
        m_pipelineId = handle.id;
        m_boundPipeline = VK_NULL_HANDLE;   // resolved at the next draw
    }

    void SetVertexBuffer(BufferHandle handle, size_t offset) override
    {
        if (!m_recording) return;
        if (VulkanBuffer* b = m_buffers.Get(handle.id)) {
            VkDeviceSize o = offset;
            vkCmdBindVertexBuffers(CurrentCmd(), 0, 1, &b->buffer, &o);
        }
    }

    void SetIndexBuffer(BufferHandle handle, IndexType type, size_t offset) override
    {
        if (!m_recording) return;
        if (VulkanBuffer* b = m_buffers.Get(handle.id))
            vkCmdBindIndexBuffer(CurrentCmd(), b->buffer, offset,
                                 type == IndexType::UInt32 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
    }

    void BindUniformBuffer(uint32_t slot, BufferHandle buffer, size_t offset, size_t size) override
    {
        Bind(m_uniforms, slot, {buffer.id, 0, offset, size});
    }

    void BindStorageBuffer(uint32_t slot, BufferHandle buffer, size_t offset, size_t size) override
    {
        Bind(m_storageBuffers, slot, {buffer.id, 0, offset, size});
    }

    void BindTexture(uint32_t slot, TextureHandle texture, SamplerHandle sampler) override
    {
        Bind(m_sampled, slot, {texture.id, sampler.id});
    }

    void BindImage(uint32_t slot, TextureHandle texture, int mip, bool /*write*/) override
    {
        Bind(m_images, slot, {texture.id, 0, 0, 0, mip});
    }

    void Draw(uint32_t vertexCount, uint32_t firstVertex, uint32_t instanceCount) override
    {
        if (!PrepareDraw()) return;
        vkCmdDraw(CurrentCmd(), vertexCount, instanceCount, firstVertex, 0);
    }

    void DrawIndexed(uint32_t indexCount, uint32_t firstIndex, int32_t baseVertex, uint32_t instanceCount) override
    {
        if (!PrepareDraw()) return;
        vkCmdDrawIndexed(CurrentCmd(), indexCount, instanceCount, firstIndex, baseVertex, 0);
    }

    void SetComputePipeline(ShaderHandle shader) override
    {
        m_computeShader = shader.id;
        m_pipelineId = 0;
        m_boundPipeline = VK_NULL_HANDLE;
    }

    void Dispatch(uint32_t x, uint32_t y, uint32_t z) override
    {
        VulkanShader* shader = m_shaders.Get(m_computeShader);
        if (!m_recording || m_pass || !shader || !shader->compute) {
            LogError("Vulkan: Dispatch needs a compute shader, inside a frame and outside a pass");
            return;
        }
        VkCommandBuffer cmd = CurrentCmd();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shader->compute);
        PushBindings(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
        vkCmdDispatch(cmd, x, y, z);
    }

    void Barrier() override
    {
        if (m_recording && !m_pass) FullBarrier(CurrentCmd());
    }

    bool ReadBackbuffer(std::vector<uint8_t>& rgba, int& width, int& height) override
    {
        if (!m_recording || m_imageIndex == UINT32_MAX) return false;
        const VkFormat format = m_swapchain.format;
        if (format != VK_FORMAT_B8G8R8A8_UNORM && format != VK_FORMAT_B8G8R8A8_SRGB &&
            format != VK_FORMAT_R8G8B8A8_UNORM && format != VK_FORMAT_R8G8B8A8_SRGB) {
            LogError("Vulkan: cannot read back swapchain format {}", int(format));
            return false;
        }
        if (m_pass) EndPass();
        width = int(m_swapchain.extent.width);
        height = int(m_swapchain.extent.height);
        const VkDeviceSize size = VkDeviceSize(width) * height * 4;
        if (m_readback.size < size) {
            if (m_readback.buffer) vmaDestroyBuffer(m_ctx.allocator, m_readback.buffer, m_readback.allocation);
            m_readback = CreateHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &m_readbackPtr);
        }

        Frame& f = m_frames[m_frameIndex];
        VkImage image = m_swapchain.images[m_imageIndex];
        ImageBarrier(f.cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {m_swapchain.extent.width, m_swapchain.extent.height, 1};
        vkCmdCopyImageToBuffer(f.cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_readback.buffer, 1, &region);
        ImageBarrier(f.cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL);

        // Submit what was recorded so far, wait, then keep recording the same frame.
        Submit(false);
        vkWaitForFences(m_ctx.device, 1, &f.fence, VK_TRUE, UINT64_MAX);
        vkResetCommandPool(m_ctx.device, f.pool, 0);
        BeginCommandBuffer(f.cmd);
        m_boundPipeline = VK_NULL_HANDLE;

        vmaInvalidateAllocation(m_ctx.allocator, m_readback.allocation, 0, size);
        rgba.resize(size_t(size));
        std::memcpy(rgba.data(), m_readbackPtr, size_t(size));
        if (format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB)
            for (size_t i = 0; i < rgba.size(); i += 4) std::swap(rgba[i], rgba[i + 2]);
        return true;
    }

private:
    struct Staging {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        void* ptr = nullptr;
    };

    VkCommandBuffer CurrentCmd() const { return m_frames[m_frameIndex].cmd; }

    VkCommandBuffer AllocateCommandBuffer(VkCommandPool pool)
    {
        VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        info.commandPool = pool;
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(m_ctx.device, &info, &cmd));
        return cmd;
    }

    static void BeginCommandBuffer(VkCommandBuffer cmd)
    {
        VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &info));
    }

    // Ends and submits the frame command buffer. The first submit of a frame waits for the swapchain
    // image; `present` signals the semaphore vkQueuePresentKHR waits on.
    void Submit(bool present)
    {
        Frame& f = m_frames[m_frameIndex];
        VK_CHECK(vkEndCommandBuffer(f.cmd));
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &f.cmd;
        if (m_waitForImage) {
            info.waitSemaphoreCount = 1;
            info.pWaitSemaphores = &f.imageAcquired;
            info.pWaitDstStageMask = &waitStage;
            m_waitForImage = false;
        }
        if (present) {
            info.signalSemaphoreCount = 1;
            info.pSignalSemaphores = &m_swapchain.renderFinished[m_imageIndex];
        }
        vkResetFences(m_ctx.device, 1, &f.fence);
        VK_CHECK(vkQueueSubmit(m_ctx.queue, 1, &info, f.fence));
    }

    // Records a transfer in order with the frame's commands, or runs it at once outside a frame.
    template <typename F>
    void RecordTransfer(F&& record)
    {
        if (m_recording) {
            VkCommandBuffer cmd = CurrentCmd();
            if (m_pass) vkCmdEndRendering(cmd);   // copies are not allowed inside rendering
            record(cmd);
            if (m_pass) BeginRendering(true);
            return;
        }
        BeginCommandBuffer(m_uploadCmd);
        record(m_uploadCmd);
        VK_CHECK(vkEndCommandBuffer(m_uploadCmd));
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &m_uploadCmd;
        VK_CHECK(vkQueueSubmit(m_ctx.queue, 1, &info, m_uploadFence));
        vkWaitForFences(m_ctx.device, 1, &m_uploadFence, VK_TRUE, UINT64_MAX);
        vkResetFences(m_ctx.device, 1, &m_uploadFence);
        vkResetCommandPool(m_ctx.device, m_uploadPool, 0);
        for (auto& del : m_uploadDeletions) del();
        m_uploadDeletions.clear();
    }

    // Host-visible memory for one upload: from the frame's ring, else a buffer of its own.
    Staging AllocateStaging(VkDeviceSize size)
    {
        Frame& f = m_frames[m_frameIndex];
        const VkDeviceSize offset = (f.stagingUsed + 15) & ~VkDeviceSize(15);
        if (m_recording && offset + size <= kStagingSize) {
            f.stagingUsed = offset + size;
            return {f.staging.buffer, offset, static_cast<uint8_t*>(f.stagingPtr) + offset};
        }
        void* ptr = nullptr;
        VulkanBuffer temp = CreateHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, &ptr);
        auto destroy = [this, temp] { vmaDestroyBuffer(m_ctx.allocator, temp.buffer, temp.allocation); };
        if (m_recording)
            m_frames[m_frameIndex].deletions.push_back(destroy);
        else
            m_uploadDeletions.push_back(destroy);   // freed after the upload submit (RecordTransfer)
        return {temp.buffer, 0, ptr};
    }

    VulkanBuffer CreateHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool readback, void** mapped)
    {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size;
        info.usage = usage;
        VmaAllocationCreateInfo alloc{};
        alloc.usage = VMA_MEMORY_USAGE_AUTO;
        alloc.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | (readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                                                                   : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        VulkanBuffer buffer;
        buffer.size = size;
        VmaAllocationInfo result{};
        VK_CHECK(vmaCreateBuffer(m_ctx.allocator, &info, &alloc, &buffer.buffer, &buffer.allocation, &result));
        *mapped = result.pMappedData;
        return buffer;
    }

    // Destruction waits until the GPU no longer uses the object.
    void Defer(std::function<void()> destroy)
    {
        // Between frames, the last submitted frame is the one to wait for.
        const uint32_t frame = m_recording ? m_frameIndex : (m_frameIndex + kFramesInFlight - 1) % kFramesInFlight;
        m_frames[frame].deletions.push_back(std::move(destroy));
    }

    static void RunDeletions(Frame& f)
    {
        for (auto& del : f.deletions) del();
        f.deletions.clear();
    }

    void BeginRendering(bool resume)
    {
        const ActivePass& p = *m_pass;
        std::vector<VkRenderingAttachmentInfo> colors;
        for (VkImageView view : p.colors) {
            VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            a.imageView = view;
            a.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
            a.loadOp = p.clearColor && !resume ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.clearValue.color = p.color;
            colors.push_back(a);
        }
        VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depth.imageView = p.depth;
        depth.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
        depth.loadOp = p.clearDepth && !resume ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth.clearValue.depthStencil = {p.clearDepthValue, 0};

        VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
        info.renderArea = {{0, 0}, p.extent};
        info.layerCount = 1;
        info.colorAttachmentCount = uint32_t(colors.size());
        info.pColorAttachments = colors.data();
        if (p.depth) {
            info.pDepthAttachment = &depth;
            if (HasStencil(p.depthFormat)) info.pStencilAttachment = &depth;
        }
        vkCmdBeginRendering(CurrentCmd(), &info);
    }

    template <size_t N>
    void Bind(std::array<SlotBinding, N>& slots, uint32_t slot, SlotBinding binding)
    {
        if (slot >= N) {
            LogError("Vulkan: binding slot {} out of range (max {})", slot, N - 1);
            return;
        }
        slots[slot] = binding;
        m_bindingsDirty = true;
    }

    bool PrepareDraw()
    {
        if (m_skipPass) return false;
        if (!m_pass) {
            LogError("Vulkan: draw outside a pass");
            return false;
        }
        VkCommandBuffer cmd = CurrentCmd();
        if (!m_boundPipeline) {
            VulkanPipeline* p = m_pipelines.Get(m_pipelineId);
            if (!p) return false;
            m_boundPipeline = GetVariant(*p);
            if (!m_boundPipeline) return false;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_boundPipeline);
            vkCmdSetFrontFace(cmd, m_pass->backbuffer ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE);
            m_bindingsDirty = true;
        }
        if (m_bindingsDirty) PushBindings(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
        return true;
    }

    // Pushes every bound slot whose object still exists.
    void PushBindings(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint)
    {
        std::vector<VkWriteDescriptorSet> writes;
        std::array<VkDescriptorBufferInfo, 2 * kSlotsPerKind> buffers{};
        std::array<VkDescriptorImageInfo, 2 * kSlotsPerKind> images{};
        size_t bufferCount = 0, imageCount = 0;
        auto write = [&](uint32_t binding, VkDescriptorType type) -> VkWriteDescriptorSet& {
            VkWriteDescriptorSet& w = writes.emplace_back(VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET});
            w.dstBinding = binding;
            w.descriptorCount = 1;
            w.descriptorType = type;
            return w;
        };
        auto pushBuffers = [&](const auto& slots, uint32_t base, VkDescriptorType type) {
            for (uint32_t i = 0; i < slots.size(); ++i) {
                const VulkanBuffer* b = m_buffers.Get(slots[i].id);
                if (!b) continue;
                VkDescriptorBufferInfo& info = buffers[bufferCount++];
                info = {b->buffer, slots[i].offset, slots[i].size ? slots[i].size : VK_WHOLE_SIZE};
                write(base + i, type).pBufferInfo = &info;
            }
        };
        pushBuffers(m_uniforms, kUniformBindingBase, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        pushBuffers(m_storageBuffers, kStorageBufferBindingBase, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        for (uint32_t i = 0; i < kSlotsPerKind; ++i) {
            const VulkanTexture* t = m_textures.Get(m_sampled[i].id);
            const VkSampler* s = m_samplers.Get(m_sampled[i].sampler);
            if (!t || !s) continue;
            VkDescriptorImageInfo& info = images[imageCount++];
            info = {*s, t->view, t->restLayout};
            write(kTextureBindingBase + i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).pImageInfo = &info;
        }
        for (uint32_t i = 0; i < kSlotsPerKind; ++i) {
            VulkanTexture* t = m_textures.Get(m_images[i].id);
            if (!t || !(t->desc.usage & TextureUsage_Storage)) continue;
            VkDescriptorImageInfo& info = images[imageCount++];
            info = {VK_NULL_HANDLE, MipView(*t, m_images[i].mip), VK_IMAGE_LAYOUT_GENERAL};
            write(kImageBindingBase + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &info;
        }
        if (!writes.empty())
            vkCmdPushDescriptorSetKHR(cmd, bindPoint, m_pipelineLayout, 0, uint32_t(writes.size()), writes.data());
        m_bindingsDirty = false;
    }

    VkImageView MipView(VulkanTexture& t, int mip)
    {
        if (t.mipViews.empty()) t.mipViews.resize(size_t(t.desc.mipLevels), VK_NULL_HANDLE);
        mip = std::clamp(mip, 0, t.desc.mipLevels - 1);
        if (!t.mipViews[mip]) {
            VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            info.image = t.image;
            info.viewType = t.desc.type == TextureType::Tex2D ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            info.format = t.format;
            info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(mip), 1, 0, VK_REMAINING_ARRAY_LAYERS};
            VK_CHECK(vkCreateImageView(m_ctx.device, &info, nullptr, &t.mipViews[mip]));
        }
        return t.mipViews[mip];
    }

    // The VkPipeline of `p` for the current pass's attachment formats (created on first use).
    VkPipeline GetVariant(VulkanPipeline& p)
    {
        for (const PipelineVariant& v : p.variants)
            if (v.colors == m_pass->colorFormats && v.depth == m_pass->depthFormat) return v.pipeline;

        const PipelineDesc& d = p.desc;
        const VulkanShader* shader = m_shaders.Get(d.shader.id);
        if (!shader || !shader->vertex) return VK_NULL_HANDLE;

        VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
             shader->vertex, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
             shader->fragment, "main", nullptr},
        };

        VkVertexInputBindingDescription binding{0, d.vertexLayout.stride, VK_VERTEX_INPUT_RATE_VERTEX};
        std::vector<VkVertexInputAttributeDescription> attributes;
        for (const VertexAttribute& a : d.vertexLayout.attributes)
            if (std::ranges::find(shader->vertexInputs, a.location) != shader->vertexInputs.end())
                attributes.push_back({a.location, 0, ToVk(a.format), a.offset});
        VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        if (!attributes.empty()) {
            vertexInput.vertexBindingDescriptionCount = 1;
            vertexInput.pVertexBindingDescriptions = &binding;
            vertexInput.vertexAttributeDescriptionCount = uint32_t(attributes.size());
            vertexInput.pVertexAttributeDescriptions = attributes.data();
        }

        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = ToVk(d.primitive);

        VkPipelineViewportDepthClipControlCreateInfoEXT clip{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
        clip.negativeOneToOne = VK_TRUE;   // GL clip-space depth
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.pNext = &clip;
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = ToVk(d.cull);
        raster.lineWidth = 1.0f;
        raster.depthBiasEnable = d.depthBiasConstant != 0.0f || d.depthBiasSlope != 0.0f;
        raster.depthBiasConstantFactor = d.depthBiasConstant;
        raster.depthBiasSlopeFactor = d.depthBiasSlope;

        VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable = d.depthTest;
        depth.depthWriteEnable = d.depthTest && d.depthWrite;   // GL: no depth writes without the test
        depth.depthCompareOp = ToVk(d.depthCompare);

        VkPipelineColorBlendAttachmentState blend{};
        blend.colorWriteMask = d.colorWrite ? VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT
                                            : 0;
        if (d.blend != BlendMode::Opaque) {
            const bool alpha = d.blend == BlendMode::Alpha;
            blend.blendEnable = VK_TRUE;
            blend.srcColorBlendFactor = blend.srcAlphaBlendFactor =
                alpha ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_ONE;
            blend.dstColorBlendFactor = blend.dstAlphaBlendFactor =
                alpha ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE;
            blend.colorBlendOp = blend.alphaBlendOp = VK_BLEND_OP_ADD;
        }
        std::vector<VkPipelineColorBlendAttachmentState> blends(m_pass->colorFormats.size(), blend);
        VkPipelineColorBlendStateCreateInfo colorBlend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        colorBlend.attachmentCount = uint32_t(blends.size());
        colorBlend.pAttachments = blends.data();

        const VkDynamicState dynamics[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                           VK_DYNAMIC_STATE_FRONT_FACE};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = uint32_t(std::size(dynamics));
        dynamic.pDynamicStates = dynamics;

        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.colorAttachmentCount = uint32_t(m_pass->colorFormats.size());
        rendering.pColorAttachmentFormats = m_pass->colorFormats.data();
        rendering.depthAttachmentFormat = m_pass->depthFormat;
        if (HasStencil(m_pass->depthFormat)) rendering.stencilAttachmentFormat = m_pass->depthFormat;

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
        info.layout = m_pipelineLayout;
        PipelineVariant variant{m_pass->colorFormats, m_pass->depthFormat, VK_NULL_HANDLE};
        if (!VK_CHECK(vkCreateGraphicsPipelines(m_ctx.device, VK_NULL_HANDLE, 1, &info, nullptr, &variant.pipeline))) {
            LogError("Vulkan: could not create pipeline '{}'", d.debugName);
            return VK_NULL_HANDLE;
        }
        SetName(VK_OBJECT_TYPE_PIPELINE, uint64_t(variant.pipeline), d.debugName);
        p.variants.push_back(variant);
        return variant.pipeline;
    }

    bool CreateSwapchain(uint32_t width, uint32_t height)
    {
        // On failure the old swapchain and depth buffer stay usable.
        if (!m_swapchain.Create(m_ctx, width, height, m_vsync)) return false;
        m_swapchainDirty = false;
        m_swapchainRequested = {width, height};
        DestroyTextureObjects(m_depth);
        m_depth = {};

        // The window's depth buffer (GL gives the default framebuffer one).
        m_depth.format = m_ctx.depthStencilFormat;
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = m_depth.format;
        info.extent = {m_swapchain.extent.width, m_swapchain.extent.height, 1};
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VmaAllocationCreateInfo alloc{};
        alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (!VK_CHECK(vmaCreateImage(m_ctx.allocator, &info, &alloc, &m_depth.image, &m_depth.allocation, nullptr)))
            return false;
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = m_depth.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = m_depth.format;
        view.subresourceRange = {AspectOf(m_depth.format), 0, 1, 0, 1};
        return VK_CHECK(vkCreateImageView(m_ctx.device, &view, nullptr, &m_depth.view));
    }

    void DestroySwapchain()
    {
        DestroyTextureObjects(m_depth);
        m_depth = {};
        m_swapchain.Destroy(m_ctx);
    }

    void DestroyTextureObjects(const VulkanTexture& t)
    {
        for (VkImageView v : t.mipViews)
            if (v) vkDestroyImageView(m_ctx.device, v, nullptr);
        if (t.view) vkDestroyImageView(m_ctx.device, t.view, nullptr);
        if (t.image) vmaDestroyImage(m_ctx.allocator, t.image, t.allocation);
    }

    void DestroyShaderObjects(const VulkanShader& s)
    {
        if (s.vertex) vkDestroyShaderModule(m_ctx.device, s.vertex, nullptr);
        if (s.fragment) vkDestroyShaderModule(m_ctx.device, s.fragment, nullptr);
        if (s.compute) vkDestroyPipeline(m_ctx.device, s.compute, nullptr);
    }

    void DestroyPipelineObjects(const VulkanPipeline& p)
    {
        for (const PipelineVariant& v : p.variants) vkDestroyPipeline(m_ctx.device, v.pipeline, nullptr);
    }

    void DestroyFramebufferObjects(const VulkanFramebuffer& f)
    {
        for (const FramebufferAttachment& a : f.colors)
            if (a.view) vkDestroyImageView(m_ctx.device, a.view, nullptr);
        if (f.depth.view) vkDestroyImageView(m_ctx.device, f.depth.view, nullptr);
    }

    void SetName(VkObjectType type, uint64_t handle, const std::string& name)
    {
        if (!m_debugNames || name.empty()) return;
        VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
        info.objectType = type;
        info.objectHandle = handle;
        info.pObjectName = name.c_str();
        vkSetDebugUtilsObjectNameEXT(m_ctx.device, &info);
    }

    IWindow* m_window = nullptr;
    VulkanContext m_ctx;
    VulkanSwapchain m_swapchain;
    VulkanTexture m_depth;   // back buffer depth (only image/view/format used)
    DeviceCaps m_caps;
    bool m_vsync = true;
    bool m_debugNames = false;
    bool m_swapchainDirty = false;
    VkExtent2D m_swapchainRequested{};   // window size at the last swapchain creation (extent may differ)

    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;

    std::array<Frame, kFramesInFlight> m_frames{};
    uint32_t m_frameIndex = 0;
    uint32_t m_imageIndex = UINT32_MAX;
    bool m_recording = false;      // between BeginFrame and EndFrame
    bool m_waitForImage = false;   // the next submit must wait for imageAcquired
    VkCommandPool m_uploadPool = VK_NULL_HANDLE;
    VkCommandBuffer m_uploadCmd = VK_NULL_HANDLE;
    VkFence m_uploadFence = VK_NULL_HANDLE;
    std::vector<std::function<void()>> m_uploadDeletions;
    VulkanBuffer m_readback;
    void* m_readbackPtr = nullptr;

    std::optional<ActivePass> m_pass;
    bool m_skipPass = false;
    bool m_inLabel = false;
    uint32_t m_pipelineId = 0;
    uint32_t m_computeShader = 0;
    VkPipeline m_boundPipeline = VK_NULL_HANDLE;
    bool m_bindingsDirty = true;
    std::array<SlotBinding, kSlotsPerKind> m_uniforms{}, m_sampled{}, m_storageBuffers{}, m_images{};

    HandlePool<VulkanBuffer> m_buffers;
    HandlePool<VulkanTexture> m_textures;
    HandlePool<VkSampler> m_samplers;
    HandlePool<VulkanShader> m_shaders;
    HandlePool<VulkanPipeline> m_pipelines;
    HandlePool<VulkanFramebuffer> m_framebuffers;
};

} // namespace

CR_DECLARE_PLUGIN(Render, "vk", VulkanDevice)
