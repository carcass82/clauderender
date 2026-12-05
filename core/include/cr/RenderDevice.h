#pragma once

#include "cr/GpuTypes.h"
#include "cr/Renderer.h"
#include "cr/Window.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cr
{

// Startup options for a render kernel (filled from the command line by Application).
struct DeviceOptions
{
	bool debug = false; // --debug: debug context / validation layers
	bool vsync = true;  // --novsync turns it off
	int gpuIndex = -1;  // --gpu <n>: physical device index, -1 = kernel's choice
};

// The render kernel interface. Every backend (OpenGL, Vulkan, software, ...) implements it.
// It is intentionally immediate-mode: set state, bind resources, draw.
class IRenderDevice
{
public:
	virtual ~IRenderDevice() = default;

	// What the window must provide before Init() is called.
	virtual GraphicsApi RequiredApi() const = 0;
	virtual bool Init(IWindow& window, const DeviceOptions& options) = 0;
	virtual void Shutdown() = 0;
	virtual const DeviceCaps& Caps() const = 0;
	// Folder name under shaders/ holding this backend's shaders ("glsl", "spirv", ...).
	virtual std::string ShaderLanguage() const = 0;
	// Kernels that render scenes their own way (not through rasterization) return their renderer here.
	virtual std::unique_ptr<IRenderer> CreateRenderer() { return nullptr; }

	// --- Resources ---
	virtual BufferHandle CreateBuffer(const BufferDesc& desc) = 0;
	virtual void UpdateBuffer(BufferHandle buffer,
	                          const void* data,
	                          size_t size,
	                          size_t offset = 0) = 0;
	virtual void DestroyBuffer(BufferHandle buffer) = 0;

	virtual TextureHandle CreateTexture(const TextureDesc& desc) = 0;
	// Uploads one mip level of one layer. Data is tightly packed in the texture format.
	virtual void UpdateTexture(TextureHandle texture,
	                           const void* data,
	                           int mip = 0,
	                           int layer = 0) = 0;
	virtual void GenerateMips(TextureHandle texture) = 0;
	virtual void DestroyTexture(TextureHandle texture) = 0;

	virtual SamplerHandle CreateSampler(const SamplerDesc& desc) = 0;
	virtual void DestroySampler(SamplerHandle sampler) = 0;

	virtual ShaderHandle CreateShader(const ShaderDesc& desc) = 0; // invalid on compile error
	virtual void DestroyShader(ShaderHandle shader) = 0;

	virtual PipelineHandle CreatePipeline(const PipelineDesc& desc) = 0;
	virtual void DestroyPipeline(PipelineHandle pipeline) = 0;

	virtual FramebufferHandle CreateFramebuffer(const FramebufferDesc& desc) = 0;
	virtual void DestroyFramebuffer(FramebufferHandle framebuffer) = 0;

	// --- Frame ---
	virtual void BeginFrame() = 0;
	virtual void EndFrame() = 0; // presents to the window
	virtual glm::ivec2 BackbufferSize() const = 0;

	virtual void BeginPass(const PassDesc& pass) = 0;
	virtual void EndPass() = 0;

	// --- Commands (inside a pass, except Dispatch) ---
	virtual void SetPipeline(PipelineHandle pipeline) = 0;
	virtual void SetVertexBuffer(BufferHandle buffer, size_t offset = 0) = 0;
	virtual void SetIndexBuffer(BufferHandle buffer, IndexType type, size_t offset = 0) = 0;
	virtual void BindUniformBuffer(uint32_t slot,
	                               BufferHandle buffer,
	                               size_t offset = 0,
	                               size_t size = 0) = 0;
	virtual void BindStorageBuffer(uint32_t slot,
	                               BufferHandle buffer,
	                               size_t offset = 0,
	                               size_t size = 0) = 0;
	virtual void BindTexture(uint32_t slot, TextureHandle texture, SamplerHandle sampler) = 0;
	virtual void BindImage(uint32_t slot, TextureHandle texture, int mip = 0, bool write = true) = 0;

	virtual void Draw(uint32_t vertexCount,
	                  uint32_t firstVertex = 0,
	                  uint32_t instanceCount = 1) = 0;
	virtual void DrawIndexed(uint32_t indexCount,
	                         uint32_t firstIndex = 0,
	                         int32_t baseVertex = 0,
	                         uint32_t instanceCount = 1) = 0;

	virtual void SetComputePipeline(ShaderHandle shader) = 0;
	virtual void Dispatch(uint32_t x, uint32_t y = 1, uint32_t z = 1) = 0;
	// Makes writes from compute/image stores visible to later commands.
	virtual void Barrier() = 0;

	// Reads the last rendered back buffer as RGBA8, top row first.
	virtual bool ReadBackbuffer(std::vector<uint8_t>& rgba, int& width, int& height) = 0;
};

} // namespace cr
