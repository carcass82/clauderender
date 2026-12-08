#pragma once

#include "cr/GpuTypes.h"
#include "cr/Renderer.h"
#include "cr/Types.h"
#include "cr/Window.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

namespace cr
{

// Binding slots per resource kind: slot numbers 0 .. count - 1. Every raster kernel has the uniform buffer
// and texture slots; storage slots only where the kernel supports that kind (dx11 and dx12 support neither,
// sw no images). Together they are the 32 push descriptors the Vulkan kernel can rely on.
inline constexpr u32 kUNIFORM_SLOTS = 8;
inline constexpr u32 kTEXTURE_SLOTS = 16;
inline constexpr u32 kSTORAGE_BUFFER_SLOTS = 4;
inline constexpr u32 kIMAGE_SLOTS = 4;

// Startup options for a render kernel (filled from the command line by Application).
struct DeviceOptions
{
	bool Debug = false; // --debug: debug context / validation layers
	bool Vsync = true;  // --novsync turns it off
	i32 GpuIndex = -1;  // --gpu <n>: physical device index, -1 = kernel's choice
};

struct CpuFramebuffer; // cr/RendererOnlyDevice.h

// The render kernel interface. Every backend (OpenGL, Vulkan, software, ...) implements it.
// It is intentionally immediate-mode: set state, bind resources, draw.
class IRenderDevice
{
public:
	virtual ~IRenderDevice() = default;

	// What the window must provide before Init() is called.
	virtual GraphicsApi RequiredApi() const = 0;
	virtual bool Init(IWindow& inWindow, const DeviceOptions& inOptions) = 0;
	virtual void Shutdown() = 0;
	virtual const DeviceCaps& Caps() const = 0;
	// Folder name under shaders/ holding this backend's shaders ("glsl", "spirv", ...).
	virtual cr::String ShaderLanguage() const = 0;
	// Kernels that render scenes their own way (not through rasterization) return their renderer here.
	virtual cr::UniquePtr<IRenderer> CreateRenderer() { return nullptr; }
	// Kernels that present a CPU image return it, so the UI can be drawn into it before EndFrame().
	virtual CpuFramebuffer* CpuTarget() { return nullptr; }

	// --- Resources ---
	virtual BufferHandle CreateBuffer(const BufferDesc& inDesc) = 0;
	virtual void UpdateBuffer(BufferHandle inBuffer, const void* inData, usize inSize, usize inOffset = 0) = 0;
	virtual void DestroyBuffer(BufferHandle inBuffer) = 0;

	virtual TextureHandle CreateTexture(const TextureDesc& inDesc) = 0;
	// Uploads one mip level of one layer. Data is tightly packed in the texture format.
	virtual void UpdateTexture(TextureHandle inTexture, const void* inData, i32 inMip = 0, i32 inLayer = 0) = 0;
	virtual void GenerateMips(TextureHandle inTexture) = 0;
	virtual void DestroyTexture(TextureHandle inTexture) = 0;

	virtual SamplerHandle CreateSampler(const SamplerDesc& inDesc) = 0;
	virtual void DestroySampler(SamplerHandle inSampler) = 0;

	virtual ShaderHandle CreateShader(const ShaderDesc& inDesc) = 0; // invalid on compile error
	virtual void DestroyShader(ShaderHandle inShader) = 0;

	virtual PipelineHandle CreatePipeline(const PipelineDesc& inDesc) = 0;
	virtual void DestroyPipeline(PipelineHandle inPipeline) = 0;

	virtual FramebufferHandle CreateFramebuffer(const FramebufferDesc& inDesc) = 0;
	virtual void DestroyFramebuffer(FramebufferHandle inFramebuffer) = 0;

	// --- Frame ---
	virtual void BeginFrame() = 0;
	virtual void EndFrame() = 0; // presents to the window
	virtual cr::Int2 BackbufferSize() const = 0;

	virtual void BeginPass(const PassDesc& inPass) = 0;
	virtual void EndPass() = 0;
	// Limits drawing to a rectangle (origin bottom left, like Viewport) until the pass ends.
	virtual void SetScissor(i32 inX, i32 inY, i32 inWidth, i32 inHeight) = 0;

	// --- GPU timing ---
	// Measure the GPU work submitted between the two calls (once per frame, outside any pass).
	virtual void BeginGpuTimer() {}
	virtual void EndGpuTimer() {}
	// The latest result in ms, a few frames old; negative when there is none (no GPU, no support).
	virtual f32 GpuTimeMs() const { return -1.0f; }

	// --- Commands (inside a pass, except Dispatch) ---
	virtual void SetPipeline(PipelineHandle inPipeline) = 0;
	virtual void SetVertexBuffer(BufferHandle inBuffer, usize inOffset = 0) = 0;
	virtual void SetIndexBuffer(BufferHandle inBuffer, IndexType inType, usize inOffset = 0) = 0;
	virtual void BindUniformBuffer(u32 inSlot, BufferHandle inBuffer, usize inOffset = 0, usize inSize = 0) = 0;
	virtual void BindStorageBuffer(u32 inSlot, BufferHandle inBuffer, usize inOffset = 0, usize inSize = 0) = 0;
	virtual void BindTexture(u32 inSlot, TextureHandle inTexture, SamplerHandle inSampler) = 0;
	virtual void BindImage(u32 inSlot, TextureHandle inTexture, i32 inMip = 0, bool inWrite = true) = 0;

	virtual void Draw(u32 inVertexCount, u32 inFirstVertex = 0, u32 inInstanceCount = 1) = 0;
	virtual void DrawIndexed(u32 inIndexCount, u32 inFirstIndex = 0, i32 inBaseVertex = 0, u32 inInstanceCount = 1) = 0;

	virtual void SetComputePipeline(ShaderHandle inShader) = 0;
	virtual void Dispatch(u32 inX, u32 inY = 1, u32 inZ = 1) = 0;
	// Makes writes from compute/image stores visible to later commands.
	virtual void Barrier() = 0;

	// Reads the last rendered back buffer as RGBA8, top row first.
	virtual bool ReadBackbuffer(cr::Array<u8>& outRgba, i32& outWidth, i32& outHeight) = 0;
};

} // namespace cr
