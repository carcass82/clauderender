#pragma once

// The two ways of drawing the UI: through the RHI (raster kernels) and on the CPU
// (kernels that present a CpuFramebuffer).

#include "cr/RenderDevice.h"
#include "cr/Types.h"

struct ImDrawData;

namespace cr
{

struct CpuFramebuffer;

class UiRhiDrawer
{
public:
	explicit UiRhiDrawer(IRenderDevice& inDevice);
	~UiRhiDrawer(); // needs the UI context alive: it owns the list of textures
	UiRhiDrawer(const UiRhiDrawer&) = delete;
	UiRhiDrawer& operator=(const UiRhiDrawer&) = delete;

	bool Init();
	void Draw(ImDrawData& inData);

private:
	void UpdateTextures(ImDrawData& inData);

	IRenderDevice& Device;
	ShaderHandle Shader;
	PipelineHandle Pipeline;
	SamplerHandle Sampler;
	BufferHandle Uniforms;
	BufferHandle VertexBuffer;
	BufferHandle IndexBuffer;
	usize VertexCapacity = 0; // bytes
	usize IndexCapacity = 0;  // bytes
};

void DrawUiCpu(ImDrawData& inData, CpuFramebuffer& inoutTarget);

} // namespace cr
