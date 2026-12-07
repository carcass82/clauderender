#include "ui/UiDraw.h"

#include "cr/ShaderLibrary.h"
#include "cr/base/Containers.h"
#include "cr/base/Math.h"
#include "cr/base/MathTransform.h"
#include "cr/base/MathTypes.h"

#include <imgui.h>

namespace cr
{

namespace
{

// ImDrawVert with the colour expanded to floats (the RHI has no byte vertex format).
struct UiVertex
{
	cr::Float2 Position;
	cr::Float2 Uv;
	cr::Float4 Color;
};

void Reserve(IRenderDevice& inDevice, BufferHandle& inoutBuffer, usize& inoutCapacity, usize inBytes, BufferType inType)
{
	if (inBytes <= inoutCapacity)
	{
		return;
	}
	inDevice.DestroyBuffer(inoutBuffer);
	inoutCapacity = inBytes * 2;
	inoutBuffer = inDevice.CreateBuffer({.Type = inType, .Size = inoutCapacity, .Dynamic = true, .DebugName = "ui"});
}

} // namespace

UiRhiDrawer::UiRhiDrawer(IRenderDevice& inDevice)
	: Device(inDevice)
{
}

UiRhiDrawer::~UiRhiDrawer()
{
	for (ImTextureData* texture : ImGui::GetPlatformIO().Textures)
	{
		if (texture->TexID != ImTextureID_Invalid)
		{
			Device.DestroyTexture({u32(texture->TexID)});
			texture->SetTexID(ImTextureID_Invalid);
			texture->SetStatus(ImTextureStatus_Destroyed);
		}
	}
	Device.DestroyBuffer(VertexBuffer);
	Device.DestroyBuffer(IndexBuffer);
	Device.DestroyBuffer(Uniforms);
	Device.DestroySampler(Sampler);
	Device.DestroyPipeline(Pipeline);
	Device.DestroyShader(Shader);
}

bool UiRhiDrawer::Init()
{
	Shader = LoadShader(Device, "ui");
	if (!Shader)
	{
		return false;
	}
	PipelineDesc desc;
	desc.Shader = Shader;
	desc.VertexLayout = {{{0, VertexFormat::eFLOAT2, 0}, {1, VertexFormat::eFLOAT2, 8}, {2, VertexFormat::eFLOAT4, 16}}, sizeof(UiVertex)};
	desc.Cull = CullMode::eNONE;
	desc.DepthTest = false;
	desc.DepthWrite = false;
	desc.Blend = BlendMode::eALPHA;
	desc.DebugName = "ui";
	Pipeline = Device.CreatePipeline(desc);
	Sampler = Device.CreateSampler({.Mipmaps = false, .Address = AddressMode::eCLAMP_TO_EDGE});
	Uniforms = Device.CreateBuffer({.Type = BufferType::eUNIFORM, .Size = 256, .Dynamic = true, .DebugName = "ui"});
	return Pipeline && Sampler && Uniforms;
}

// Creates, updates and destroys the textures the UI asks for (its font atlas).
void UiRhiDrawer::UpdateTextures(ImDrawData& inData)
{
	if (!inData.Textures)
	{
		return;
	}
	for (ImTextureData* texture : *inData.Textures)
	{
		if (texture->Status == ImTextureStatus_WantCreate)
		{
			const TextureHandle handle = Device.CreateTexture(
				{.Width = texture->Width, .Height = texture->Height, .Data = texture->GetPixels(), .DebugName = "ui font"});
			texture->SetTexID(ImTextureID(handle.Id));
			texture->SetStatus(ImTextureStatus_OK);
		}
		else if (texture->Status == ImTextureStatus_WantUpdates)
		{
			Device.UpdateTexture({u32(texture->TexID)}, texture->GetPixels());
			texture->SetStatus(ImTextureStatus_OK);
		}
		else if (texture->Status == ImTextureStatus_WantDestroy && texture->UnusedFrames > 0)
		{
			Device.DestroyTexture({u32(texture->TexID)});
			texture->SetTexID(ImTextureID_Invalid);
			texture->SetStatus(ImTextureStatus_Destroyed);
		}
	}
}

void UiRhiDrawer::Draw(ImDrawData& inData)
{
	UpdateTextures(inData);

	const cr::Int2 size = Device.BackbufferSize();
	if (inData.TotalVtxCount == 0 || size.x <= 0 || size.y <= 0)
	{
		return;
	}

	// All lists share one vertex and one index buffer, filled before the pass starts.
	cr::Array<UiVertex> vertices;
	cr::Array<ImDrawIdx> indices;
	vertices.reserve(usize(inData.TotalVtxCount));
	indices.reserve(usize(inData.TotalIdxCount));
	for (const ImDrawList* list : inData.CmdLists)
	{
		for (const ImDrawVert& v : list->VtxBuffer)
		{
			vertices.push_back({{v.pos.x, v.pos.y}, {v.uv.x, v.uv.y}, cr::UnpackUnorm8x4(v.col)});
		}
		indices.insert(indices.end(), list->IdxBuffer.begin(), list->IdxBuffer.end());
	}
	const usize vertexBytes = vertices.size() * sizeof(UiVertex);
	const usize indexBytes = indices.size() * sizeof(ImDrawIdx);
	Reserve(Device, VertexBuffer, VertexCapacity, vertexBytes, BufferType::eVERTEX);
	Reserve(Device, IndexBuffer, IndexCapacity, indexBytes, BufferType::eINDEX);
	Device.UpdateBuffer(VertexBuffer, vertices.data(), vertexBytes);
	Device.UpdateBuffer(IndexBuffer, indices.data(), indexBytes);

	// UI coordinates (origin top left) to clip space (y up).
	const float sx = 2.0f / inData.DisplaySize.x, sy = 2.0f / inData.DisplaySize.y;
	const cr::Float4 transform(sx, -sy, -1.0f - inData.DisplayPos.x * sx, 1.0f + inData.DisplayPos.y * sy);
	Device.UpdateBuffer(Uniforms, &transform, sizeof(transform));

	Device.BeginPass({.ClearColor = false, .ClearDepth = false, .DebugName = "UI"});
	Device.SetPipeline(Pipeline);
	Device.SetVertexBuffer(VertexBuffer);
	Device.SetIndexBuffer(IndexBuffer, sizeof(ImDrawIdx) == 2 ? IndexType::eU_INT16 : IndexType::eU_INT32);
	Device.BindUniformBuffer(0, Uniforms);

	u32 firstIndex = 0;
	i32 baseVertex = 0;
	for (const ImDrawList* list : inData.CmdLists)
	{
		for (const ImDrawCmd& cmd : list->CmdBuffer)
		{
			const ImVec2 scale = inData.FramebufferScale, origin = inData.DisplayPos;
			const int x0 = cr::Max(int((cmd.ClipRect.x - origin.x) * scale.x), 0);
			const int y0 = cr::Max(int((cmd.ClipRect.y - origin.y) * scale.y), 0);
			const int x1 = cr::Min(int((cmd.ClipRect.z - origin.x) * scale.x), size.x);
			const int y1 = cr::Min(int((cmd.ClipRect.w - origin.y) * scale.y), size.y);
			if (x1 <= x0 || y1 <= y0)
			{
				continue;
			}
			Device.SetScissor(x0, size.y - y1, x1 - x0, y1 - y0);
			Device.BindTexture(0, {u32(cmd.GetTexID())}, Sampler);
			Device.DrawIndexed(cmd.ElemCount, firstIndex + cmd.IdxOffset, baseVertex + i32(cmd.VtxOffset));
		}
		firstIndex += u32(list->IdxBuffer.Size);
		baseVertex += list->VtxBuffer.Size;
	}
	Device.EndPass();
}

} // namespace cr
