// UI drawing for kernels without rasterization: a small triangle rasterizer that blends the UI
// into their CpuFramebuffer (RGBA8, top row first).

#include "ui/UiDraw.h"

#include "cr/RendererOnlyDevice.h"
#include "cr/base/Math.h"
#include "cr/base/MathTransform.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"

#include <imgui.h>

namespace cr
{

namespace
{

constexpr i64 kSUB_PIXEL = 256;

struct Corner
{
	i64 X, Y; // fixed point pixels
	cr::Float2 Uv;
	cr::Float4 Color;
};

struct ClipBox
{
	i32 X0, Y0, X1, Y1; // pixels, X1/Y1 excluded
};

// Bilinear, clamped: what the sampler of the RHI path does.
cr::Float4 Sample(const ImTextureData& inTexture, cr::Float2 inUv)
{
	const f32 x = inUv.x * f32(inTexture.Width) - 0.5f, y = inUv.y * f32(inTexture.Height) - 0.5f;
	const f32 left = cr::Floor(x), top = cr::Floor(y);
	const f32 fx = x - left, fy = y - top;
	auto texel = [&](i32 inX, i32 inY)
	{
		const i32 cx = cr::Clamp(inX, 0, inTexture.Width - 1), cy = cr::Clamp(inY, 0, inTexture.Height - 1);
		u32 value = 0;
		cr::MemCopy(&value, inTexture.Pixels + (usize(cy) * inTexture.Width + cx) * 4, 4);
		return cr::UnpackUnorm8x4(value);
	};
	const i32 ix = i32(left), iy = i32(top);
	return cr::Mix(cr::Mix(texel(ix, iy), texel(ix + 1, iy), fx), cr::Mix(texel(ix, iy + 1), texel(ix + 1, iy + 1), fx), fy);
}

// Positive when `inX, inY` is on the inner side of the edge a -> b (clockwise triangles, y down).
i64 Edge(const Corner& inA, const Corner& inB, i64 inX, i64 inY)
{
	return (inB.X - inA.X) * (inY - inA.Y) - (inB.Y - inA.Y) * (inX - inA.X);
}

// Top-left fill rule: a pixel on an edge shared by two triangles is drawn once.
i64 EdgeBias(const Corner& inA, const Corner& inB)
{
	const bool top = inA.Y == inB.Y && inB.X > inA.X;
	const bool left = inB.Y < inA.Y;
	return top || left ? 0 : -1;
}

void DrawTriangle(Corner inA, Corner inB, Corner inC, const ImTextureData& inTexture, const ClipBox& inClip, CpuFramebuffer& inoutTarget)
{
	i64 area = Edge(inA, inB, inC.X, inC.Y);
	if (area == 0)
	{
		return;
	}
	if (area < 0)
	{
		cr::Swap(inB, inC);
		area = -area;
	}
	const i32 x0 = cr::Max(inClip.X0, i32(cr::Min({inA.X, inB.X, inC.X}) / kSUB_PIXEL));
	const i32 y0 = cr::Max(inClip.Y0, i32(cr::Min({inA.Y, inB.Y, inC.Y}) / kSUB_PIXEL));
	const i32 x1 = cr::Min(inClip.X1, i32(cr::Max({inA.X, inB.X, inC.X}) / kSUB_PIXEL) + 1);
	const i32 y1 = cr::Min(inClip.Y1, i32(cr::Max({inA.Y, inB.Y, inC.Y}) / kSUB_PIXEL) + 1);
	const i64 biasA = EdgeBias(inB, inC), biasB = EdgeBias(inC, inA), biasC = EdgeBias(inA, inB);

	for (i32 y = y0; y < y1; ++y)
	{
		for (i32 x = x0; x < x1; ++x)
		{
			const i64 px = x * kSUB_PIXEL + kSUB_PIXEL / 2, py = y * kSUB_PIXEL + kSUB_PIXEL / 2;
			const i64 wa = Edge(inB, inC, px, py), wb = Edge(inC, inA, px, py), wc = Edge(inA, inB, px, py);
			if (wa + biasA < 0 || wb + biasB < 0 || wc + biasC < 0)
			{
				continue;
			}
			const f32 a = f32(wa) / f32(area), b = f32(wb) / f32(area), c = f32(wc) / f32(area);
			const cr::Float4 color = (inA.Color * a + inB.Color * b + inC.Color * c) * Sample(inTexture, inA.Uv * a + inB.Uv * b + inC.Uv * c);
			u32& pixel = inoutTarget.Pixels[usize(y) * inoutTarget.Width + x];
			cr::Float4 blended = cr::Mix(cr::UnpackUnorm8x4(pixel), color, color.a);
			blended.a = 1.0f;
			pixel = cr::PackUnorm8x4(blended);
		}
	}
}

} // namespace

void DrawUiCpu(ImDrawData& inData, CpuFramebuffer& inoutTarget)
{
	// The textures stay in the UI's own memory: the id is the ImTextureData itself.
	if (inData.Textures)
	{
		for (ImTextureData* texture : *inData.Textures)
		{
			if (texture->Status == ImTextureStatus_WantDestroy)
			{
				texture->SetTexID(ImTextureID_Invalid);
				texture->SetStatus(ImTextureStatus_Destroyed);
			}
			else if (texture->Status != ImTextureStatus_OK)
			{
				texture->SetTexID(ImTextureID(reinterpret_cast<usize>(texture)));
				texture->SetStatus(ImTextureStatus_OK);
			}
		}
	}
	if (inoutTarget.Pixels.empty())
	{
		return;
	}

	const ImVec2 scale = inData.FramebufferScale, origin = inData.DisplayPos;
	for (const ImDrawList* list : inData.CmdLists)
	{
		for (const ImDrawCmd& cmd : list->CmdBuffer)
		{
			const ClipBox clip{cr::Max(i32((cmd.ClipRect.x - origin.x) * scale.x), 0),
			                   cr::Max(i32((cmd.ClipRect.y - origin.y) * scale.y), 0),
			                   cr::Min(i32((cmd.ClipRect.z - origin.x) * scale.x), inoutTarget.Width),
			                   cr::Min(i32((cmd.ClipRect.w - origin.y) * scale.y), inoutTarget.Height)};
			const ImTextureData& texture = *reinterpret_cast<const ImTextureData*>(usize(cmd.GetTexID()));
			auto corner = [&](u32 inIndex)
			{
				const ImDrawVert& v = list->VtxBuffer[i32(cmd.VtxOffset + list->IdxBuffer[i32(cmd.IdxOffset + inIndex)])];
				return Corner{cr::LLRound((v.pos.x - origin.x) * scale.x * f32(kSUB_PIXEL)),
				              cr::LLRound((v.pos.y - origin.y) * scale.y * f32(kSUB_PIXEL)),
				              {v.uv.x, v.uv.y},
				              cr::UnpackUnorm8x4(v.col)};
			};
			for (u32 i = 0; i + 2 < cmd.ElemCount; i += 3)
			{
				DrawTriangle(corner(i), corner(i + 1), corner(i + 2), texture, clip, inoutTarget);
			}
		}
	}
}

} // namespace cr
