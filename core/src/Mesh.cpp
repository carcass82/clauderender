#include "cr/Mesh.h"

#include "cr/Scene.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"

namespace cr
{

void Bounds::Expand(const cr::Float3& inP)
{
	Min = cr::Min(Min, inP);
	Max = cr::Max(Max, inP);
}

void Bounds::Expand(const Bounds& inB)
{
	if (!inB.IsValid())
	{
		return;
	}
	Expand(inB.Min);
	Expand(inB.Max);
}

void MeshData::ComputeBounds()
{
	LocalBounds = {};
	for (const Vertex& v : Vertices)
	{
		LocalBounds.Expand(v.Position);
	}
}

void MeshData::ComputeNormals()
{
	for (Vertex& v : Vertices)
	{
		v.Normal = cr::Float3(0.0f);
	}
	for (usize i = 0; i + 2 < Indices.size(); i += 3)
	{
		Vertex& a = Vertices[Indices[i]];
		Vertex& b = Vertices[Indices[i + 1]];
		Vertex& c = Vertices[Indices[i + 2]];
		// Not normalized: larger triangles weigh more.
		cr::Float3 n = cr::Cross(b.Position - a.Position, c.Position - a.Position);
		a.Normal += n;
		b.Normal += n;
		c.Normal += n;
	}
	for (Vertex& v : Vertices)
	{
		f32 len = cr::Length(v.Normal);
		v.Normal = len > 0.0f ? v.Normal / len : cr::Float3(0.0f, 1.0f, 0.0f);
	}
}

void MeshData::ComputeTangents()
{
	// Per-triangle tangents accumulated per vertex (Lengyel's method).
	cr::Array<cr::Float3> tan(Vertices.size(), cr::Float3(0.0f));
	cr::Array<cr::Float3> bitan(Vertices.size(), cr::Float3(0.0f));
	for (usize i = 0; i + 2 < Indices.size(); i += 3)
	{
		u32 i0 = Indices[i], i1 = Indices[i + 1], i2 = Indices[i + 2];
		const Vertex &a = Vertices[i0], &b = Vertices[i1], &c = Vertices[i2];
		cr::Float3 e1 = b.Position - a.Position, e2 = c.Position - a.Position;
		cr::Float2 d1 = b.Uv - a.Uv, d2 = c.Uv - a.Uv;
		f32 det = d1.x * d2.y - d2.x * d1.y;
		if (cr::Abs(det) < 1e-12f)
		{
			continue;
		}
		f32 r = 1.0f / det;
		cr::Float3 t = (e1 * d2.y - e2 * d1.y) * r;
		cr::Float3 bt = (e2 * d1.x - e1 * d2.x) * r;
		for (u32 idx : {i0, i1, i2})
		{
			tan[idx] += t;
			bitan[idx] += bt;
		}
	}
	for (usize i = 0; i < Vertices.size(); ++i)
	{
		const cr::Float3& n = Vertices[i].Normal;
		cr::Float3 t = tan[i] - n * cr::Dot(n, tan[i]); // Gram-Schmidt
		if (cr::Dot(t, t) < 1e-12f)
		{
			// No usable UVs: pick any vector perpendicular to the normal.
			t = cr::Abs(n.x) < 0.9f ? cr::Cross(n, cr::Float3(1, 0, 0)) : cr::Cross(n, cr::Float3(0, 1, 0));
		}
		t = cr::Normalize(t);
		f32 w = cr::Dot(cr::Cross(n, t), bitan[i]) < 0.0f ? -1.0f : 1.0f;
		Vertices[i].Tangent = cr::Float4(t, w);
	}
}

Bounds Scene::ComputeBounds() const
{
	Bounds result;
	for (const MeshInstance& inst : Instances)
	{
		const Bounds& b = Meshes[inst.MeshIndex].LocalBounds;
		if (!b.IsValid())
		{
			continue;
		}
		// Transform the 8 corners.
		for (i32 c = 0; c < 8; ++c)
		{
			cr::Float3 p((c & 1) ? b.Max.x : b.Min.x, (c & 2) ? b.Max.y : b.Min.y, (c & 4) ? b.Max.z : b.Min.z);
			result.Expand(cr::Float3(inst.Transform * cr::Float4(p, 1.0f)));
		}
	}
	return result;
}

bool Scene::IsCutOut(const Material& inMaterial) const
{
	if (inMaterial.Blend)
	{
		return false;
	}
	if (inMaterial.BaseColorTexture < 0)
	{
		return inMaterial.Opacity < 0.5f;
	}
	const cr::Array<u8>& pixels = Images[usize(inMaterial.BaseColorTexture)].Pixels;
	for (usize i = 3; i < pixels.size(); i += 4)
	{
		if (inMaterial.Opacity * f32(pixels[i]) < 0.5f * 255.0f)
		{
			return true;
		}
	}
	return false;
}

} // namespace cr
