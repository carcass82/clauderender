#include "cr/Mesh.h"
#include "cr/Scene.h"
#include "cr/Types.h"

#include <glm/geometric.hpp>
#include <glm/mat4x4.hpp>

#include <cmath>

namespace cr
{

void Bounds::Expand(const glm::vec3& inP)
{
	Min = glm::min(Min, inP);
	Max = glm::max(Max, inP);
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
	Bounds = {};
	for (const Vertex& v : Vertices)
	{
		Bounds.Expand(v.Position);
	}
}

void MeshData::ComputeNormals()
{
	for (Vertex& v : Vertices)
	{
		v.Normal = glm::vec3(0.0f);
	}
	for (usize i = 0; i + 2 < Indices.size(); i += 3)
	{
		Vertex& a = Vertices[Indices[i]];
		Vertex& b = Vertices[Indices[i + 1]];
		Vertex& c = Vertices[Indices[i + 2]];
		// Not normalized: larger triangles weigh more.
		glm::vec3 n = glm::cross(b.Position - a.Position, c.Position - a.Position);
		a.Normal += n;
		b.Normal += n;
		c.Normal += n;
	}
	for (Vertex& v : Vertices)
	{
		float len = glm::length(v.Normal);
		v.Normal = len > 0.0f ? v.Normal / len : glm::vec3(0.0f, 1.0f, 0.0f);
	}
}

void MeshData::ComputeTangents()
{
	// Per-triangle tangents accumulated per vertex (Lengyel's method).
	std::vector<glm::vec3> tan(Vertices.size(), glm::vec3(0.0f));
	std::vector<glm::vec3> bitan(Vertices.size(), glm::vec3(0.0f));
	for (usize i = 0; i + 2 < Indices.size(); i += 3)
	{
		u32 i0 = Indices[i], i1 = Indices[i + 1], i2 = Indices[i + 2];
		const Vertex &a = Vertices[i0], &b = Vertices[i1], &c = Vertices[i2];
		glm::vec3 e1 = b.Position - a.Position, e2 = c.Position - a.Position;
		glm::vec2 d1 = b.Uv - a.Uv, d2 = c.Uv - a.Uv;
		float det = d1.x * d2.y - d2.x * d1.y;
		if (std::abs(det) < 1e-12f)
		{
			continue;
		}
		float r = 1.0f / det;
		glm::vec3 t = (e1 * d2.y - e2 * d1.y) * r;
		glm::vec3 bt = (e2 * d1.x - e1 * d2.x) * r;
		for (u32 idx : {i0, i1, i2})
		{
			tan[idx] += t;
			bitan[idx] += bt;
		}
	}
	for (usize i = 0; i < Vertices.size(); ++i)
	{
		const glm::vec3& n = Vertices[i].Normal;
		glm::vec3 t = tan[i] - n * glm::dot(n, tan[i]); // Gram-Schmidt
		if (glm::dot(t, t) < 1e-12f)
		{
			// No usable UVs: pick any vector perpendicular to the normal.
			t = std::abs(n.x) < 0.9f ? glm::cross(n, glm::vec3(1, 0, 0)) : glm::cross(n, glm::vec3(0, 1, 0));
		}
		t = glm::normalize(t);
		float w = glm::dot(glm::cross(n, t), bitan[i]) < 0.0f ? -1.0f : 1.0f;
		Vertices[i].Tangent = glm::vec4(t, w);
	}
}

Bounds Scene::ComputeBounds() const
{
	Bounds result;
	for (const MeshInstance& inst : Instances)
	{
		const Bounds& b = Meshes[inst.MeshIndex].Bounds;
		if (!b.IsValid())
		{
			continue;
		}
		// Transform the 8 corners.
		for (int c = 0; c < 8; ++c)
		{
			glm::vec3 p((c & 1) ? b.Max.x : b.Min.x, (c & 2) ? b.Max.y : b.Min.y, (c & 4) ? b.Max.z : b.Min.z);
			result.Expand(glm::vec3(inst.Transform * glm::vec4(p, 1.0f)));
		}
	}
	return result;
}

} // namespace cr
