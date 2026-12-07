#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"
#include "cr/base/String.h"

namespace cr
{

struct Vertex
{
	cr::Float3 Position{0.0f};
	cr::Float3 Normal{0.0f, 1.0f, 0.0f};
	cr::Float2 Uv{0.0f};
	cr::Float4 Tangent{1.0f, 0.0f, 0.0f, 1.0f}; // w = bitangent sign
};

struct Bounds
{
	cr::Float3 Min{1e30f};
	cr::Float3 Max{-1e30f};

	void Expand(const cr::Float3& inP);
	void Expand(const Bounds& inB);
	cr::Float3 Center() const { return (Min + Max) * 0.5f; }
	cr::Float3 Extent() const { return Max - Min; }
	bool IsValid() const { return Min.x <= Max.x; }
};

// A range of indices drawn with one material.
struct SubMesh
{
	u32 FirstIndex = 0;
	u32 IndexCount = 0;
	i32 MaterialIndex = 0;
};

struct CR_API MeshData
{
	cr::String Name;
	cr::Array<Vertex> Vertices;
	cr::Array<u32> Indices;
	cr::Array<SubMesh> SubMeshes;
	Bounds LocalBounds;

	void ComputeBounds();
	void ComputeNormals();  // smooth normals from triangles
	void ComputeTangents(); // needs normals + uvs
};

} // namespace cr
