#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace cr
{

struct Vertex
{
	glm::vec3 Position{0.0f};
	glm::vec3 Normal{0.0f, 1.0f, 0.0f};
	glm::vec2 Uv{0.0f};
	glm::vec4 Tangent{1.0f, 0.0f, 0.0f, 1.0f}; // w = bitangent sign
};

struct Bounds
{
	glm::vec3 Min{1e30f};
	glm::vec3 Max{-1e30f};

	void Expand(const glm::vec3& inP);
	void Expand(const Bounds& inB);
	glm::vec3 Center() const { return (Min + Max) * 0.5f; }
	glm::vec3 Extent() const { return Max - Min; }
	bool IsValid() const { return Min.x <= Max.x; }
};

// A range of indices drawn with one material.
struct SubMesh
{
	u32 FirstIndex = 0;
	u32 IndexCount = 0;
	int MaterialIndex = 0;
};

struct CR_API MeshData
{
	std::string Name;
	std::vector<Vertex> Vertices;
	std::vector<u32> Indices;
	std::vector<SubMesh> SubMeshes;
	Bounds Bounds;

	void ComputeBounds();
	void ComputeNormals();  // smooth normals from triangles
	void ComputeTangents(); // needs normals + uvs
};

} // namespace cr
