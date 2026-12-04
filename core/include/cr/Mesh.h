#pragma once

#include "cr/Platform.h"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace cr {

struct Vertex {
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec2 uv{0.0f};
    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f};   // w = bitangent sign
};

struct Bounds {
    glm::vec3 min{1e30f};
    glm::vec3 max{-1e30f};

    void Expand(const glm::vec3& p);
    void Expand(const Bounds& b);
    glm::vec3 Center() const { return (min + max) * 0.5f; }
    glm::vec3 Extent() const { return max - min; }
    bool IsValid() const { return min.x <= max.x; }
};

// A range of indices drawn with one material.
struct SubMesh {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    int materialIndex = 0;
};

struct CR_API MeshData {
    std::string name;
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<SubMesh> subMeshes;
    Bounds bounds;

    void ComputeBounds();
    void ComputeNormals();    // smooth normals from triangles
    void ComputeTangents();   // needs normals + uvs
};

} // namespace cr
