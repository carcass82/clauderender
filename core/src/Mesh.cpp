#include "cr/Mesh.h"
#include "cr/Scene.h"

#include <glm/geometric.hpp>
#include <glm/mat4x4.hpp>

#include <cmath>

namespace cr {

void Bounds::Expand(const glm::vec3& p)
{
    min = glm::min(min, p);
    max = glm::max(max, p);
}

void Bounds::Expand(const Bounds& b)
{
    if (!b.IsValid()) return;
    Expand(b.min);
    Expand(b.max);
}

void MeshData::ComputeBounds()
{
    bounds = {};
    for (const Vertex& v : vertices)
        bounds.Expand(v.position);
}

void MeshData::ComputeNormals()
{
    for (Vertex& v : vertices)
        v.normal = glm::vec3(0.0f);
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        Vertex& a = vertices[indices[i]];
        Vertex& b = vertices[indices[i + 1]];
        Vertex& c = vertices[indices[i + 2]];
        // Not normalized: larger triangles weigh more.
        glm::vec3 n = glm::cross(b.position - a.position, c.position - a.position);
        a.normal += n;
        b.normal += n;
        c.normal += n;
    }
    for (Vertex& v : vertices) {
        float len = glm::length(v.normal);
        v.normal = len > 0.0f ? v.normal / len : glm::vec3(0.0f, 1.0f, 0.0f);
    }
}

void MeshData::ComputeTangents()
{
    // Per-triangle tangents accumulated per vertex (Lengyel's method).
    std::vector<glm::vec3> tan(vertices.size(), glm::vec3(0.0f));
    std::vector<glm::vec3> bitan(vertices.size(), glm::vec3(0.0f));
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        uint32_t i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
        const Vertex &a = vertices[i0], &b = vertices[i1], &c = vertices[i2];
        glm::vec3 e1 = b.position - a.position, e2 = c.position - a.position;
        glm::vec2 d1 = b.uv - a.uv, d2 = c.uv - a.uv;
        float det = d1.x * d2.y - d2.x * d1.y;
        if (std::abs(det) < 1e-12f) continue;
        float r = 1.0f / det;
        glm::vec3 t = (e1 * d2.y - e2 * d1.y) * r;
        glm::vec3 bt = (e2 * d1.x - e1 * d2.x) * r;
        for (uint32_t idx : {i0, i1, i2}) {
            tan[idx] += t;
            bitan[idx] += bt;
        }
    }
    for (size_t i = 0; i < vertices.size(); ++i) {
        const glm::vec3& n = vertices[i].normal;
        glm::vec3 t = tan[i] - n * glm::dot(n, tan[i]);   // Gram-Schmidt
        if (glm::dot(t, t) < 1e-12f) {
            // No usable UVs: pick any vector perpendicular to the normal.
            t = std::abs(n.x) < 0.9f ? glm::cross(n, glm::vec3(1, 0, 0)) : glm::cross(n, glm::vec3(0, 1, 0));
        }
        t = glm::normalize(t);
        float w = glm::dot(glm::cross(n, t), bitan[i]) < 0.0f ? -1.0f : 1.0f;
        vertices[i].tangent = glm::vec4(t, w);
    }
}

Bounds Scene::ComputeBounds() const
{
    Bounds result;
    for (const MeshInstance& inst : instances) {
        const Bounds& b = meshes[inst.meshIndex].bounds;
        if (!b.IsValid()) continue;
        // Transform the 8 corners.
        for (int c = 0; c < 8; ++c) {
            glm::vec3 p((c & 1) ? b.max.x : b.min.x, (c & 2) ? b.max.y : b.min.y, (c & 4) ? b.max.z : b.min.z);
            result.Expand(glm::vec3(inst.transform * glm::vec4(p, 1.0f)));
        }
    }
    return result;
}

} // namespace cr
