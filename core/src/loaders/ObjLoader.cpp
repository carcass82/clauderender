#include "cr/Log.h"
#include "cr/Scene.h"

#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

#include <filesystem>
#include <map>
#include <tuple>

namespace cr {

bool LoadObj(const std::string& path, Scene& scene)
{
    tinyobj::ObjReaderConfig config;
    config.triangulate = true;
    config.mtl_search_path = std::filesystem::path(path).parent_path().string();
    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(path, config)) {
        LogError("OBJ '{}': {}", path, reader.Error());
        return false;
    }
    if (!reader.Warning().empty())
        LogWarning("OBJ '{}': {}", path, reader.Warning());

    const auto& attrib = reader.GetAttrib();
    const auto& objMaterials = reader.GetMaterials();
    const int materialBase = int(scene.materials.size());
    const std::filesystem::path dir = std::filesystem::path(path).parent_path();

    // Textures are shared between materials: load each file once.
    std::map<std::string, int> textureIndex;
    auto loadTexture = [&](const std::string& name) -> int {
        if (name.empty()) return -1;
        if (auto it = textureIndex.find(name); it != textureIndex.end()) return it->second;
        Image image = Image::Load((dir / name).string());
        int index = image.IsValid() ? int(scene.images.size()) : -1;
        if (image.IsValid()) scene.images.push_back(std::move(image));
        textureIndex[name] = index;
        return index;
    };

    for (const auto& m : objMaterials) {
        Material mat;
        mat.name = m.name;
        mat.diffuse = glm::vec3(m.diffuse[0], m.diffuse[1], m.diffuse[2]);
        mat.specular = glm::vec3(m.specular[0], m.specular[1], m.specular[2]);
        mat.emissive = glm::vec3(m.emission[0], m.emission[1], m.emission[2]);
        mat.shininess = m.shininess > 0.0f ? m.shininess : 32.0f;
        mat.opacity = m.dissolve;
        mat.blend = mat.opacity < 1.0f;
        if (m.ior >= 1.0f) mat.ior = m.ior;
        mat.diffuseTexture = loadTexture(m.diffuse_texname);
        mat.normalTexture = loadTexture(!m.normal_texname.empty() ? m.normal_texname : m.bump_texname);
        mat.specularTexture = loadTexture(m.specular_texname);
        if (mat.diffuseTexture >= 0) mat.diffuse = glm::vec3(1.0f);
        scene.materials.push_back(mat);
    }
    if (objMaterials.empty())
        scene.materials.push_back(Material{.name = "default"});

    // One mesh per OBJ shape, one submesh per material used by the shape.
    for (const auto& shape : reader.GetShapes()) {
        MeshData mesh;
        mesh.name = shape.name;
        bool hasNormals = true;
        std::map<int, std::vector<uint32_t>> indicesByMaterial;
        std::map<std::tuple<int, int, int>, uint32_t> vertexCache;

        for (size_t f = 0; f < shape.mesh.indices.size() / 3; ++f) {
            int matId = shape.mesh.material_ids.empty() ? -1 : shape.mesh.material_ids[f];
            int material = materialBase + (matId < 0 || objMaterials.empty() ? 0 : matId);
            for (int k = 0; k < 3; ++k) {
                const tinyobj::index_t idx = shape.mesh.indices[f * 3 + k];
                auto key = std::make_tuple(idx.vertex_index, idx.normal_index, idx.texcoord_index);
                auto [it, inserted] = vertexCache.try_emplace(key, uint32_t(mesh.vertices.size()));
                if (inserted) {
                    Vertex v;
                    v.position = glm::vec3(attrib.vertices[3 * idx.vertex_index], attrib.vertices[3 * idx.vertex_index + 1],
                                           attrib.vertices[3 * idx.vertex_index + 2]);
                    if (idx.normal_index >= 0)
                        v.normal = glm::vec3(attrib.normals[3 * idx.normal_index], attrib.normals[3 * idx.normal_index + 1],
                                             attrib.normals[3 * idx.normal_index + 2]);
                    else
                        hasNormals = false;
                    if (idx.texcoord_index >= 0)
                        v.uv = glm::vec2(attrib.texcoords[2 * idx.texcoord_index],
                                     1.0f - attrib.texcoords[2 * idx.texcoord_index + 1]);
                    mesh.vertices.push_back(v);
                }
                indicesByMaterial[material].push_back(it->second);
            }
        }
        for (auto& [material, indices] : indicesByMaterial) {
            mesh.subMeshes.push_back({uint32_t(mesh.indices.size()), uint32_t(indices.size()), material});
            mesh.indices.insert(mesh.indices.end(), indices.begin(), indices.end());
        }
        if (!hasNormals) mesh.ComputeNormals();
        mesh.ComputeTangents();
        mesh.ComputeBounds();
        scene.instances.push_back({int(scene.meshes.size()), glm::mat4(1.0f)});
        scene.meshes.push_back(std::move(mesh));
    }
    return true;
}

} // namespace cr
