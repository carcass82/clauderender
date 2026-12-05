// glTF 2.0 loader (.gltf / .glb) built on tinygltf v2 (external/tinygltf).

#include "cr/Log.h"
#include "cr/Scene.h"
#include "loaders/CompressedImage.h"

// tinygltf uses the system nlohmann_json and stb, like the rest of core.
// stb's implementation lives in Image.cpp; here we only need its declarations.
#include <nlohmann/json.hpp>
#include <stb_image.h>
#include <stb_image_write.h>
#define TINYGLTF_IMPLEMENTATION
#define TINYGLTF_NO_INCLUDE_JSON
#define TINYGLTF_NO_INCLUDE_STB_IMAGE
#define TINYGLTF_NO_INCLUDE_STB_IMAGE_WRITE
#include <tiny_gltf.h>

#include <glm/ext/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <map>

namespace cr {

namespace {

struct GltfContext {
    const tinygltf::Model& model;
    Scene& scene;
    int materialBase = 0;              // index of the first glTF material in Scene::materials
    std::map<int, int> images;         // glTF image -> Scene::images index (-1 if unusable)
    std::map<int, int> meshes;         // glTF mesh -> Scene::meshes index
};

glm::vec3 ToVec3(const std::vector<double>& v, glm::vec3 fallback)
{
    return v.size() >= 3 ? glm::vec3(float(v[0]), float(v[1]), float(v[2])) : fallback;
}

// Converts a decoded glTF image (1-4 channels, 8 or 16 bits) to an RGBA8 cr::Image.
Image ConvertImage(const tinygltf::Image& src)
{
    Image image;
    if (src.width <= 0 || src.height <= 0 || src.image.empty() || src.component < 1 || src.component > 4 ||
        (src.bits != 8 && src.bits != 16)) {
        LogWarning("glTF: image '{}' has an unsupported layout, skipped", src.name.empty() ? src.uri : src.name);
        return image;
    }
    image.width = src.width;
    image.height = src.height;
    image.path = src.uri;
    image.pixels.resize(size_t(src.width) * src.height * 4);
    const size_t bytesPerChannel = src.bits / 8;
    for (size_t i = 0; i < size_t(src.width) * src.height; ++i) {
        uint8_t c[4] = {0, 0, 0, 255};
        for (int k = 0; k < src.component; ++k) {
            // 16-bit data is little endian: keep the most significant byte.
            c[k] = src.image[(i * src.component + k) * bytesPerChannel + (bytesPerChannel - 1)];
        }
        if (src.component <= 2) {   // grey (+ alpha)
            c[3] = src.component == 2 ? c[1] : 255;
            c[1] = c[2] = c[0];
        }
        std::memcpy(&image.pixels[i * 4], c, 4);
    }
    return image;
}

// tinygltf decodes images itself (with stb): hand DDS and KTX ones to our decoder.
bool LoadImageData(tinygltf::Image* image, const int index, std::string* error, std::string* warning, int width,
                   int height, const unsigned char* bytes, int size, void* userData)
{
    if (size <= 0 || !IsDdsOrKtx(bytes, size_t(size)))
        return tinygltf::LoadImageData(image, index, error, warning, width, height, bytes, size, userData);
    Image decoded;
    std::string reason;
    if (!DecodeDdsOrKtx(bytes, size_t(size), decoded, reason)) {
        if (error) *error += "image " + std::to_string(index) + ": " + reason + "\n";
        return false;
    }
    image->width = decoded.width;
    image->height = decoded.height;
    image->component = 4;
    image->bits = 8;
    image->pixel_type = TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE;
    image->image = std::move(decoded.pixels);
    return true;
}

int LoadTexture(GltfContext& ctx, int textureIndex)
{
    if (textureIndex < 0 || textureIndex >= int(ctx.model.textures.size())) return -1;
    int source = ctx.model.textures[textureIndex].source;
    if (source < 0 || source >= int(ctx.model.images.size())) return -1;
    if (auto it = ctx.images.find(source); it != ctx.images.end()) return it->second;

    Image image = ConvertImage(ctx.model.images[source]);
    int index = image.IsValid() ? int(ctx.scene.images.size()) : -1;
    if (image.IsValid()) ctx.scene.images.push_back(std::move(image));
    ctx.images[source] = index;
    return index;
}

// Maps the glTF metallic-roughness material to Blinn-Phong (approximate).
Material ConvertMaterial(GltfContext& ctx, const tinygltf::Material& m)
{
    const auto& pbr = m.pbrMetallicRoughness;
    Material mat;
    mat.name = m.name;
    mat.diffuse = ToVec3(pbr.baseColorFactor, glm::vec3(1.0f));
    mat.opacity = pbr.baseColorFactor.size() >= 4 ? float(pbr.baseColorFactor[3]) : 1.0f;
    if (m.alphaMode == "OPAQUE") mat.opacity = 1.0f;   // alpha is ignored for opaque materials
    mat.blend = m.alphaMode == "BLEND";
    if (auto it = m.extensions.find("KHR_materials_transmission"); it != m.extensions.end())
        if (it->second.Has("transmissionFactor"))
            mat.transmission = std::clamp(float(it->second.Get("transmissionFactor").GetNumberAsDouble()), 0.0f, 1.0f);
    if (auto it = m.extensions.find("KHR_materials_ior"); it != m.extensions.end())
        if (it->second.Has("ior")) mat.ior = std::max(float(it->second.Get("ior").GetNumberAsDouble()), 1.0f);
    float roughness = std::clamp(float(pbr.roughnessFactor), 0.0f, 1.0f);
    float r4 = roughness * roughness * roughness * roughness;
    mat.shininess = std::clamp(2.0f / std::max(r4, 1e-4f) - 2.0f, 1.0f, 2048.0f);
    float metallic = std::clamp(float(pbr.metallicFactor), 0.0f, 1.0f);
    mat.specular = glm::mix(glm::vec3(0.04f), mat.diffuse, metallic);
    mat.diffuse *= 1.0f - metallic;
    mat.diffuseTexture = LoadTexture(ctx, pbr.baseColorTexture.index);
    mat.normalTexture = LoadTexture(ctx, m.normalTexture.index);
    mat.emissive = ToVec3(m.emissiveFactor, glm::vec3(0.0f));
    return mat;
}

// Reads an accessor as `components` floats per element (normalized integers are converted).
// shortcut: sparse accessors are not supported; add them if a model needs them.
bool ReadFloats(const tinygltf::Model& model, int accessorIndex, int components, std::vector<float>& out)
{
    if (accessorIndex < 0 || accessorIndex >= int(model.accessors.size())) return false;
    const tinygltf::Accessor& acc = model.accessors[accessorIndex];
    if (acc.bufferView < 0 || acc.sparse.isSparse ||
        tinygltf::GetNumComponentsInType(uint32_t(acc.type)) != components)
        return false;
    const tinygltf::BufferView& view = model.bufferViews[acc.bufferView];
    const tinygltf::Buffer& buffer = model.buffers[view.buffer];
    const int componentSize = tinygltf::GetComponentSizeInBytes(uint32_t(acc.componentType));
    const int stride = acc.ByteStride(view);
    if (componentSize <= 0 || stride <= 0) return false;
    const size_t start = view.byteOffset + acc.byteOffset;
    if (acc.count > 0 && start + (acc.count - 1) * size_t(stride) + size_t(components) * componentSize > buffer.data.size())
        return false;

    out.resize(acc.count * components);
    for (size_t i = 0; i < acc.count; ++i) {
        const uint8_t* element = buffer.data.data() + start + i * stride;
        for (int c = 0; c < components; ++c) {
            const uint8_t* p = element + c * componentSize;
            float v = 0.0f;
            switch (acc.componentType) {
            case TINYGLTF_COMPONENT_TYPE_FLOAT: std::memcpy(&v, p, 4); break;
            case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE: v = *p / 255.0f; break;
            case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
                uint16_t s;
                std::memcpy(&s, p, 2);
                v = s / 65535.0f;
                break;
            }
            default: return false;   // other types are not valid for the attributes we read
            }
            out[i * components + c] = v;
        }
    }
    return true;
}

bool ReadIndices(const tinygltf::Model& model, int accessorIndex, std::vector<uint32_t>& out)
{
    if (accessorIndex < 0 || accessorIndex >= int(model.accessors.size())) return false;
    const tinygltf::Accessor& acc = model.accessors[accessorIndex];
    if (acc.bufferView < 0 || acc.sparse.isSparse || acc.type != TINYGLTF_TYPE_SCALAR) return false;
    const tinygltf::BufferView& view = model.bufferViews[acc.bufferView];
    const tinygltf::Buffer& buffer = model.buffers[view.buffer];
    const int size = tinygltf::GetComponentSizeInBytes(uint32_t(acc.componentType));
    const int stride = acc.ByteStride(view);
    const size_t start = view.byteOffset + acc.byteOffset;
    if (size <= 0 || stride <= 0 ||
        (acc.count > 0 && start + (acc.count - 1) * size_t(stride) + size_t(size) > buffer.data.size()))
        return false;

    out.resize(acc.count);
    for (size_t i = 0; i < acc.count; ++i) {
        const uint8_t* p = buffer.data.data() + start + i * stride;
        switch (acc.componentType) {
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE: out[i] = *p; break;
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
            uint16_t s;
            std::memcpy(&s, p, 2);
            out[i] = s;
            break;
        }
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT: std::memcpy(&out[i], p, 4); break;
        default: return false;
        }
    }
    return true;
}

int ConvertMesh(GltfContext& ctx, int meshIndex)
{
    if (auto it = ctx.meshes.find(meshIndex); it != ctx.meshes.end()) return it->second;
    const tinygltf::Mesh& gm = ctx.model.meshes[meshIndex];

    MeshData mesh;
    mesh.name = gm.name;
    bool needNormals = false, needTangents = false;
    for (const tinygltf::Primitive& prim : gm.primitives) {
        if (prim.mode != TINYGLTF_MODE_TRIANGLES && prim.mode != -1) continue;   // -1 = default (triangles)
        auto attribute = [&](const char* name) {
            auto it = prim.attributes.find(name);
            return it != prim.attributes.end() ? it->second : -1;
        };

        std::vector<float> pos, nrm, uv, tan;
        if (!ReadFloats(ctx.model, attribute("POSITION"), 3, pos)) {
            LogWarning("glTF: mesh '{}' has a primitive without readable positions, skipped", gm.name);
            continue;
        }
        const size_t count = pos.size() / 3;
        bool hasNormals = ReadFloats(ctx.model, attribute("NORMAL"), 3, nrm) && nrm.size() == count * 3;
        bool hasUVs = ReadFloats(ctx.model, attribute("TEXCOORD_0"), 2, uv) && uv.size() == count * 2;
        bool hasTangents = ReadFloats(ctx.model, attribute("TANGENT"), 4, tan) && tan.size() == count * 4;

        auto base = uint32_t(mesh.vertices.size());
        for (size_t v = 0; v < count; ++v) {
            Vertex vert;
            vert.position = glm::make_vec3(&pos[v * 3]);
            if (hasNormals) vert.normal = glm::make_vec3(&nrm[v * 3]);
            if (hasUVs) vert.uv = glm::make_vec2(&uv[v * 2]);   // glTF UV origin is top-left, like cr::Image
            if (hasTangents) vert.tangent = glm::make_vec4(&tan[v * 4]);
            mesh.vertices.push_back(vert);
        }
        needNormals |= !hasNormals;
        needTangents |= !hasTangents;

        std::vector<uint32_t> indices;
        if (prim.indices >= 0) {
            if (!ReadIndices(ctx.model, prim.indices, indices)) {
                LogWarning("glTF: mesh '{}' has unreadable indices, primitive skipped", gm.name);
                mesh.vertices.resize(base);
                continue;
            }
        } else {
            indices.resize(count);
            for (size_t i = 0; i < count; ++i) indices[i] = uint32_t(i);
        }
        auto first = uint32_t(mesh.indices.size());
        for (uint32_t i : indices) {
            if (i >= count) {   // out of range: keep the mesh valid
                LogWarning("glTF: mesh '{}' has an index out of range", gm.name);
                i = 0;
            }
            mesh.indices.push_back(base + i);
        }
        int material = prim.material >= 0 ? ctx.materialBase + prim.material
                                          : ctx.materialBase + int(ctx.model.materials.size());   // default
        mesh.subMeshes.push_back({first, uint32_t(mesh.indices.size()) - first, material});
    }
    if (needNormals) mesh.ComputeNormals();
    if (needTangents) mesh.ComputeTangents();
    mesh.ComputeBounds();

    int index = int(ctx.scene.meshes.size());
    ctx.scene.meshes.push_back(std::move(mesh));
    ctx.meshes[meshIndex] = index;
    return index;
}

glm::mat4 LocalTransform(const tinygltf::Node& node)
{
    if (node.matrix.size() == 16) {
        glm::mat4 m;
        for (int i = 0; i < 16; ++i) glm::value_ptr(m)[i] = float(node.matrix[i]);   // both column-major
        return m;
    }
    glm::mat4 m(1.0f);
    if (node.translation.size() == 3) m = glm::translate(m, ToVec3(node.translation, glm::vec3(0.0f)));
    if (node.rotation.size() == 4) {
        glm::quat q(float(node.rotation[3]), float(node.rotation[0]), float(node.rotation[1]),
                    float(node.rotation[2]));   // glTF stores x, y, z, w
        m *= glm::mat4_cast(q);
    }
    if (node.scale.size() == 3) m = glm::scale(m, ToVec3(node.scale, glm::vec3(1.0f)));
    return m;
}

void VisitNode(GltfContext& ctx, int nodeIndex, const glm::mat4& parent, int depth)
{
    if (nodeIndex < 0 || nodeIndex >= int(ctx.model.nodes.size()) || depth > 64) return;   // guards bad files
    const tinygltf::Node& node = ctx.model.nodes[nodeIndex];
    glm::mat4 world = parent * LocalTransform(node);

    if (node.mesh >= 0 && node.mesh < int(ctx.model.meshes.size()))
        ctx.scene.instances.push_back({ConvertMesh(ctx, node.mesh), world});

    // KHR_lights_punctual: directional and point lights (spot lights become point lights).
    if (node.light >= 0 && node.light < int(ctx.model.lights.size())) {
        const tinygltf::Light& gl = ctx.model.lights[node.light];
        Light light;
        light.color = ToVec3(gl.color, glm::vec3(1.0f));
        light.intensity = float(gl.intensity);
        light.position = glm::vec3(world[3]);
        light.direction = glm::normalize(-glm::vec3(world[2]));   // glTF lights point down -Z
        light.range = gl.range > 0.0 ? float(gl.range) : 10.0f;
        light.type = gl.type == "directional" ? LightType::Directional : LightType::Point;
        ctx.scene.lights.push_back(light);
    }

    for (int child : node.children) VisitNode(ctx, child, world, depth + 1);
}

} // namespace

bool LoadGltf(const std::string& path, Scene& scene)
{
    tinygltf::Model model;
    tinygltf::TinyGLTF loader;
    loader.SetImageLoader(LoadImageData, nullptr);
    std::string err, warn;
    bool binary = std::filesystem::path(path).extension() == ".glb";
    bool ok = binary ? loader.LoadBinaryFromFile(&model, &err, &warn, path)
                     : loader.LoadASCIIFromFile(&model, &err, &warn, path);
    if (!warn.empty()) LogWarning("glTF '{}': {}", path, warn);
    if (!ok) {
        LogError("glTF '{}': {}", path, err.empty() ? "load failed" : err);
        return false;
    }

    GltfContext ctx{model, scene};
    ctx.materialBase = int(scene.materials.size());
    for (const tinygltf::Material& m : model.materials) scene.materials.push_back(ConvertMaterial(ctx, m));
    scene.materials.push_back(Material{.name = "default"});

    int sceneIndex = model.defaultScene >= 0 ? model.defaultScene : (model.scenes.empty() ? -1 : 0);
    if (sceneIndex >= 0 && sceneIndex < int(model.scenes.size())) {
        for (int node : model.scenes[sceneIndex].nodes) VisitNode(ctx, node, glm::mat4(1.0f), 0);
    } else {
        // No scene: draw every root node (nodes that are nobody's child).
        std::vector<bool> isChild(model.nodes.size(), false);
        for (const tinygltf::Node& n : model.nodes)
            for (int c : n.children)
                if (c >= 0 && c < int(isChild.size())) isChild[c] = true;
        for (size_t i = 0; i < model.nodes.size(); ++i)
            if (!isChild[i]) VisitNode(ctx, int(i), glm::mat4(1.0f), 0);
    }
    return true;
}

} // namespace cr
