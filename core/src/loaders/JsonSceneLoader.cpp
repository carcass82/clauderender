// Loads the framework's JSON scene description (see README.md, "Scene files").

#include "cr/Log.h"
#include "cr/Primitives.h"
#include "cr/Scene.h"

#include <nlohmann/json.hpp>

#include <glm/ext/matrix_transform.hpp>
#include <glm/trigonometric.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>

namespace fs = std::filesystem;
using nlohmann::json;

namespace cr {

namespace {

// Thrown for scene errors; caught once in LoadJsonScene and logged with the file name.
struct SceneError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

glm::vec3 Vec3(const json& j, const char* key, glm::vec3 fallback)
{
    if (!j.contains(key)) return fallback;
    const json& v = j[key];
    if (v.is_number()) return glm::vec3(v.get<float>());
    if (!v.is_array() || v.size() != 3) throw SceneError(std::string("'") + key + "' must be a number or [x, y, z]");
    return {v[0].get<float>(), v[1].get<float>(), v[2].get<float>()};
}

float Float(const json& j, const char* key, float fallback)
{
    return j.contains(key) ? j[key].get<float>() : fallback;
}

glm::mat4 Transform(const json& j)
{
    glm::mat4 m = glm::translate(glm::mat4(1.0f), Vec3(j, "translate", glm::vec3(0.0f)));
    glm::vec3 r = glm::radians(Vec3(j, "rotate", glm::vec3(0.0f)));
    m = glm::rotate(m, r.x, glm::vec3(1, 0, 0));
    m = glm::rotate(m, r.y, glm::vec3(0, 1, 0));
    m = glm::rotate(m, r.z, glm::vec3(0, 0, 1));
    return glm::scale(m, Vec3(j, "scale", glm::vec3(1.0f)));
}

struct Context {
    fs::path dir;
    Scene& scene;
    std::map<std::string, int> materials;   // name -> index
    std::map<std::string, int> images;      // path -> index

    int Texture(const json& j, const char* key)
    {
        if (!j.contains(key)) return -1;
        std::string path = (dir / j[key].get<std::string>()).string();
        if (auto it = images.find(path); it != images.end()) return it->second;
        Image image = Image::Load(path);
        if (!image.IsValid()) throw SceneError("cannot load texture '" + path + "'");
        images[path] = int(scene.images.size());
        scene.images.push_back(std::move(image));
        return images[path];
    }

    int MaterialIndex(const json& object)
    {
        std::string name = object.value("material", "default");
        auto it = materials.find(name);
        if (it == materials.end()) throw SceneError("unknown material '" + name + "'");
        return it->second;
    }
};

MeshData MakeShape(const json& obj)
{
    std::string shape = obj["shape"].get<std::string>();
    if (shape == "cube") return MakeCube(1.0f);
    if (shape == "sphere") return MakeSphere(0.5f, 64, 32);
    if (shape == "plane") return MakePlane(Float(obj, "size", 10.0f), Float(obj, "uvScale", 1.0f));
    if (shape == "quad") {
        glm::vec3 size = obj.contains("size") ? glm::vec3(obj["size"][0].get<float>(), obj["size"][1].get<float>(), 0)
                                              : glm::vec3(1.0f);
        return MakeQuad(size.x, size.y);
    }
    throw SceneError("unknown shape '" + shape + "' (cube, sphere, plane, quad)");
}

void Parse(const json& root, Context& ctx)
{
    Scene& scene = ctx.scene;
    scene.ambient = Vec3(root, "ambient", scene.ambient);
    if (root.contains("background")) scene.background = Vec3(root, "background", glm::vec3(0.0f));

    if (root.contains("camera")) {
        const json& c = root["camera"];
        SceneCamera cam;
        cam.position = Vec3(c, "position", cam.position);
        cam.target = Vec3(c, "target", cam.target);
        cam.fovY = Float(c, "fov", cam.fovY);
        scene.camera = cam;
    }

    // Materials first: objects refer to them by name. "default" always exists.
    ctx.materials["default"] = int(scene.materials.size());
    scene.materials.push_back(Material{.name = "default"});
    const json materials = root.value("materials", json::object());   // named: items() must not outlive it
    for (const auto& [name, m] : materials.items()) {
        Material mat;
        mat.name = name;
        mat.diffuse = Vec3(m, "diffuse", mat.diffuse);
        mat.specular = Vec3(m, "specular", glm::vec3(0.0f));
        mat.emissive = Vec3(m, "emissive", mat.emissive);
        mat.shininess = Float(m, "shininess", mat.shininess);
        mat.opacity = Float(m, "opacity", mat.opacity);
        mat.blend = mat.opacity < 1.0f;
        mat.transmission = std::clamp(Float(m, "transmission", mat.transmission), 0.0f, 1.0f);
        mat.ior = std::max(Float(m, "ior", mat.ior), 1.0f);
        mat.diffuseTexture = ctx.Texture(m, "diffuseTexture");
        mat.normalTexture = ctx.Texture(m, "normalTexture");
        mat.specularTexture = ctx.Texture(m, "specularTexture");
        ctx.materials[name] = int(scene.materials.size());
        scene.materials.push_back(mat);
    }

    for (const json& obj : root.value("objects", json::array())) {
        glm::mat4 transform = Transform(obj);
        if (obj.contains("model")) {
            // Load the model into the same scene, then move its new instances into place.
            size_t firstInstance = scene.instances.size();
            std::string path = (ctx.dir / obj["model"].get<std::string>()).string();
            if (!LoadScene(path, scene)) throw SceneError("cannot load model '" + path + "'");
            for (size_t i = firstInstance; i < scene.instances.size(); ++i)
                scene.instances[i].transform = transform * scene.instances[i].transform;
        } else if (obj.contains("shape")) {
            MeshData mesh = MakeShape(obj);
            mesh.subMeshes[0].materialIndex = ctx.MaterialIndex(obj);
            scene.instances.push_back({int(scene.meshes.size()), transform});
            scene.meshes.push_back(std::move(mesh));
        } else {
            throw SceneError("object needs a 'shape' or a 'model'");
        }
    }

    for (const json& l : root.value("lights", json::array())) {
        Light light;
        std::string type = l.value("type", "point");
        if (type == "directional") light.type = LightType::Directional;
        else if (type == "point") light.type = LightType::Point;
        else throw SceneError("unknown light type '" + type + "' (directional, point)");
        light.color = Vec3(l, "color", light.color);
        light.intensity = Float(l, "intensity", light.intensity);
        light.position = Vec3(l, "position", light.position);
        light.direction = Vec3(l, "direction", light.direction);
        light.range = Float(l, "range", light.range);
        light.castShadows = l.value("castShadows", light.castShadows);
        scene.lights.push_back(light);
    }
}

} // namespace

bool LoadJsonScene(const std::string& path, Scene& scene)
{
    std::ifstream file(path);
    if (!file) {
        LogError("Scene '{}': cannot open file", path);
        return false;
    }
    try {
        json root = json::parse(file, nullptr, true, /*ignore_comments=*/true);
        Context ctx{fs::path(path).parent_path(), scene, {}, {}};
        Parse(root, ctx);
    } catch (const std::exception& e) {   // json parse/type errors and SceneError
        LogError("Scene '{}': {}", path, e.what());
        return false;
    }
    return true;
}

} // namespace cr
