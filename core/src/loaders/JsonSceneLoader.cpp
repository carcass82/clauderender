// Loads the framework's JSON scene description (see README.md, "Scene files").

#include "cr/Log.h"
#include "cr/Primitives.h"
#include "cr/Scene.h"
#include "cr/Types.h"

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

namespace cr
{

namespace
{

// Thrown for scene errors; caught once in LoadJsonScene and logged with the file name.
struct SceneError : std::runtime_error
{
	using std::runtime_error::runtime_error;
};

glm::vec3 Vec3(const json& inJ, const char* inKey, glm::vec3 inFallback)
{
	if (!inJ.contains(inKey))
	{
		return inFallback;
	}
	const json& v = inJ[inKey];
	if (v.is_number())
	{
		return glm::vec3(v.get<float>());
	}
	if (!v.is_array() || v.size() != 3)
	{
		throw SceneError(std::string("'") + inKey + "' must be a number or [x, y, z]");
	}
	return {v[0].get<float>(), v[1].get<float>(), v[2].get<float>()};
}

float Float(const json& inJ, const char* inKey, float inFallback)
{
	return inJ.contains(inKey) ? inJ[inKey].get<float>() : inFallback;
}

glm::mat4 Transform(const json& inJ)
{
	glm::mat4 m = glm::translate(glm::mat4(1.0f), Vec3(inJ, "translate", glm::vec3(0.0f)));
	glm::vec3 r = glm::radians(Vec3(inJ, "rotate", glm::vec3(0.0f)));
	m = glm::rotate(m, r.x, glm::vec3(1, 0, 0));
	m = glm::rotate(m, r.y, glm::vec3(0, 1, 0));
	m = glm::rotate(m, r.z, glm::vec3(0, 0, 1));
	return glm::scale(m, Vec3(inJ, "scale", glm::vec3(1.0f)));
}

struct Context
{
	fs::path Dir;
	Scene& Scene;
	std::map<std::string, int> Materials; // name -> index
	std::map<std::string, int> Images;    // path -> index

	int Texture(const json& inJ, const char* inKey)
	{
		if (!inJ.contains(inKey))
		{
			return -1;
		}
		std::string path = (Dir / inJ[inKey].get<std::string>()).string();
		if (auto it = Images.find(path); it != Images.end())
		{
			return it->second;
		}
		Image image = Image::Load(path);
		if (!image.IsValid())
		{
			throw SceneError("cannot load texture '" + path + "'");
		}
		Images[path] = int(Scene.Images.size());
		Scene.Images.push_back(std::move(image));
		return Images[path];
	}

	int MaterialIndex(const json& inObject)
	{
		std::string name = inObject.value("material", "default");
		auto it = Materials.find(name);
		if (it == Materials.end())
		{
			throw SceneError("unknown material '" + name + "'");
		}
		return it->second;
	}
};

MeshData MakeShape(const json& inObj)
{
	std::string shape = inObj["shape"].get<std::string>();
	if (shape == "cube")
	{
		return MakeCube(1.0f);
	}
	if (shape == "sphere")
	{
		return MakeSphere(0.5f, 64, 32);
	}
	if (shape == "plane")
	{
		return MakePlane(Float(inObj, "size", 10.0f), Float(inObj, "uvScale", 1.0f));
	}
	if (shape == "quad")
	{
		glm::vec3 size = inObj.contains("size")
		                     ? glm::vec3(inObj["size"][0].get<float>(), inObj["size"][1].get<float>(), 0)
		                     : glm::vec3(1.0f);
		return MakeQuad(size.x, size.y);
	}
	throw SceneError("unknown shape '" + shape + "' (cube, sphere, plane, quad)");
}

void Parse(const json& inRoot, Context& inoutCtx)
{
	Scene& scene = inoutCtx.Scene;
	scene.Ambient = Vec3(inRoot, "ambient", scene.Ambient);
	if (inRoot.contains("background"))
	{
		scene.Background = Vec3(inRoot, "background", glm::vec3(0.0f));
	}

	if (inRoot.contains("environment"))
	{
		const std::string path = (inoutCtx.Dir / inRoot["environment"].get<std::string>()).string();
		if (!LoadEnvironment(path, scene.Environment))
		{
			throw SceneError("cannot load environment '" + path + "'");
		}
	}
	scene.Exposure = std::max(Float(inRoot, "exposure", scene.Exposure), 1e-4f);

	if (inRoot.contains("camera"))
	{
		const json& c = inRoot["camera"];
		SceneCamera cam;
		cam.Position = Vec3(c, "position", cam.Position);
		cam.Target = Vec3(c, "target", cam.Target);
		cam.FovY = Float(c, "fov", cam.FovY);
		scene.Camera = cam;
	}

	// Materials first: objects refer to them by name. "default" always exists.
	inoutCtx.Materials["default"] = int(scene.Materials.size());
	scene.Materials.push_back(Material{.Name = "default"});
	const json materials = inRoot.value("materials",
	                                    json::object()); // named: items() must not outlive it
	for (const auto& [name, m] : materials.items())
	{
		Material mat;
		mat.Name = name;
		mat.Diffuse = Vec3(m, "diffuse", mat.Diffuse);
		mat.Specular = Vec3(m, "specular", glm::vec3(0.0f));
		mat.Emissive = Vec3(m, "emissive", mat.Emissive);
		mat.Shininess = Float(m, "shininess", mat.Shininess);
		mat.Opacity = Float(m, "opacity", mat.Opacity);
		mat.Blend = mat.Opacity < 1.0f;
		mat.Transmission = std::clamp(Float(m, "transmission", mat.Transmission), 0.0f, 1.0f);
		mat.Ior = std::max(Float(m, "ior", mat.Ior), 1.0f);
		mat.DiffuseTexture = inoutCtx.Texture(m, "diffuseTexture");
		mat.NormalTexture = inoutCtx.Texture(m, "normalTexture");
		mat.SpecularTexture = inoutCtx.Texture(m, "specularTexture");
		inoutCtx.Materials[name] = int(scene.Materials.size());
		scene.Materials.push_back(mat);
	}

	for (const json& obj : inRoot.value("objects", json::array()))
	{
		glm::mat4 transform = Transform(obj);
		if (obj.contains("model"))
		{
			// Load the model into the same scene, then move its new instances into place.
			usize firstInstance = scene.Instances.size();
			std::string path = (inoutCtx.Dir / obj["model"].get<std::string>()).string();
			if (!LoadScene(path, scene))
			{
				throw SceneError("cannot load model '" + path + "'");
			}
			for (usize i = firstInstance; i < scene.Instances.size(); ++i)
			{
				scene.Instances[i].Transform = transform * scene.Instances[i].Transform;
			}
		}
		else if (obj.contains("shape"))
		{
			MeshData mesh = MakeShape(obj);
			mesh.SubMeshes[0].MaterialIndex = inoutCtx.MaterialIndex(obj);
			scene.Instances.push_back({int(scene.Meshes.size()), transform});
			scene.Meshes.push_back(std::move(mesh));
		}
		else
		{
			throw SceneError("object needs a 'shape' or a 'model'");
		}
	}

	for (const json& l : inRoot.value("lights", json::array()))
	{
		Light light;
		std::string type = l.value("type", "point");
		if (type == "directional")
		{
			light.Type = LightType::eDIRECTIONAL;
		}
		else if (type == "point")
		{
			light.Type = LightType::ePOINT;
		}
		else
		{
			throw SceneError("unknown light type '" + type + "' (directional, point)");
		}
		light.Color = Vec3(l, "color", light.Color);
		light.Intensity = Float(l, "intensity", light.Intensity);
		light.Position = Vec3(l, "position", light.Position);
		light.Direction = Vec3(l, "direction", light.Direction);
		light.Range = Float(l, "range", light.Range);
		light.CastShadows = l.value("castShadows", light.CastShadows);
		scene.Lights.push_back(light);
	}
}

} // namespace

bool LoadJsonScene(const std::string& inPath, Scene& outScene)
{
	std::ifstream file(inPath);
	if (!file)
	{
		LogError("Scene '{}': cannot open file", inPath);
		return false;
	}
	try
	{
		json root = json::parse(file, nullptr, true, /*ignore_comments=*/true);
		Context ctx{fs::path(inPath).parent_path(), outScene, {}, {}};
		Parse(root, ctx);
	}
	catch (const std::exception& e)
	{ // json parse/type errors and SceneError
		LogError("Scene '{}': {}", inPath, e.what());
		return false;
	}
	return true;
}

} // namespace cr
