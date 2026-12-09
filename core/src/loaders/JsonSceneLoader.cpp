// Loads the framework's JSON scene description (see README.md, "Scene files").

#include "cr/Log.h"
#include "cr/Primitives.h"
#include "cr/Scene.h"
#include "cr/ToneMapNames.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/FileSystem.h"
#include "cr/base/Math.h"
#include "cr/base/MathTransform.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

#include <nlohmann/json.hpp>

using nlohmann::json;

namespace cr
{

namespace
{

// Thrown for scene errors; caught once in LoadJsonScene and logged with the file name.
struct SceneError : cr::RuntimeError
{
	using cr::RuntimeError::RuntimeError;
};

cr::Float3 Vec3(const json& inJ, const char* inKey, cr::Float3 inFallback)
{
	if (!inJ.contains(inKey))
	{
		return inFallback;
	}
	const json& v = inJ[inKey];
	if (v.is_number())
	{
		return cr::Float3(v.get<f32>());
	}
	if (!v.is_array() || v.size() != 3)
	{
		throw SceneError(cr::String("'") + inKey + "' must be a number or [x, y, z]");
	}
	return {v[0].get<f32>(), v[1].get<f32>(), v[2].get<f32>()};
}

f32 Float(const json& inJ, const char* inKey, f32 inFallback)
{
	return inJ.contains(inKey) ? inJ[inKey].get<f32>() : inFallback;
}

cr::Float4x4 Transform(const json& inJ)
{
	cr::Float4x4 m = cr::Translate(cr::Float4x4(1.0f), Vec3(inJ, "translate", cr::Float3(0.0f)));
	cr::Float3 r = cr::Radians(Vec3(inJ, "rotate", cr::Float3(0.0f)));
	m = cr::Rotate(m, r.x, cr::Float3(1, 0, 0));
	m = cr::Rotate(m, r.y, cr::Float3(0, 1, 0));
	m = cr::Rotate(m, r.z, cr::Float3(0, 0, 1));
	return cr::Scale(m, Vec3(inJ, "scale", cr::Float3(1.0f)));
}

struct Context
{
	cr::Path Dir;
	Scene& SceneRef;
	cr::Map<cr::String, i32> Materials; // name -> index
	cr::Map<cr::String, i32> Images;    // path -> index

	i32 Texture(const json& inJ, const char* inKey)
	{
		if (!inJ.contains(inKey))
		{
			return -1;
		}
		cr::String path = (Dir / inJ[inKey].get<cr::String>()).string();
		if (auto it = Images.find(path); it != Images.end())
		{
			return it->second;
		}
		Image image = Image::Load(path);
		if (!image.IsValid())
		{
			throw SceneError("cannot load texture '" + path + "'");
		}
		Images[path] = i32(SceneRef.Images.size());
		SceneRef.Images.push_back(cr::Move(image));
		return Images[path];
	}

	i32 MaterialIndex(const json& inObject)
	{
		cr::String name = inObject.value("material", "default");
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
	cr::String shape = inObj["shape"].get<cr::String>();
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
		cr::Float3 size = inObj.contains("size") ? cr::Float3(inObj["size"][0].get<f32>(), inObj["size"][1].get<f32>(), 0) : cr::Float3(1.0f);
		return MakeQuad(size.x, size.y);
	}
	throw SceneError("unknown shape '" + shape + "' (cube, sphere, plane, quad)");
}

void Parse(const json& inRoot, Context& inoutCtx)
{
	Scene& scene = inoutCtx.SceneRef;
	scene.Ambient = Vec3(inRoot, "ambient", scene.Ambient);
	if (inRoot.contains("background"))
	{
		scene.Background = Vec3(inRoot, "background", cr::Float3(0.0f));
	}

	if (inRoot.contains("environment"))
	{
		const cr::String path = (inoutCtx.Dir / inRoot["environment"].get<cr::String>()).string();
		if (!LoadEnvironment(path, scene.Sky))
		{
			throw SceneError("cannot load environment '" + path + "'");
		}
	}
	scene.Exposure = cr::Max(Float(inRoot, "exposure", scene.Exposure), 1e-4f);
	scene.Gamma = cr::Max(Float(inRoot, "gamma", scene.Gamma), 0.1f);
	if (inRoot.contains("tonemap") && !ParseToneMapper(inRoot["tonemap"].get<cr::String>(), scene.ToneMapping))
	{
		throw SceneError("unknown tonemap '" + inRoot["tonemap"].get<cr::String>() + "' (Reinhard, Linear, Uncharted2, ACES)");
	}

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
	inoutCtx.Materials["default"] = i32(scene.Materials.size());
	scene.Materials.push_back(Material{.Name = "default"});
	const json materials = inRoot.value("materials",
	                                    json::object()); // named: items() must not outlive it
	for (const auto& [name, m] : materials.items())
	{
		// Names of the Phong material this model replaced.
		static const char* const kRENAMED[][2] = {{"diffuse", "baseColor"},
		                                          {"specular", "metallic or reflectance"},
		                                          {"shininess", "roughness"},
		                                          {"diffuseTexture", "baseColorTexture"},
		                                          {"specularTexture", "metallicRoughnessTexture"}};
		for (const auto& renamed : kRENAMED)
		{
			if (m.contains(renamed[0]))
			{
				throw SceneError("material '" + name + "': '" + renamed[0] + "' is no longer supported, use " + renamed[1]);
			}
		}
		Material mat;
		mat.Name = name;
		mat.BaseColorTexture = inoutCtx.Texture(m, "baseColorTexture");
		mat.MetallicRoughnessTexture = inoutCtx.Texture(m, "metallicRoughnessTexture");
		mat.OcclusionTexture = inoutCtx.Texture(m, "occlusionTexture");
		mat.EmissiveTexture = inoutCtx.Texture(m, "emissiveTexture");
		mat.NormalTexture = inoutCtx.Texture(m, "normalTexture");
		// A factor multiplies its texture, so with a texture it is 1 unless the file says otherwise.
		if (mat.BaseColorTexture >= 0)
		{
			mat.BaseColor = cr::Float3(1.0f);
		}
		if (mat.MetallicRoughnessTexture >= 0)
		{
			mat.Metallic = mat.Roughness = 1.0f;
		}
		if (mat.EmissiveTexture >= 0)
		{
			mat.Emissive = cr::Float3(1.0f);
		}
		mat.BaseColor = Vec3(m, "baseColor", mat.BaseColor);
		mat.Metallic = cr::Clamp(Float(m, "metallic", mat.Metallic), 0.0f, 1.0f);
		mat.Transmission = cr::Clamp(Float(m, "transmission", mat.Transmission), 0.0f, 1.0f);
		// Glass is clear unless it says otherwise: roughness frosts it.
		mat.Roughness = cr::Clamp(Float(m, "roughness", mat.Transmission > 0.0f ? 0.0f : mat.Roughness), 0.0f, 1.0f);
		mat.Reflectance = cr::Clamp(Float(m, "reflectance", mat.Reflectance), 0.0f, 1.0f);
		mat.AmbientOcclusion = cr::Clamp(Float(m, "ambientOcclusion", mat.AmbientOcclusion), 0.0f, 1.0f);
		mat.Emissive = Vec3(m, "emissive", mat.Emissive);
		mat.Opacity = Float(m, "opacity", mat.Opacity);
		mat.Blend = mat.Opacity < 1.0f;
		mat.Ior = cr::Max(Float(m, "ior", mat.Ior), 1.0f);
		inoutCtx.Materials[name] = i32(scene.Materials.size());
		scene.Materials.push_back(mat);
	}

	for (const json& obj : inRoot.value("objects", json::array()))
	{
		cr::Float4x4 transform = Transform(obj);
		if (obj.contains("model"))
		{
			// Load the model into the same scene, then move its new instances into place.
			const i32 overrideMaterial = obj.contains("material") ? inoutCtx.MaterialIndex(obj) : -1;
			const usize firstInstance = scene.Instances.size();
			const usize firstMesh = scene.Meshes.size();
			const usize firstMaterial = scene.Materials.size();
			const usize firstImage = scene.Images.size();
			cr::String path = (inoutCtx.Dir / obj["model"].get<cr::String>()).string();
			if (!LoadScene(path, scene))
			{
				throw SceneError("cannot load model '" + path + "'");
			}
			if (overrideMaterial >= 0)
			{
				// "material" replaces every material of the model. Those it brought are dropped, or the renderers would
				// still load their textures and enable their translucency passes. Loaders only append to these arrays.
				for (usize i = firstMesh; i < scene.Meshes.size(); ++i)
				{
					for (SubMesh& sub : scene.Meshes[i].SubMeshes)
					{
						sub.MaterialIndex = overrideMaterial;
					}
				}
				scene.Materials.erase(scene.Materials.begin() + isize(firstMaterial), scene.Materials.end());
				scene.Images.erase(scene.Images.begin() + isize(firstImage), scene.Images.end());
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
			scene.Instances.push_back({i32(scene.Meshes.size()), transform});
			scene.Meshes.push_back(cr::Move(mesh));
		}
		else
		{
			throw SceneError("object needs a 'shape' or a 'model'");
		}
	}

	for (const json& l : inRoot.value("lights", json::array()))
	{
		Light light;
		cr::String type = l.value("type", "point");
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

bool LoadJsonScene(const cr::String& inPath, Scene& outScene)
{
	cr::String text;
	if (!cr::ReadFile(inPath, text))
	{
		LogError("Scene '{}': cannot open file", inPath);
		return false;
	}
	try
	{
		json root = json::parse(text, nullptr, true, /*ignore_comments=*/true);
		Context ctx{cr::Path(inPath).parent_path(), outScene, {}, {}};
		Parse(root, ctx);
	}
	catch (const cr::Exception& e)
	{ // json parse/type errors and SceneError
		LogError("Scene '{}': {}", inPath, e.what());
		return false;
	}
	return true;
}

} // namespace cr
