#pragma once

#include "cr/Environment.h"
#include "cr/Image.h"
#include "cr/Mesh.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"
#include "cr/base/String.h"

namespace cr
{

// Classic Blinn-Phong material. Texture indices refer to Scene::images, -1 = none.
// Translucency:
//   - opacity < 1 with `blend`: alpha-blended (raster) / partly see-through (path tracers);
//     without `blend`, opacity x texture alpha below 0.5 is cut out.
//   - transmission > 0: glass (smooth dielectric with index of refraction `ior`), tinted by `diffuse`.
struct Material
{
	bool IsTranslucent() const { return Blend || Transmission > 0.0f; }
	cr::String Name;
	cr::Float3 Diffuse{0.8f};
	cr::Float3 Specular{0.2f};
	cr::Float3 Emissive{0.0f};
	float Shininess = 32.0f;
	float Opacity = 1.0f;
	bool Blend = false;
	float Transmission = 0.0f;
	float Ior = 1.5f;
	int DiffuseTexture = -1;
	int NormalTexture = -1;
	int SpecularTexture = -1;
};

enum class LightType
{
	eDIRECTIONAL,
	ePOINT
};

struct Light
{
	LightType Type = LightType::eDIRECTIONAL;
	cr::Float3 Color{1.0f};
	float Intensity = 1.0f;
	cr::Float3 Position{0.0f};                 // point lights
	cr::Float3 Direction{-0.4f, -1.0f, -0.3f}; // directional lights: direction the light travels
	float Range = 10.0f;                       // point lights
	bool CastShadows = true;
};

struct MeshInstance
{
	int MeshIndex = 0;
	cr::Float4x4 Transform{1.0f};
};

// Optional viewpoint stored with the scene, so every render kernel starts from the same view.
struct SceneCamera
{
	cr::Float3 Position{0.0f, 1.0f, 5.0f};
	cr::Float3 Target{0.0f};
	float FovY = 60.0f; // degrees
};

struct Scene
{
	cr::Array<MeshData> Meshes;
	cr::Array<Material> Materials;
	cr::Array<Image> Images;
	cr::Array<MeshInstance> Instances;
	cr::Array<Light> Lights;
	cr::Float3 Ambient{0.08f};
	cr::Optional<cr::Float3> Background; // sky / environment radiance; unset = renderer default
	cr::Optional<SceneCamera> Camera;
	Environment Environment; // sky cube map; when valid it replaces `background`
	float Exposure = 1.0f;   // radiance multiplier before tone mapping, > 0
	float Gamma = 2.2f;      // display encoding after tone mapping: colour^(1 / gamma), > 0

	CR_API Bounds ComputeBounds() const;
};

// Loads a JSON scene file, OBJ or glTF depending on the extension and appends the content to `scene`.
// Returns false (with an error logged) if the format is not available or loading failed.
CR_API bool LoadScene(const cr::String& inPath, Scene& outScene);

} // namespace cr
