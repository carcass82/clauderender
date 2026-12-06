#pragma once

#include "cr/Environment.h"
#include "cr/Image.h"
#include "cr/Mesh.h"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <optional>
#include <string>
#include <vector>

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
	std::string Name;
	glm::vec3 Diffuse{0.8f};
	glm::vec3 Specular{0.2f};
	glm::vec3 Emissive{0.0f};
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
	glm::vec3 Color{1.0f};
	float Intensity = 1.0f;
	glm::vec3 Position{0.0f};                 // point lights
	glm::vec3 Direction{-0.4f, -1.0f, -0.3f}; // directional lights: direction the light travels
	float Range = 10.0f;                      // point lights
	bool CastShadows = true;
};

struct MeshInstance
{
	int MeshIndex = 0;
	glm::mat4 Transform{1.0f};
};

// Optional viewpoint stored with the scene, so every render kernel starts from the same view.
struct SceneCamera
{
	glm::vec3 Position{0.0f, 1.0f, 5.0f};
	glm::vec3 Target{0.0f};
	float FovY = 60.0f; // degrees
};

struct Scene
{
	std::vector<MeshData> Meshes;
	std::vector<Material> Materials;
	std::vector<Image> Images;
	std::vector<MeshInstance> Instances;
	std::vector<Light> Lights;
	glm::vec3 Ambient{0.08f};
	std::optional<glm::vec3> Background; // sky / environment radiance; unset = renderer default
	std::optional<SceneCamera> Camera;
	Environment Environment; // sky cube map; when valid it replaces `background`
	float Exposure = 1.0f;   // radiance multiplier before tone mapping, > 0

	CR_API Bounds ComputeBounds() const;
};

// Loads a JSON scene file, OBJ or glTF depending on the extension and appends the content to `scene`.
// Returns false (with an error logged) if the format is not available or loading failed.
CR_API bool LoadScene(const std::string& inPath, Scene& outScene);

} // namespace cr
