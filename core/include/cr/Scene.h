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
	bool IsTranslucent() const { return blend || transmission > 0.0f; }
	std::string name;
	glm::vec3 diffuse{0.8f};
	glm::vec3 specular{0.2f};
	glm::vec3 emissive{0.0f};
	float shininess = 32.0f;
	float opacity = 1.0f;
	bool blend = false;
	float transmission = 0.0f;
	float ior = 1.5f;
	int diffuseTexture = -1;
	int normalTexture = -1;
	int specularTexture = -1;
};

enum class LightType
{
	Directional,
	Point
};

struct Light
{
	LightType type = LightType::Directional;
	glm::vec3 color{1.0f};
	float intensity = 1.0f;
	glm::vec3 position{0.0f};                 // point lights
	glm::vec3 direction{-0.4f, -1.0f, -0.3f}; // directional lights: direction the light travels
	float range = 10.0f;                      // point lights
	bool castShadows = true;
};

struct MeshInstance
{
	int meshIndex = 0;
	glm::mat4 transform{1.0f};
};

// Optional viewpoint stored with the scene, so every render kernel starts from the same view.
struct SceneCamera
{
	glm::vec3 position{0.0f, 1.0f, 5.0f};
	glm::vec3 target{0.0f};
	float fovY = 60.0f; // degrees
};

struct Scene
{
	std::vector<MeshData> meshes;
	std::vector<Material> materials;
	std::vector<Image> images;
	std::vector<MeshInstance> instances;
	std::vector<Light> lights;
	glm::vec3 ambient{0.08f};
	std::optional<glm::vec3> background; // sky / environment radiance; unset = renderer default
	std::optional<SceneCamera> camera;
	Environment environment; // sky cube map; when valid it replaces `background`
	float exposure = 1.0f;   // radiance multiplier before tone mapping, > 0

	CR_API Bounds ComputeBounds() const;
};

// Loads a JSON scene file, OBJ or glTF depending on the extension and appends the content to `scene`.
// Returns false (with an error logged) if the format is not available or loading failed.
CR_API bool LoadScene(const std::string& path, Scene& scene);

} // namespace cr
