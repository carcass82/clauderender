#pragma once

#include "cr/DebugView.h"
#include "cr/Environment.h"
#include "cr/Image.h"
#include "cr/Mesh.h"
#include "cr/ToneMap.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"
#include "cr/base/String.h"

namespace cr
{

// A material of Filament's standard model (cr/Brdf.h). Texture indices refer to Scene::images, -1 = none;
// a texture is multiplied by its factor.
// Translucency:
//   - opacity < 1 with `blend`: alpha-blended (raster) / partly see-through (path tracers);
//     without `blend`, opacity x texture alpha below 0.5 is cut out.
//   - transmission > 0: glass (smooth dielectric with index of refraction `ior`), tinted by `baseColor`.
struct Material
{
	bool IsTranslucent() const { return Blend || Transmission > 0.0f; }
	cr::String Name;
	cr::Float3 BaseColor{0.8f};
	f32 Metallic = 0.0f;
	f32 Roughness = 0.5f;        // perceptual; shading clamps it to at least cr::kMIN_ROUGHNESS
	f32 Reflectance = 0.5f;      // of non-metals head on: 0.16 reflectance^2, so 0.5 is 4%
	f32 AmbientOcclusion = 1.0f; // of ambient and environment light in the raster renderer
	cr::Float3 Emissive{0.0f};
	f32 Opacity = 1.0f;
	bool Blend = false;
	f32 Transmission = 0.0f;
	f32 Ior = 1.5f;
	i32 BaseColorTexture = -1;         // sRGB, with alpha
	i32 MetallicRoughnessTexture = -1; // glTF layout: G roughness, B metallic
	i32 OcclusionTexture = -1;         // R
	i32 EmissiveTexture = -1;          // sRGB
	i32 NormalTexture = -1;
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
	f32 Intensity = 1.0f;
	cr::Float3 Position{0.0f};                 // point lights
	cr::Float3 Direction{-0.4f, -1.0f, -0.3f}; // directional lights: direction the light travels
	f32 Range = 10.0f;                         // point lights
	bool CastShadows = true;
};

struct MeshInstance
{
	i32 MeshIndex = 0;
	cr::Float4x4 Transform{1.0f};
};

// Optional viewpoint stored with the scene, so every render kernel starts from the same view.
struct SceneCamera
{
	cr::Float3 Position{0.0f, 1.0f, 5.0f};
	cr::Float3 Target{0.0f};
	f32 FovY = 60.0f; // degrees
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
	Environment Sky;                                // sky cube map; when valid it replaces `background`
	f32 Exposure = 1.0f;                            // radiance multiplier before tone mapping, > 0
	f32 Gamma = 2.2f;                               // display encoding after tone mapping: colour^(1 / gamma), > 0
	ToneMapper ToneMapping = ToneMapper::eREINHARD; // exposed radiance -> [0, 1], before gamma (cr/ToneMap.h)
	// Samples per pixel traced per frame by the GPU path tracers (cudapt, vkpt, dx12pt): > 0 is exact, 0 chooses so that a frame takes about
	// kPT_FRAME_BUDGET_MS of GPU time (see PtChooseSamples() in cr/PtScene.h). A viewing mode like DebugMode: kept when the scene is switched.
	i32 SamplesPerFrame = 0;
	DebugView DebugMode = DebugView::eNONE; // a viewing mode, not scene data: kept when the scene is switched (cr/DebugView.h)

	CR_API Bounds ComputeBounds() const;
	// Whether some part of the material is cut out: not blended, and opacity x texture alpha below 0.5.
	CR_API bool IsCutOut(const Material& inMaterial) const;
};

// Loads a JSON scene file, OBJ or glTF depending on the extension and appends the content to `scene`.
// Returns false (with an error logged) if the format is not available or loading failed.
CR_API bool LoadScene(const cr::String& inPath, Scene& outScene);

} // namespace cr
