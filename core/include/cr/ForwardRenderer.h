#pragma once

#include "cr/Camera.h"
#include "cr/RenderDevice.h"
#include "cr/Renderer.h"
#include "cr/Scene.h"

#include <glm/mat4x4.hpp>

#include <vector>

namespace cr
{

// The classic renderer: one directional shadow map + forward Blinn-Phong shading.
//
// It only talks to IRenderDevice, so it works with every render kernel.
// To experiment with a technique, subclass it and override the pass you care about
// (e.g. RenderShadowPass() for a new shadow technique), or use it as a reference.
class CR_API ForwardRenderer : public IRenderer
{
public:
	// Uniform buffer / texture slots, mirrored in shaders/glsl/common.glsl.
	enum Slots : uint32_t
	{
		kFrameSlot = 0,
		kObjectSlot = 1,
		kMaterialSlot = 2,
		kLightsSlot = 3,
		kDiffuseTexSlot = 0,
		kNormalTexSlot = 1,
		kSpecularTexSlot = 2,
		kShadowTexSlot = 3,
		kSceneColorTexSlot = 4,  // opaque image behind glass
		kSceneDepthTexSlot = 5,  // its depth
		kPrefilteredTexSlot = 6, // environment cube, prefiltered per shininess (IBL)
		kIblTableTexSlot = 7,    // the specular lobe's integral
	};
	static constexpr int kMaxPointLights = 8;

	struct Settings
	{
		bool shadows = true;
		int shadowMapSize = 2048;
		float shadowBiasConstant = 2.0f;
		float shadowBiasSlope = 2.5f;
		glm::vec4 clearColor{0.45f, 0.55f, 0.7f, 1.0f}; // used when the scene sets no background
	};

	explicit ForwardRenderer(IRenderDevice& device);
	~ForwardRenderer() override;
	ForwardRenderer(const ForwardRenderer&) = delete;
	ForwardRenderer& operator=(const ForwardRenderer&) = delete;

	bool Init() override;
	// Uploads meshes, textures and materials. The scene must outlive the renderer
	// (lights and instance transforms are read again every frame).
	void SetScene(const Scene& scene) override;
	void Render(const Camera& camera) override;

	Settings settings;

protected:
	struct GpuMesh
	{
		BufferHandle vertexBuffer;
		BufferHandle indexBuffer;
		std::vector<SubMesh> subMeshes;
	};
	struct GpuMaterial
	{
		TextureHandle diffuse, normal, specular;
	};

	virtual void UpdateFrameData(const Camera& camera);
	virtual void RenderShadowPass();
	virtual void RenderMainPass(const Camera& camera);

	// Translucent materials (blended or glass) are drawn after the opaque ones, back to front:
	//   - none: one main pass (RenderMainPass);
	//   - blended only: opaque, then translucent objects in the same pass;
	//   - glass: opaque objects into an offscreen target, composited to the back buffer, then the
	//     translucent objects, glass sampling the offscreen image (screen-space refraction).
	enum class DrawFilter
	{
		All,
		Opaque,
		Translucent
	};
	struct TranslucentDraw
	{
		float distance;
		size_t instance;
		size_t subMesh;
	};

	// Draws the instances that pass `filter`. With bindMaterials = false only geometry is bound (depth passes).
	void DrawScene(bool bindMaterials, DrawFilter filter = DrawFilter::All);
	void DrawSubMesh(size_t instance, const SubMesh& sub, bool bindMaterials);
	void DrawTranslucent(const Camera& camera);
	void RenderTranslucentPasses(const Camera& camera);
	bool EnsureOpaqueTarget();
	bool IsTranslucent(int materialIndex) const;
	bool IsGlass(int materialIndex) const;
	glm::mat4 ComputeSunViewProj() const;
	const Light* FindSun() const;
	void ReleaseScene();
	glm::vec4 ClearColor() const;

	IRenderDevice& m_device;
	const Scene* m_scene = nullptr;

	std::vector<GpuMesh> m_meshes;
	std::vector<TextureHandle> m_textures;
	std::vector<GpuMaterial> m_materials;

	TextureHandle m_whiteTexture;
	TextureHandle m_flatNormalTexture;
	SamplerHandle m_linearSampler;
	SamplerHandle m_shadowSampler;

	BufferHandle m_frameBuffer;    // FrameData
	BufferHandle m_objectBuffer;   // ObjectData[instances], one aligned slot each
	BufferHandle m_materialBuffer; // MaterialData[materials], one aligned slot each
	BufferHandle m_lightsBuffer;   // LightsData
	size_t m_objectCapacity = 0;

	TextureHandle m_shadowMap;
	FramebufferHandle m_shadowFramebuffer;
	int m_shadowMapSizeInUse = 0;

	ShaderHandle m_shadowShader;
	ShaderHandle m_forwardShader;
	PipelineHandle m_shadowPipeline;
	PipelineHandle m_forwardPipeline;

	// Translucency (created on demand by SetScene).
	bool m_hasTranslucent = false, m_hasGlass = false;
	ShaderHandle m_compositeShader;
	PipelineHandle m_blendPipeline, m_glassPipeline, m_compositePipeline;
	BufferHandle m_fullscreenTriangle;
	SamplerHandle m_screenSampler; // linear, clamped: refraction lookups
	SamplerHandle m_pointSampler;  // nearest: composite copy (depth textures)
	TextureHandle m_opaqueColor, m_opaqueDepth;
	FramebufferHandle m_opaqueFramebuffer;
	glm::ivec2 m_opaqueSize{0};

	glm::mat4 m_sunViewProj{1.0f};

	// Sky from Scene::environment (created on demand by SetScene).
	void EnsureFullscreenTriangle();
	void CreateSky(const Environment& environment);
	void DrawSky();
	ShaderHandle m_skyShader;
	PipelineHandle m_skyPipeline;
	SamplerHandle m_skySampler;
	TextureHandle m_skyTexture; // RGBA16F cube

	// Image based lighting from the same environment.
	void CreateIbl(const Environment& environment);
	void BindIbl();
	TextureHandle m_blackCube;               // bound when there is no environment
	TextureHandle m_prefiltered, m_iblTable; // RGBA16F
	SamplerHandle m_cubeMipSampler;
};

// Vertex layout matching cr::Vertex (locations 0..3 = position, normal, uv, tangent).
CR_API VertexLayout StandardVertexLayout();

} // namespace cr
