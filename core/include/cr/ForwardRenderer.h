#pragma once

#include "cr/Camera.h"
#include "cr/RenderDevice.h"
#include "cr/Renderer.h"
#include "cr/Scene.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"

namespace cr
{

// The classic renderer: one directional shadow map + forward shading of the material in cr/Brdf.h.
//
// It only talks to IRenderDevice, so it works with every render kernel.
// To experiment with a technique, subclass it and override the pass you care about
// (e.g. RenderShadowPass() for a new shadow technique), or use it as a reference.
class CR_API ForwardRenderer : public IRenderer
{
public:
	// Uniform buffer / texture slots, mirrored in shaders/glsl/common.glsl.
	static constexpr u32 kFRAME_SLOT = 0;
	static constexpr u32 kOBJECT_SLOT = 1;
	static constexpr u32 kMATERIAL_SLOT = 2;
	static constexpr u32 kLIGHTS_SLOT = 3;
	static constexpr u32 kBASE_COLOR_TEX_SLOT = 0;
	static constexpr u32 kNORMAL_TEX_SLOT = 1;
	static constexpr u32 kMETALLIC_ROUGHNESS_TEX_SLOT = 2;
	static constexpr u32 kSHADOW_TEX_SLOT = 3;
	static constexpr u32 kSCENE_COLOR_TEX_SLOT = 4; // opaque image behind glass
	static constexpr u32 kSCENE_DEPTH_TEX_SLOT = 5; // its depth
	static constexpr u32 kPREFILTERED_TEX_SLOT = 6; // environment cube, prefiltered per roughness (IBL)
	static constexpr u32 kDFG_TEX_SLOT = 7;         // the specular lobe's integral
	static constexpr u32 kOCCLUSION_TEX_SLOT = 8;
	static constexpr u32 kEMISSIVE_TEX_SLOT = 9;
	static constexpr i32 kMAX_POINT_LIGHTS = 8;

	struct Settings
	{
		bool Shadows = true;
		i32 ShadowMapSize = 2048;
		f32 ShadowBiasConstant = 2.0f;
		f32 ShadowBiasSlope = 2.5f;
		cr::Float4 ClearColor{0.45f, 0.55f, 0.7f, 1.0f}; // used when the scene sets no background
	};

	explicit ForwardRenderer(IRenderDevice& inDevice);
	~ForwardRenderer() override;
	ForwardRenderer(const ForwardRenderer&) = delete;
	ForwardRenderer& operator=(const ForwardRenderer&) = delete;

	bool Init() override;
	// Uploads meshes, textures and materials. The scene must outlive the renderer
	// (lights and instance transforms are read again every frame).
	void SetScene(const Scene& inScene) override;
	void Render(const Camera& inCamera) override;

	Settings Settings;

protected:
	struct GpuMesh
	{
		BufferHandle VertexBuffer;
		BufferHandle IndexBuffer;
		cr::Array<SubMesh> SubMeshes;
	};
	struct GpuMaterial
	{
		TextureHandle BaseColor, Normal, MetallicRoughness, Occlusion, Emissive;
		bool CutOut = false;
	};

	virtual void UpdateFrameData(const Camera& inCamera);
	virtual void RenderShadowPass();
	virtual void RenderMainPass(const Camera& inCamera);

	// Translucent materials (blended or glass) are drawn after the opaque ones, back to front:
	//   - none: one main pass (RenderMainPass);
	//   - blended only: opaque, then translucent objects in the same pass;
	//   - glass: opaque objects into an offscreen target, composited to the back buffer, then the
	//     translucent objects, glass sampling the offscreen image (screen-space refraction).
	enum class DrawFilter
	{
		eALL,
		eOPAQUE,
		eTRANSLUCENT,
		eSOLID,  // everything but the cut-out materials
		eCUT_OUT // those only
	};
	struct TranslucentDraw
	{
		f32 Distance;
		usize Instance;
		usize SubMesh;
	};

	// Draws the instances that pass `filter`. With bindMaterials = false only geometry is bound (depth passes).
	void DrawScene(bool inBindMaterials, DrawFilter inFilter = DrawFilter::eALL);
	void DrawSubMesh(usize inInstance, const SubMesh& inSub, bool inBindMaterials);
	void DrawTranslucent(const Camera& inCamera);
	void RenderTranslucentPasses(const Camera& inCamera);
	bool EnsureOpaqueTarget();
	bool IsTranslucent(i32 inMaterialIndex) const;
	bool IsGlass(i32 inMaterialIndex) const;
	bool IsCutOut(i32 inMaterialIndex) const;
	cr::Float4x4 ComputeSunViewProj() const;
	const Light* FindSun() const;
	void ReleaseScene();
	cr::Float4 ClearColor() const;

	IRenderDevice& Device;
	const Scene* SceneRef = nullptr;

	cr::Array<GpuMesh> Meshes;
	cr::Array<TextureHandle> Textures;
	cr::Array<GpuMaterial> Materials;

	TextureHandle WhiteTexture;
	TextureHandle FlatNormalTexture;
	SamplerHandle LinearSampler;
	SamplerHandle ShadowSampler;

	BufferHandle FrameBuffer;    // FrameData
	BufferHandle ObjectBuffer;   // ObjectData[instances], one aligned slot each
	BufferHandle MaterialBuffer; // MaterialData[materials], one aligned slot each
	BufferHandle LightsBuffer;   // LightsData
	usize ObjectCapacity = 0;

	TextureHandle ShadowMap;
	FramebufferHandle ShadowFramebuffer;
	i32 ShadowMapSizeInUse = 0;
	// The shadow map is redrawn only when its inputs change (sun matrix, instance transforms, map size): keys are hashes of them.
	u64 ShadowKey = 0, ShadowKeyNow = 0;
	bool ShadowValid = false;
	u64 ObjectsKey = 0; // hash of the instance transforms last uploaded to ObjectBuffer
	bool ObjectsValid = false;

	ShaderHandle ShadowShader;
	ShaderHandle ForwardShader;
	PipelineHandle ShadowPipeline;
	ShaderHandle ShadowCutoutShader; // the shadow pass of cut-out materials samples their texture
	PipelineHandle ShadowCutoutPipeline;
	bool HasCutOut = false;
	PipelineHandle ForwardPipeline;

	// Translucency (created on demand by SetScene).
	bool HasTranslucent = false, HasGlass = false;
	ShaderHandle CompositeShader;
	PipelineHandle BlendPipeline, GlassPipeline, CompositePipeline;
	BufferHandle FullscreenTriangle;
	SamplerHandle ScreenSampler; // trilinear, clamped: refraction lookups (rough glass reads blurrier mips)
	SamplerHandle PointSampler;  // nearest: composite copy (depth textures)
	TextureHandle OpaqueColor, OpaqueDepth;
	FramebufferHandle OpaqueFramebuffer;
	cr::Int2 OpaqueSize{0};

	cr::Float4x4 SunViewProj{1.0f};

	// Sky from Scene::environment (created on demand by SetScene).
	void EnsureFullscreenTriangle();
	void CreateSky(const Environment& inEnvironment);
	void DrawSky();
	ShaderHandle SkyShader;
	PipelineHandle SkyPipeline;
	SamplerHandle SkySampler;
	TextureHandle SkyTexture; // RGBA16F cube

	// Image based lighting from the same environment.
	void CreateIbl(const Environment& inEnvironment);
	void BindIbl();
	TextureHandle BlackCube;   // bound when there is no environment
	TextureHandle Prefiltered; // RGBA16F
	TextureHandle DfgTexture;  // RGBA16F, cr/Brdf.h's table in red and green
	SamplerHandle CubeMipSampler;
};

// Vertex layout matching cr::Vertex (locations 0..3 = position, normal, uv, tangent).
CR_API VertexLayout StandardVertexLayout();

} // namespace cr
