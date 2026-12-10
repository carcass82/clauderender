#include "cr/ForwardRenderer.h"

#include "cr/Types.h"
#include "cr/base/Algorithm.h"
#include "cr/base/Containers.h"
#include "cr/base/Math.h"
#include "cr/base/MathTransform.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"

#include "Ibl.h"
#include "cr/Brdf.h"
#include "cr/Log.h"
#include "cr/ShaderLibrary.h"
#include "cr/ToneMap.h"

#ifdef CR_HAVE_MESHOPTIMIZER
#include <meshoptimizer.h>
#endif

namespace cr
{

namespace
{

// Uniform-buffer range binding offsets must be aligned. 256 is the largest value
// required by common GPUs (GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT / Vulkan minUniformBufferOffsetAlignment).
constexpr usize kUNIFORM_ALIGN = 256;

// FNV-1a over raw bytes: change detection for the shadow map and the object uniforms.
constexpr u64 kHASH_SEED = 14695981039346656037ull;
u64 HashBytes(u64 inHash, const void* inData, usize inSize)
{
	const auto* bytes = static_cast<const u8*>(inData);
	for (usize i = 0; i < inSize; ++i)
	{
		inHash = (inHash ^ bytes[i]) * 1099511628211ull;
	}
	return inHash;
}

// RGBA16F texels (alpha 1) for UpdateTexture.
void PackHalf(const cr::Float3* inColors, usize inCount, cr::Array<u16>& outHalves)
{
	outHalves.resize(inCount * 4);
	for (usize i = 0; i < inCount; ++i)
	{
		const u64 packed = cr::PackHalf4(cr::Float4(inColors[i], 1.0f));
		cr::MemCopy(&outHalves[i * 4], &packed, sizeof(packed));
	}
}

// --- std140 layouts, mirrored in shaders/glsl/common.glsl ---
struct FrameData
{
	cr::Float4x4 View;
	cr::Float4x4 Projection;
	cr::Float4x4 ViewProj;
	cr::Float4x4 SunViewProj;
	cr::Float4 CameraPosition; // xyz
	cr::Float4 Ambient;        // rgb, w = exposure
	cr::Float4 SunDirection;   // xyz = direction the light travels
	cr::Float4 SunColor;       // rgb = color * intensity, w = 1 if there is a sun
	cr::Float4 ShadowParams;   // x = 1 / shadow map size, y = point light count, w = shadows enabled
	cr::Float4x4 InvViewProj;
	cr::Float4 Ibl;     // x = 1 when lit by the environment, y = last roughness level, z = DFG table size, w = diffuse level
	cr::Float4 Display; // x = gamma, y = 1 / gamma
};

struct ObjectData
{
	cr::Float4x4 Model;
	cr::Float4x4 NormalMatrix;
	cr::Float4 BoundingSphere; // world centre, w = radius
};

struct MaterialData
{
	cr::Float4 BaseColor; // rgb, a = opacity
	cr::Float4 Emissive;  // rgb, a = ambient occlusion
	cr::Float4 Params;    // x = transmission, y = ior, z = 1 if alpha blended
	cr::Float4 Surface;   // x = metallic, y = roughness, z = reflectance
};

struct PointLightData
{
	cr::Float4 PositionRange;  // xyz, w = range
	cr::Float4 ColorIntensity; // rgb * intensity
};

struct LightsData
{
	PointLightData Points[ForwardRenderer::kMAX_POINT_LIGHTS];
};

static_assert(sizeof(ObjectData) <= kUNIFORM_ALIGN && sizeof(MaterialData) <= kUNIFORM_ALIGN);

TextureHandle CreateTextureFromImage(IRenderDevice& inDevice, const Image& inImage, bool inSrgb)
{
	TextureDesc desc;
	desc.Format = inSrgb ? PixelFormat::eRGB_A8_S_RGB : PixelFormat::eRGB_A8;
	desc.Width = inImage.Width;
	desc.Height = inImage.Height;
	desc.MipLevels = 0;
	desc.Data = inImage.Pixels.data();
	desc.DebugName = inImage.Path;
	TextureHandle tex = inDevice.CreateTexture(desc);
	inDevice.GenerateMips(tex);
	return tex;
}

#ifdef CR_HAVE_MESHOPTIMIZER
// Reorders the GPU copy of a mesh: triangles for the vertex cache, then for less overdraw, vertices in the order
// they are fetched. Translucent submeshes keep their triangle order, blending depends on it.
void OptimizeMesh(const cr::Array<Material>& inMaterials,
                  const cr::Array<SubMesh>& inSubMeshes,
                  cr::Array<Vertex>& inoutVertices,
                  cr::Array<u32>& inoutIndices)
{
	if (inoutVertices.empty() || inoutIndices.empty())
	{
		return;
	}
	for (const SubMesh& sub : inSubMeshes)
	{
		if (inMaterials[sub.MaterialIndex].IsTranslucent() || sub.IndexCount == 0)
		{
			continue;
		}
		u32* indices = inoutIndices.data() + sub.FirstIndex;
		// meshoptimizer's cost grows with the vertex count: pass only the range this submesh uses.
		u32 firstVertex = indices[0];
		u32 lastVertex = indices[0];
		for (u32 i = 0; i < sub.IndexCount; ++i)
		{
			firstVertex = cr::Min(firstVertex, indices[i]);
			lastVertex = cr::Max(lastVertex, indices[i]);
		}
		for (u32 i = 0; i < sub.IndexCount; ++i)
		{
			indices[i] -= firstVertex;
		}
		const usize vertexCount = lastVertex - firstVertex + 1;
		meshopt_optimizeVertexCache(indices, indices, sub.IndexCount, vertexCount);
		// 1.05: give up at most 5% of the vertex cache efficiency.
		meshopt_optimizeOverdraw(
			indices, indices, sub.IndexCount, &inoutVertices[firstVertex].Position.x, vertexCount, sizeof(Vertex), 1.05f);
		for (u32 i = 0; i < sub.IndexCount; ++i)
		{
			indices[i] += firstVertex;
		}
	}
	inoutVertices.resize(meshopt_optimizeVertexFetch(inoutVertices.data(),
	                                                 inoutIndices.data(),
	                                                 inoutIndices.size(),
	                                                 inoutVertices.data(),
	                                                 inoutVertices.size(),
	                                                 sizeof(Vertex)));
}
#endif

} // namespace

VertexLayout StandardVertexLayout()
{
	VertexLayout layout;
	layout.Stride = sizeof(Vertex);
	layout.Attributes = {
		{0, VertexFormat::eFLOAT3, u32(offsetof(Vertex, Position))},
		{1, VertexFormat::eFLOAT3, u32(offsetof(Vertex, Normal))},
		{2, VertexFormat::eFLOAT2, u32(offsetof(Vertex, Uv))},
		{3, VertexFormat::eFLOAT4, u32(offsetof(Vertex, Tangent))},
	};
	return layout;
}

ForwardRenderer::ForwardRenderer(IRenderDevice& inDevice)
	: Device(inDevice)
{
}

ForwardRenderer::~ForwardRenderer()
{
	ReleaseScene();
	Device.DestroyTexture(WhiteTexture);
	Device.DestroyTexture(FlatNormalTexture);
	Device.DestroySampler(SkySampler);
	Device.DestroySampler(CubeMipSampler);
	Device.DestroyTexture(BlackCube);
	Device.DestroyTexture(DfgTexture);
	Device.DestroyPipeline(SkyPipeline);
	Device.DestroyShader(SkyShader);
	Device.DestroySampler(LinearSampler);
	Device.DestroySampler(ShadowSampler);
	Device.DestroyBuffer(FrameBuffer);
	Device.DestroyBuffer(LightsBuffer);
	Device.DestroyFramebuffer(ShadowFramebuffer);
	Device.DestroyTexture(ShadowMap);
	Device.DestroyPipeline(ShadowPipeline);
	Device.DestroyPipeline(ForwardPipeline);
	Device.DestroyShader(ShadowShader);
	Device.DestroyPipeline(ShadowCutoutPipeline);
	Device.DestroyShader(ShadowCutoutShader);
	Device.DestroyShader(ForwardShader);
	Device.DestroyPipeline(BlendPipeline);
	Device.DestroyPipeline(GlassPipeline);
	Device.DestroyPipeline(CompositePipeline);
	Device.DestroyShader(CompositeShader);
	Device.DestroyBuffer(FullscreenTriangle);
	Device.DestroySampler(ScreenSampler);
	Device.DestroySampler(PointSampler);
	Device.DestroyFramebuffer(OpaqueFramebuffer);
	Device.DestroyTexture(OpaqueColor);
	Device.DestroyTexture(OpaqueDepth);
}

bool ForwardRenderer::Init()
{
	if (!Device.Caps().Rasterization)
	{
		LogError("ForwardRenderer: render kernel '{}' does not support rasterization", Device.Caps().ApiName);
		return false;
	}

	// Default textures: used when a material has no texture of that kind.
	Image white = Image::Solid(255, 255, 255);
	Image flatNormal = Image::Solid(128, 128, 255);
	WhiteTexture = CreateTextureFromImage(Device, white, false);
	FlatNormalTexture = CreateTextureFromImage(Device, flatNormal, false);
	// Cube slots need a cube even without an environment.
	BlackCube = Device.CreateTexture(
		{.Type = TextureType::eCUBE, .Format = PixelFormat::eRGB_A16_F, .Width = 1, .Height = 1, .Layers = 6, .DebugName = "BlackCube"});
	const u16 black[4] = {};
	for (i32 face = 0; face < 6; ++face)
	{
		Device.UpdateTexture(BlackCube, black, 0, face);
	}
	CubeMipSampler = Device.CreateSampler({.Address = AddressMode::eCLAMP_TO_EDGE});

	DfgTexture = Device.CreateTexture({.Format = PixelFormat::eRGB_A16_F, .Width = kDFG_SIZE, .Height = kDFG_SIZE, .DebugName = "Dfg"});
	if (!DfgTexture)
	{
		LogError("ForwardRenderer: cannot create the DFG table");
		return false;
	}
	cr::Array<cr::Float3> dfg;
	for (const cr::Float2& entry : BuildDfgTable())
	{
		dfg.push_back(cr::Float3(entry, 0.0f));
	}
	cr::Array<u16> dfgHalves;
	PackHalf(dfg.data(), dfg.size(), dfgHalves);
	Device.UpdateTexture(DfgTexture, dfgHalves.data(), 0, 0);

	LinearSampler = Device.CreateSampler({.MaxAnisotropy = 8.0f});
	ShadowSampler = Device.CreateSampler({.Mipmaps = false,
	                                      .Address = AddressMode::eCLAMP_TO_BORDER,
	                                      .Compare = true,
	                                      .CompareFunc = CompareOp::eLESS_EQUAL,
	                                      .BorderColor = cr::Float4(1.0f)});

	FrameBuffer = Device.CreateBuffer({BufferType::eUNIFORM, sizeof(FrameData), nullptr, true, "FrameData"});
	LightsBuffer = Device.CreateBuffer({BufferType::eUNIFORM, sizeof(LightsData), nullptr, true, "LightsData"});

	ForwardShader = LoadShader(Device, "forward");
	ShadowShader = LoadShader(Device, "shadow");
	ShadowCutoutShader = LoadShader(Device, "shadow_cutout");
	if (!ForwardShader || !ShadowShader || !ShadowCutoutShader)
	{
		return false;
	}

	PipelineDesc forward;
	forward.Shader = ForwardShader;
	forward.VertexInput = StandardVertexLayout();
	forward.DebugName = "forward";
	ForwardPipeline = Device.CreatePipeline(forward);

	PipelineDesc shadow;
	shadow.Shader = ShadowShader;
	shadow.VertexInput = StandardVertexLayout();
	shadow.ColorWrite = false;
	shadow.Cull = CullMode::eNONE; // the ground plane is single sided
	shadow.DepthBiasConstant = Settings.ShadowBiasConstant;
	shadow.DepthBiasSlope = Settings.ShadowBiasSlope;
	shadow.DebugName = "shadow";
	ShadowPipeline = Device.CreatePipeline(shadow);

	PipelineDesc cutout = shadow;
	cutout.Shader = ShadowCutoutShader;
	cutout.DebugName = "shadow cutout";
	ShadowCutoutPipeline = Device.CreatePipeline(cutout);

	return ForwardPipeline && ShadowPipeline && ShadowCutoutPipeline;
}

void ForwardRenderer::ReleaseScene()
{
	for (GpuMesh& mesh : Meshes)
	{
		Device.DestroyBuffer(mesh.VertexBuffer);
		Device.DestroyBuffer(mesh.IndexBuffer);
	}
	for (TextureHandle tex : Textures)
	{
		Device.DestroyTexture(tex);
	}
	Device.DestroyBuffer(ObjectBuffer);
	Device.DestroyBuffer(MaterialBuffer);
	Device.DestroyTexture(SkyTexture);
	SkyTexture = {};
	Device.DestroyTexture(Prefiltered);
	Prefiltered = {};
	Meshes.clear();
	Textures.clear();
	Materials.clear();
	ObjectBuffer = {};
	MaterialBuffer = {};
	ObjectCapacity = 0;
	SceneRef = nullptr;
}

void ForwardRenderer::SetScene(const Scene& inScene)
{
	ReleaseScene();
	SceneRef = &inScene;
	HasTranslucent = HasGlass = HasCutOut = false;
	ShadowValid = ObjectsValid = false;

	for (const MeshData& mesh : inScene.Meshes)
	{
		GpuMesh gpu;
#ifdef CR_HAVE_MESHOPTIMIZER
		// Copies: the scene stays as loaded, the path tracers and other users of it are not affected.
		cr::Array<Vertex> vertices = mesh.Vertices;
		cr::Array<u32> indices = mesh.Indices;
		OptimizeMesh(inScene.Materials, mesh.SubMeshes, vertices, indices);
#else
		const cr::Array<Vertex>& vertices = mesh.Vertices;
		const cr::Array<u32>& indices = mesh.Indices;
#endif
		gpu.VertexBuffer = Device.CreateBuffer({BufferType::eVERTEX, vertices.size() * sizeof(Vertex), vertices.data(), false, mesh.Name});
		gpu.IndexBuffer = Device.CreateBuffer({BufferType::eINDEX, indices.size() * sizeof(u32), indices.data(), false, mesh.Name});
		gpu.SubMeshes = mesh.SubMeshes;
		Meshes.push_back(cr::Move(gpu));
	}

	// Images are sRGB only when used as colour maps.
	cr::Array<bool> isColor(inScene.Images.size(), false);
	for (const Material& m : inScene.Materials)
	{
		for (const i32 image : {m.BaseColorTexture, m.EmissiveTexture})
		{
			if (image >= 0)
			{
				isColor[image] = true;
			}
		}
	}
	for (usize i = 0; i < inScene.Images.size(); ++i)
	{
		Textures.push_back(CreateTextureFromImage(Device, inScene.Images[i], isColor[i]));
	}

	cr::Array<u8> materialBytes(cr::Max<usize>(inScene.Materials.size(), 1) * kUNIFORM_ALIGN, 0);
	for (usize i = 0; i < inScene.Materials.size(); ++i)
	{
		const Material& m = inScene.Materials[i];
		MaterialData data{cr::Float4(m.BaseColor, m.Opacity),
		                  cr::Float4(m.Emissive, m.AmbientOcclusion),
		                  cr::Float4(m.Transmission, m.Ior, m.Blend ? 1.0f : 0.0f, 0.0f),
		                  cr::Float4(m.Metallic, m.Roughness, m.Reflectance, 0.0f)};
		HasTranslucent = HasTranslucent || m.IsTranslucent();
		HasGlass = HasGlass || m.Transmission > 0.0f;
		cr::MemCopy(materialBytes.data() + i * kUNIFORM_ALIGN, &data, sizeof(data));

		auto pick = [&](i32 inIndex, TextureHandle inFallback) { return inIndex >= 0 ? Textures[inIndex] : inFallback; };
		Materials.push_back({pick(m.BaseColorTexture, WhiteTexture),
		                     pick(m.NormalTexture, FlatNormalTexture),
		                     pick(m.MetallicRoughnessTexture, WhiteTexture),
		                     pick(m.OcclusionTexture, WhiteTexture),
		                     pick(m.EmissiveTexture, WhiteTexture),
		                     inScene.IsCutOut(m)});
		HasCutOut = HasCutOut || Materials.back().CutOut;
	}
	MaterialBuffer = Device.CreateBuffer({BufferType::eUNIFORM, materialBytes.size(), materialBytes.data(), false, "MaterialData"});

	if (inScene.Sky.IsValid())
	{
		CreateSky(inScene.Sky);
		CreateIbl(inScene.Sky);
	}

	// Translucency resources, created the first time a scene needs them.
	if (HasTranslucent && !BlendPipeline)
	{
		PipelineDesc blend;
		blend.Shader = ForwardShader;
		blend.VertexInput = StandardVertexLayout();
		blend.DepthWrite = false;
		blend.Blend = BlendMode::eALPHA;
		blend.DebugName = "forward blend";
		BlendPipeline = Device.CreatePipeline(blend);
		PipelineDesc glass = blend;
		glass.Blend = BlendMode::eOPAQUE; // the shader composes the refracted background itself
		glass.DebugName = "forward glass";
		GlassPipeline = Device.CreatePipeline(glass);
	}
	if (HasGlass && !CompositePipeline)
	{
		CompositeShader = LoadShader(Device, "composite");
		EnsureFullscreenTriangle();
		ScreenSampler = Device.CreateSampler({.Mipmaps = true, .Address = AddressMode::eCLAMP_TO_EDGE});
		PointSampler = Device.CreateSampler(
			{.MinFilter = Filter::eNEAREST, .MagFilter = Filter::eNEAREST, .Mipmaps = false, .Address = AddressMode::eCLAMP_TO_EDGE});
		PipelineDesc composite;
		composite.Shader = CompositeShader;
		composite.VertexInput = {{{0, VertexFormat::eFLOAT3, 0}}, 12};
		composite.Cull = CullMode::eNONE;
		composite.DepthCompare = CompareOp::eALWAYS; // writes the opaque depth everywhere
		composite.DebugName = "composite";
		if (CompositeShader)
		{
			CompositePipeline = Device.CreatePipeline(composite);
		}
		if (!CompositePipeline)
		{
			LogError("ForwardRenderer: composite pass unavailable, glass is drawn without refraction");
		}
	}
}

void ForwardRenderer::EnsureFullscreenTriangle()
{
	if (!FullscreenTriangle)
	{
		const f32 triangle[] = {-1, -1, 0, 3, -1, 0, -1, 3, 0};
		FullscreenTriangle = Device.CreateBuffer({BufferType::eVERTEX, sizeof(triangle), triangle, false, "FullscreenTriangle"});
	}
}

void ForwardRenderer::CreateSky(const Environment& inEnvironment)
{
	if (!SkyPipeline)
	{
		EnsureFullscreenTriangle();
		SkyShader = LoadShader(Device, "sky");
		PipelineDesc sky;
		sky.Shader = SkyShader;
		sky.VertexInput = {{{0, VertexFormat::eFLOAT3, 0}}, 12};
		sky.Cull = CullMode::eNONE;
		sky.DepthTest = false; // drawn first, behind everything
		sky.DepthWrite = false;
		sky.DebugName = "sky";
		if (SkyShader)
		{
			SkyPipeline = Device.CreatePipeline(sky);
		}
		SkySampler = Device.CreateSampler({.Mipmaps = false, .Address = AddressMode::eCLAMP_TO_EDGE});
	}
	SkyTexture = Device.CreateTexture({.Type = TextureType::eCUBE,
	                                   .Format = PixelFormat::eRGB_A16_F,
	                                   .Width = inEnvironment.Size,
	                                   .Height = inEnvironment.Size,
	                                   .Layers = 6,
	                                   .DebugName = "Environment"});
	if (!SkyPipeline || !SkyTexture)
	{
		LogError("ForwardRenderer: the sky cannot be drawn");
		return;
	}
	const usize faceTexels = usize(inEnvironment.Size) * inEnvironment.Size;
	cr::Array<u16> half;
	for (i32 face = 0; face < 6; ++face)
	{
		PackHalf(&inEnvironment.Texels[faceTexels * face], faceTexels, half);
		Device.UpdateTexture(SkyTexture, half.data(), 0, face);
	}
}

void ForwardRenderer::CreateIbl(const Environment& inEnvironment)
{
	const Ibl ibl = BuildIbl(inEnvironment);
	Prefiltered = Device.CreateTexture({.Type = TextureType::eCUBE,
	                                    .Format = PixelFormat::eRGB_A16_F,
	                                    .Width = kIBL_SIZE,
	                                    .Height = kIBL_SIZE,
	                                    .Layers = 6,
	                                    .MipLevels = kIBL_LEVELS,
	                                    .DebugName = "Prefiltered"});
	if (!Prefiltered)
	{
		LogError("ForwardRenderer: no image based lighting");
		return;
	}
	cr::Array<u16> half;
	for (i32 level = 0; level < kIBL_LEVELS; ++level)
	{
		const usize faceTexels = usize(kIBL_SIZE >> level) * (kIBL_SIZE >> level);
		for (i32 face = 0; face < 6; ++face)
		{
			PackHalf(&ibl.Prefiltered[usize(level)][faceTexels * face], faceTexels, half);
			Device.UpdateTexture(Prefiltered, half.data(), level, face);
		}
	}
}

void ForwardRenderer::BindIbl()
{
	Device.BindTexture(kPREFILTERED_TEX_SLOT, Prefiltered ? Prefiltered : BlackCube, CubeMipSampler);
	// One mip only in the table, so the mipmapped clamped sampler serves it too.
	Device.BindTexture(kDFG_TEX_SLOT, DfgTexture, CubeMipSampler);
}

// Inside a pass, before any geometry. Needs the frame data of UpdateFrameData().
void ForwardRenderer::DrawSky()
{
	if (!SkyTexture || !SkyPipeline)
	{
		return;
	}
	Device.SetPipeline(SkyPipeline);
	Device.BindUniformBuffer(kFRAME_SLOT, FrameBuffer);
	Device.BindTexture(0, SkyTexture, SkySampler);
	Device.SetVertexBuffer(FullscreenTriangle);
	Device.Draw(3);
}

bool ForwardRenderer::IsTranslucent(i32 inMaterialIndex) const
{
	return inMaterialIndex >= 0 && inMaterialIndex < i32(SceneRef->Materials.size()) && SceneRef->Materials[usize(inMaterialIndex)].IsTranslucent();
}

bool ForwardRenderer::IsGlass(i32 inMaterialIndex) const
{
	return inMaterialIndex >= 0 && inMaterialIndex < i32(SceneRef->Materials.size())
	       && SceneRef->Materials[usize(inMaterialIndex)].Transmission > 0.0f;
}

bool ForwardRenderer::IsCutOut(i32 inMaterialIndex) const
{
	return inMaterialIndex >= 0 && inMaterialIndex < i32(Materials.size()) && Materials[usize(inMaterialIndex)].CutOut;
}

const Light* ForwardRenderer::FindSun() const
{
	for (const Light& light : SceneRef->Lights)
	{
		if (light.Type == LightType::eDIRECTIONAL)
		{
			return &light;
		}
	}
	return nullptr;
}

cr::Float4x4 ForwardRenderer::ComputeSunViewProj() const
{
	const Light* sun = FindSun();
	Bounds bounds = SceneRef->ComputeBounds();
	if (!sun || !bounds.IsValid())
	{
		return cr::Float4x4(1.0f);
	}

	// An orthographic projection enclosing the whole scene bounding sphere.
	cr::Float3 center = bounds.Center();
	f32 radius = cr::Max(cr::Length(bounds.Extent()) * 0.5f, 0.01f);
	cr::Float3 dir = cr::Normalize(sun->Direction);
	cr::Float3 up = cr::Abs(dir.y) > 0.99f ? cr::Float3(0, 0, 1) : cr::Float3(0, 1, 0);
	cr::Float4x4 view = cr::LookAt(center - dir * radius * 2.0f, center, up);
	cr::Float4x4 proj = cr::Ortho(-radius, radius, -radius, radius, radius, radius * 3.0f);
	return proj * view;
}

void ForwardRenderer::UpdateFrameData(const Camera& inCamera)
{
	SunViewProj = ComputeSunViewProj();
	const Light* sun = FindSun();

	LightsData lights{};
	i32 pointCount = 0;
	for (const Light& light : SceneRef->Lights)
	{
		if (light.Type != LightType::ePOINT || pointCount == kMAX_POINT_LIGHTS)
		{
			continue;
		}
		lights.Points[pointCount++] = {cr::Float4(light.Position, light.Range), cr::Float4(light.Color * light.Intensity, 0.0f)};
	}
	Device.UpdateBuffer(LightsBuffer, &lights, sizeof(lights));

	FrameData frame{};
	frame.View = inCamera.View();
	frame.Projection = inCamera.Projection();
	frame.ViewProj = frame.Projection * frame.View;
	frame.InvViewProj = cr::Inverse(frame.ViewProj);
	frame.SunViewProj = SunViewProj;
	frame.CameraPosition = cr::Float4(inCamera.Position, 1.0f);
	frame.Ambient = cr::Float4(SceneRef->Ambient, SceneRef->Exposure);
	frame.Display = cr::Float4(SceneRef->Gamma,
	                           1.0f / SceneRef->Gamma,
	                           f32(SceneRef->DebugMode),
	                           f32(SceneRef->ToneMapping)); // z: DebugView, 0 = lit; w: ToneMapper
	frame.Ibl = cr::Float4(Prefiltered ? 1.0f : 0.0f, f32(kIBL_ROUGH_LEVELS - 1), f32(kDFG_SIZE), f32(kIBL_ROUGH_LEVELS));
	if (sun)
	{
		frame.SunDirection = cr::Float4(cr::Normalize(sun->Direction), 0.0f);
		frame.SunColor = cr::Float4(sun->Color * sun->Intensity, 1.0f);
	}
	bool shadows = Settings.Shadows && sun && sun->CastShadows;
	frame.ShadowParams = cr::Float4(1.0f / f32(Settings.ShadowMapSize), f32(pointCount), 0.0f, shadows ? 1.0f : 0.0f);
	Device.UpdateBuffer(FrameBuffer, &frame, sizeof(frame));

	// Per-instance transforms, one aligned slot each. Uploaded only when they changed (a still scene costs nothing).
	usize count = cr::Max<usize>(SceneRef->Instances.size(), 1);
	u64 objectsKey = kHASH_SEED;
	for (const MeshInstance& instance : SceneRef->Instances)
	{
		objectsKey = HashBytes(objectsKey, &instance.Transform, sizeof(instance.Transform));
		objectsKey = HashBytes(objectsKey, &instance.MeshIndex, sizeof(instance.MeshIndex));
	}
	ShadowKeyNow = HashBytes(HashBytes(objectsKey, &SunViewProj, sizeof(SunViewProj)), &Settings.ShadowMapSize, sizeof(Settings.ShadowMapSize));
	if (count <= ObjectCapacity && ObjectsValid && objectsKey == ObjectsKey)
	{
		return;
	}
	if (count > ObjectCapacity)
	{
		Device.DestroyBuffer(ObjectBuffer);
		ObjectBuffer = Device.CreateBuffer({BufferType::eUNIFORM, count * kUNIFORM_ALIGN, nullptr, true, "ObjectData"});
		ObjectCapacity = count;
	}
	ObjectsKey = objectsKey;
	ObjectsValid = true;
	cr::Array<u8> bytes(count * kUNIFORM_ALIGN, 0);
	for (usize i = 0; i < SceneRef->Instances.size(); ++i)
	{
		const cr::Float4x4& model = SceneRef->Instances[i].Transform;
		const Bounds& b = SceneRef->Meshes[SceneRef->Instances[i].MeshIndex].LocalBounds;
		// shortcut: sphere of the largest half extent, exact for spheres; fine as a glass thickness guess.
		const f32 scale = cr::Max({cr::Length(cr::Float3(model[0])), cr::Length(cr::Float3(model[1])), cr::Length(cr::Float3(model[2]))});
		const cr::Float3 half = b.IsValid() ? b.Extent() * 0.5f : cr::Float3(0.0f);
		const cr::Float3 center = b.IsValid() ? cr::Float3(model * cr::Float4(b.Center(), 1.0f)) : cr::Float3(model[3]);
		ObjectData data{model, cr::Transpose(cr::Inverse(model)), cr::Float4(center, cr::Max({half.x, half.y, half.z}) * scale)};
		cr::MemCopy(bytes.data() + i * kUNIFORM_ALIGN, &data, sizeof(data));
	}
	Device.UpdateBuffer(ObjectBuffer, bytes.data(), bytes.size());
}

void ForwardRenderer::DrawScene(bool inBindMaterials, DrawFilter inFilter)
{
	for (usize i = 0; i < SceneRef->Instances.size(); ++i)
	{
		const GpuMesh& mesh = Meshes[SceneRef->Instances[i].MeshIndex];
		for (const SubMesh& sub : mesh.SubMeshes)
		{
			const bool byTranslucency = inFilter == DrawFilter::eOPAQUE || inFilter == DrawFilter::eTRANSLUCENT;
			const bool byCutOut = inFilter == DrawFilter::eSOLID || inFilter == DrawFilter::eCUT_OUT;
			if ((byTranslucency && IsTranslucent(sub.MaterialIndex) != (inFilter == DrawFilter::eTRANSLUCENT))
			    || (byCutOut && IsCutOut(sub.MaterialIndex) != (inFilter == DrawFilter::eCUT_OUT)))
			{
				continue;
			}
			DrawSubMesh(i, sub, inBindMaterials);
		}
	}
}

void ForwardRenderer::DrawSubMesh(usize inInstance, const SubMesh& inSub, bool inBindMaterials)
{
	const GpuMesh& mesh = Meshes[SceneRef->Instances[inInstance].MeshIndex];
	Device.BindUniformBuffer(kOBJECT_SLOT, ObjectBuffer, inInstance * kUNIFORM_ALIGN, sizeof(ObjectData));
	Device.SetVertexBuffer(mesh.VertexBuffer);
	Device.SetIndexBuffer(mesh.IndexBuffer, IndexType::eU_INT32);
	if (inBindMaterials)
	{
		i32 m = cr::Clamp(inSub.MaterialIndex, 0, i32(Materials.size()) - 1);
		const GpuMaterial& mat = Materials[m];
		Device.BindUniformBuffer(kMATERIAL_SLOT, MaterialBuffer, m * kUNIFORM_ALIGN, sizeof(MaterialData));
		Device.BindTexture(kBASE_COLOR_TEX_SLOT, mat.BaseColor, LinearSampler);
		Device.BindTexture(kNORMAL_TEX_SLOT, mat.Normal, LinearSampler);
		Device.BindTexture(kMETALLIC_ROUGHNESS_TEX_SLOT, mat.MetallicRoughness, LinearSampler);
		Device.BindTexture(kOCCLUSION_TEX_SLOT, mat.Occlusion, LinearSampler);
		Device.BindTexture(kEMISSIVE_TEX_SLOT, mat.Emissive, LinearSampler);
	}
	Device.DrawIndexed(inSub.IndexCount, inSub.FirstIndex);
}

// Translucent sub-meshes, farthest first (by the centre of the instance's bounds).
void ForwardRenderer::DrawTranslucent(const Camera& inCamera)
{
	cr::Array<TranslucentDraw> draws;
	for (usize i = 0; i < SceneRef->Instances.size(); ++i)
	{
		const MeshInstance& inst = SceneRef->Instances[i];
		const MeshData& mesh = SceneRef->Meshes[inst.MeshIndex];
		const cr::Float3 center(inst.Transform * cr::Float4(mesh.LocalBounds.Center(), 1.0f));
		const f32 distance = cr::Length(center - inCamera.Position);
		for (usize s = 0; s < mesh.SubMeshes.size(); ++s)
		{
			if (IsTranslucent(mesh.SubMeshes[s].MaterialIndex))
			{
				draws.push_back({distance, i, s});
			}
		}
	}
	cr::StableSort(draws.begin(), draws.end(), [](const TranslucentDraw& inA, const TranslucentDraw& inB) { return inA.Distance > inB.Distance; });
	for (const TranslucentDraw& d : draws)
	{
		const SubMesh& sub = Meshes[SceneRef->Instances[d.Instance].MeshIndex].SubMeshes[d.SubMesh];
		Device.SetPipeline(IsGlass(sub.MaterialIndex) ? GlassPipeline : BlendPipeline);
		DrawSubMesh(d.Instance, sub, true);
	}
}

bool ForwardRenderer::EnsureOpaqueTarget()
{
	const cr::Int2 size = Device.BackbufferSize();
	if (size.x <= 0 || size.y <= 0)
	{
		return false;
	}
	if (size == OpaqueSize && OpaqueFramebuffer)
	{
		return true;
	}
	Device.DestroyFramebuffer(OpaqueFramebuffer);
	Device.DestroyTexture(OpaqueColor);
	Device.DestroyTexture(OpaqueDepth);
	const TextureUsage usage = TextureUsage::eSAMPLED | TextureUsage::eRENDER_TARGET;
	OpaqueColor = Device.CreateTexture(
		{.Format = PixelFormat::eRGB_A8, .Width = size.x, .Height = size.y, .MipLevels = 0, .Usage = usage, .DebugName = "OpaqueColor"});
	OpaqueDepth = Device.CreateTexture(
		{.Format = PixelFormat::eDEPTH32_F, .Width = size.x, .Height = size.y, .Usage = usage, .DebugName = "OpaqueDepth"});
	OpaqueFramebuffer = Device.CreateFramebuffer({.Colors = {OpaqueColor}, .Depth = OpaqueDepth, .DebugName = "Opaque"});
	OpaqueSize = size;
	return bool(OpaqueFramebuffer);
}

void ForwardRenderer::RenderTranslucentPasses(const Camera& inCamera)
{
	auto bindFrame = [&]
	{
		Device.SetPipeline(ForwardPipeline);
		Device.BindUniformBuffer(kFRAME_SLOT, FrameBuffer);
		Device.BindUniformBuffer(kLIGHTS_SLOT, LightsBuffer);
		Device.BindTexture(kSHADOW_TEX_SLOT, ShadowMap, ShadowSampler);
		BindIbl();
		Device.BindTexture(kSCENE_COLOR_TEX_SLOT, WhiteTexture, LinearSampler);
		Device.BindTexture(kSCENE_DEPTH_TEX_SLOT, WhiteTexture, LinearSampler);
	};

	if (HasGlass && CompositePipeline && EnsureOpaqueTarget())
	{
		Device.BeginPass({.Framebuffer = OpaqueFramebuffer, .Color = ClearColor(), .DebugName = "Opaque"});
		DrawSky();
		bindFrame();
		DrawScene(true, DrawFilter::eOPAQUE);
		Device.EndPass();
		Device.GenerateMips(OpaqueColor);

		Device.BeginPass({.Color = ClearColor(), .DebugName = "Translucent"});
		Device.SetPipeline(CompositePipeline);
		Device.BindTexture(0, OpaqueColor, PointSampler);
		Device.BindTexture(1, OpaqueDepth, PointSampler);
		Device.SetVertexBuffer(FullscreenTriangle);
		Device.Draw(3);
		bindFrame();
		Device.BindTexture(kSCENE_COLOR_TEX_SLOT, OpaqueColor, ScreenSampler);
		Device.BindTexture(kSCENE_DEPTH_TEX_SLOT, OpaqueDepth, PointSampler);
	}
	else
	{
		Device.BeginPass({.Color = ClearColor(), .DebugName = "Forward"});
		DrawSky();
		bindFrame();
		DrawScene(true, DrawFilter::eOPAQUE);
	}
	DrawTranslucent(inCamera);
	Device.EndPass();
}

void ForwardRenderer::RenderShadowPass()
{
	if (ShadowMapSizeInUse != Settings.ShadowMapSize)
	{
		Device.DestroyFramebuffer(ShadowFramebuffer);
		Device.DestroyTexture(ShadowMap);
		ShadowMap = Device.CreateTexture({.Format = PixelFormat::eDEPTH32_F,
		                                  .Width = Settings.ShadowMapSize,
		                                  .Height = Settings.ShadowMapSize,
		                                  .Usage = TextureUsage::eSAMPLED | TextureUsage::eRENDER_TARGET,
		                                  .DebugName = "ShadowMap"});
		ShadowFramebuffer = Device.CreateFramebuffer({.Depth = ShadowMap, .DebugName = "ShadowMap"});
		ShadowMapSizeInUse = Settings.ShadowMapSize;
	}

	Device.BeginPass({.Framebuffer = ShadowFramebuffer, .ClearColor = false, .DebugName = "Shadow"});
	Device.SetPipeline(ShadowPipeline);
	Device.BindUniformBuffer(kFRAME_SLOT, FrameBuffer);
	DrawScene(false, DrawFilter::eSOLID);
	if (HasCutOut)
	{
		Device.SetPipeline(ShadowCutoutPipeline);
		Device.BindUniformBuffer(kFRAME_SLOT, FrameBuffer);
		DrawScene(true, DrawFilter::eCUT_OUT);
	}
	Device.EndPass();
}

cr::Float4 ForwardRenderer::ClearColor() const
{
	if (SceneRef && SceneRef->DebugMode != DebugView::eNONE)
	{
		return cr::Float4(0.0f, 0.0f, 0.0f, 1.0f); // debug views have a black background
	}
	if (SceneRef && SceneRef->Background)
	{
		// Same tone map + gamma as forward.frag, so the sky matches the path tracer's.
		const cr::Float3 exposed = *SceneRef->Background * SceneRef->Exposure;
		const cr::Float3 c = ToneMap(exposed, i32(SceneRef->ToneMapping));
		return cr::Float4(cr::Pow(c, cr::Float3(1.0f / SceneRef->Gamma)), 1.0f);
	}
	return Settings.ClearColor;
}

void ForwardRenderer::RenderMainPass(const Camera& /*camera*/)
{
	Device.BeginPass({.Color = ClearColor(), .DebugName = "Forward"});
	if (SceneRef->DebugMode == DebugView::eNONE)
	{
		DrawSky();
	}
	Device.SetPipeline(ForwardPipeline);
	Device.BindUniformBuffer(kFRAME_SLOT, FrameBuffer);
	Device.BindUniformBuffer(kLIGHTS_SLOT, LightsBuffer);
	Device.BindTexture(kSHADOW_TEX_SLOT, ShadowMap, ShadowSampler);
	BindIbl();
	Device.BindTexture(kSCENE_COLOR_TEX_SLOT, WhiteTexture,
	                   LinearSampler); // declared by forward.frag
	Device.BindTexture(kSCENE_DEPTH_TEX_SLOT, WhiteTexture, LinearSampler);
	DrawScene(true);
	Device.EndPass();
}

void ForwardRenderer::Render(const Camera& inCamera)
{
	if (!SceneRef)
	{
		Device.BeginPass({.Color = ClearColor()});
		Device.EndPass();
		return;
	}
	UpdateFrameData(inCamera);
	// The shadow map always exists, so the main pass can bind it even with shadows off.
	// Debug views are unlit and opaque: no shadows, and one pass whatever the materials (the first surface shows its own data).
	const bool debugView = SceneRef->DebugMode != DebugView::eNONE;
	if (!ShadowMap || (!debugView && Settings.Shadows && FindSun() && FindSun()->CastShadows))
	{
		if (!ShadowMap || !ShadowValid || ShadowKey != ShadowKeyNow)
		{
			RenderShadowPass();
			ShadowKey = ShadowKeyNow;
			ShadowValid = true;
		}
	}
	if (HasTranslucent && !debugView)
	{
		RenderTranslucentPasses(inCamera);
	}
	else
	{
		RenderMainPass(inCamera);
	}
}

} // namespace cr
