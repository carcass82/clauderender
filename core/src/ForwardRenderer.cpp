#include "cr/ForwardRenderer.h"
#include "cr/Types.h"

#include "Ibl.h"
#include "cr/Log.h"
#include "cr/ShaderLibrary.h"

#include <glm/exponential.hpp>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace cr
{

namespace
{

// Uniform-buffer range binding offsets must be aligned. 256 is the largest value
// required by common GPUs (GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT / Vulkan minUniformBufferOffsetAlignment).
constexpr usize kUNIFORM_ALIGN = 256;

// RGBA16F texels (alpha 1) for UpdateTexture.
void PackHalf(const glm::vec3* inColors, usize inCount, std::vector<u16>& outHalves)
{
	outHalves.resize(inCount * 4);
	for (usize i = 0; i < inCount; ++i)
	{
		const u64 packed = glm::packHalf4x16(glm::vec4(inColors[i], 1.0f));
		std::memcpy(&outHalves[i * 4], &packed, sizeof(packed));
	}
}

// --- std140 layouts, mirrored in shaders/glsl/common.glsl ---
struct FrameData
{
	glm::mat4 View;
	glm::mat4 Projection;
	glm::mat4 ViewProj;
	glm::mat4 SunViewProj;
	glm::vec4 CameraPosition; // xyz
	glm::vec4 Ambient;        // rgb, w = exposure
	glm::vec4 SunDirection;   // xyz = direction the light travels
	glm::vec4 SunColor;       // rgb = color * intensity, w = 1 if there is a sun
	glm::vec4 ShadowParams;   // x = 1 / shadow map size, y = point light count, w = shadows enabled
	glm::mat4 InvViewProj;
	glm::vec4 Ibl; // x = 1 when lit by the environment; yzw: constants of Ibl.h
};

struct ObjectData
{
	glm::mat4 Model;
	glm::mat4 NormalMatrix;
	glm::vec4 BoundingSphere; // world centre, w = radius
};

struct MaterialData
{
	glm::vec4 Diffuse;  // rgb, a = opacity
	glm::vec4 Specular; // rgb, a = shininess
	glm::vec4 Emissive; // rgb
	glm::vec4 Params;   // x = transmission, y = ior, z = 1 if alpha blended
};

struct PointLightData
{
	glm::vec4 PositionRange;  // xyz, w = range
	glm::vec4 ColorIntensity; // rgb * intensity
};

struct LightsData
{
	PointLightData Points[ForwardRenderer::kMAX_POINT_LIGHTS];
};

static_assert(sizeof(ObjectData) <= kUNIFORM_ALIGN && sizeof(MaterialData) <= kUNIFORM_ALIGN);

TextureHandle CreateTextureFromImage(IRenderDevice& inDevice, const Image& inImage, bool inSrgb)
{
	TextureDesc desc;
	desc.Format = inSrgb ? Format::eRGB_A8_S_RGB : Format::eRGB_A8;
	desc.Width = inImage.Width;
	desc.Height = inImage.Height;
	desc.MipLevels = 0;
	desc.Data = inImage.Pixels.data();
	desc.DebugName = inImage.Path;
	TextureHandle tex = inDevice.CreateTexture(desc);
	inDevice.GenerateMips(tex);
	return tex;
}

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
	BlackCube = Device.CreateTexture({.Type = TextureType::eCUBE,
	                                  .Format = Format::eRGB_A16_F,
	                                  .Width = 1,
	                                  .Height = 1,
	                                  .Layers = 6,
	                                  .DebugName = "BlackCube"});
	const u16 black[4] = {};
	for (int face = 0; face < 6; ++face)
	{
		Device.UpdateTexture(BlackCube, black, 0, face);
	}
	CubeMipSampler = Device.CreateSampler({.Address = AddressMode::eCLAMP_TO_EDGE});

	LinearSampler = Device.CreateSampler({.MaxAnisotropy = 8.0f});
	ShadowSampler = Device.CreateSampler({.Mipmaps = false,
	                                      .Address = AddressMode::eCLAMP_TO_BORDER,
	                                      .Compare = true,
	                                      .CompareOp = CompareOp::eLESS_EQUAL,
	                                      .BorderColor = glm::vec4(1.0f)});

	FrameBuffer = Device.CreateBuffer({BufferType::eUNIFORM, sizeof(FrameData), nullptr, true, "FrameData"});
	LightsBuffer = Device.CreateBuffer({BufferType::eUNIFORM, sizeof(LightsData), nullptr, true, "LightsData"});

	ForwardShader = LoadShader(Device, "forward");
	ShadowShader = LoadShader(Device, "shadow");
	if (!ForwardShader || !ShadowShader)
	{
		return false;
	}

	PipelineDesc forward;
	forward.Shader = ForwardShader;
	forward.VertexLayout = StandardVertexLayout();
	forward.DebugName = "forward";
	ForwardPipeline = Device.CreatePipeline(forward);

	PipelineDesc shadow;
	shadow.Shader = ShadowShader;
	shadow.VertexLayout = StandardVertexLayout();
	shadow.ColorWrite = false;
	shadow.Cull = CullMode::eNONE; // the ground plane is single sided
	shadow.DepthBiasConstant = Settings.ShadowBiasConstant;
	shadow.DepthBiasSlope = Settings.ShadowBiasSlope;
	shadow.DebugName = "shadow";
	ShadowPipeline = Device.CreatePipeline(shadow);

	return ForwardPipeline && ShadowPipeline;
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
	Device.DestroyTexture(IblTable);
	Prefiltered = {};
	IblTable = {};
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
	HasTranslucent = HasGlass = false;

	for (const MeshData& mesh : inScene.Meshes)
	{
		GpuMesh gpu;
		gpu.VertexBuffer = Device.CreateBuffer(
			{BufferType::eVERTEX, mesh.Vertices.size() * sizeof(Vertex), mesh.Vertices.data(), false, mesh.Name});
		gpu.IndexBuffer = Device.CreateBuffer(
			{BufferType::eINDEX, mesh.Indices.size() * sizeof(u32), mesh.Indices.data(), false, mesh.Name});
		gpu.SubMeshes = mesh.SubMeshes;
		Meshes.push_back(std::move(gpu));
	}

	// Images are sRGB only when used as diffuse maps.
	std::vector<bool> isColor(inScene.Images.size(), false);
	for (const Material& m : inScene.Materials)
	{
		if (m.DiffuseTexture >= 0)
		{
			isColor[m.DiffuseTexture] = true;
		}
	}
	for (usize i = 0; i < inScene.Images.size(); ++i)
	{
		Textures.push_back(CreateTextureFromImage(Device, inScene.Images[i], isColor[i]));
	}

	std::vector<u8> materialBytes(std::max<usize>(inScene.Materials.size(), 1) * kUNIFORM_ALIGN, 0);
	for (usize i = 0; i < inScene.Materials.size(); ++i)
	{
		const Material& m = inScene.Materials[i];
		MaterialData data{glm::vec4(m.Diffuse, m.Opacity),
		                  glm::vec4(m.Specular, m.Shininess),
		                  glm::vec4(m.Emissive, 0.0f),
		                  glm::vec4(m.Transmission, m.Ior, m.Blend ? 1.0f : 0.0f, 0.0f)};
		HasTranslucent = HasTranslucent || m.IsTranslucent();
		HasGlass = HasGlass || m.Transmission > 0.0f;
		std::memcpy(materialBytes.data() + i * kUNIFORM_ALIGN, &data, sizeof(data));

		auto pick = [&](int inIndex, TextureHandle inFallback)
		{ return inIndex >= 0 ? Textures[inIndex] : inFallback; };
		Materials.push_back({pick(m.DiffuseTexture, WhiteTexture),
		                     pick(m.NormalTexture, FlatNormalTexture),
		                     pick(m.SpecularTexture, WhiteTexture)});
	}
	MaterialBuffer = Device.CreateBuffer(
		{BufferType::eUNIFORM, materialBytes.size(), materialBytes.data(), false, "MaterialData"});

	if (inScene.Environment.IsValid())
	{
		CreateSky(inScene.Environment);
		CreateIbl(inScene.Environment);
	}

	// Translucency resources, created the first time a scene needs them.
	if (HasTranslucent && !BlendPipeline)
	{
		PipelineDesc blend;
		blend.Shader = ForwardShader;
		blend.VertexLayout = StandardVertexLayout();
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
		ScreenSampler = Device.CreateSampler({.Mipmaps = false, .Address = AddressMode::eCLAMP_TO_EDGE});
		PointSampler = Device.CreateSampler({.MinFilter = Filter::eNEAREST,
		                                     .MagFilter = Filter::eNEAREST,
		                                     .Mipmaps = false,
		                                     .Address = AddressMode::eCLAMP_TO_EDGE});
		PipelineDesc composite;
		composite.Shader = CompositeShader;
		composite.VertexLayout = {{{0, VertexFormat::eFLOAT3, 0}}, 12};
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
		const float triangle[] = {-1, -1, 0, 3, -1, 0, -1, 3, 0};
		FullscreenTriangle = Device.CreateBuffer(
			{BufferType::eVERTEX, sizeof(triangle), triangle, false, "FullscreenTriangle"});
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
		sky.VertexLayout = {{{0, VertexFormat::eFLOAT3, 0}}, 12};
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
	                                   .Format = Format::eRGB_A16_F,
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
	std::vector<u16> half;
	for (int face = 0; face < 6; ++face)
	{
		PackHalf(&inEnvironment.Texels[faceTexels * face], faceTexels, half);
		Device.UpdateTexture(SkyTexture, half.data(), 0, face);
	}
}

void ForwardRenderer::CreateIbl(const Environment& inEnvironment)
{
	const Ibl ibl = BuildIbl(inEnvironment);
	Prefiltered = Device.CreateTexture({.Type = TextureType::eCUBE,
	                                    .Format = Format::eRGB_A16_F,
	                                    .Width = kIBL_SIZE,
	                                    .Height = kIBL_SIZE,
	                                    .Layers = 6,
	                                    .MipLevels = kIBL_LEVELS,
	                                    .DebugName = "Prefiltered"});
	IblTable = Device.CreateTexture(
		{.Format = Format::eRGB_A16_F, .Width = kIBL_TABLE_SIZE, .Height = kIBL_TABLE_SIZE, .DebugName = "IblTable"});
	if (!Prefiltered || !IblTable)
	{
		LogError("ForwardRenderer: no image based lighting");
		return;
	}
	std::vector<u16> half;
	for (int level = 0; level < kIBL_LEVELS; ++level)
	{
		const usize faceTexels = usize(kIBL_SIZE >> level) * (kIBL_SIZE >> level);
		for (int face = 0; face < 6; ++face)
		{
			PackHalf(&ibl.Prefiltered[usize(level)][faceTexels * face], faceTexels, half);
			Device.UpdateTexture(Prefiltered, half.data(), level, face);
		}
	}
	const std::vector<glm::vec3> grey(ibl.Table.begin(), ibl.Table.end());
	PackHalf(grey.data(), grey.size(), half);
	Device.UpdateTexture(IblTable, half.data(), 0, 0);
}

void ForwardRenderer::BindIbl()
{
	const bool ready = Prefiltered && IblTable;
	Device.BindTexture(kPREFILTERED_TEX_SLOT, ready ? Prefiltered : BlackCube, CubeMipSampler);
	// One mip only in the table, so the mipmapped clamped sampler serves it too.
	Device.BindTexture(kIBL_TABLE_TEX_SLOT, ready ? IblTable : WhiteTexture, CubeMipSampler);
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

bool ForwardRenderer::IsTranslucent(int inMaterialIndex) const
{
	return inMaterialIndex >= 0 && inMaterialIndex < int(SceneRef->Materials.size())
	       && SceneRef->Materials[usize(inMaterialIndex)].IsTranslucent();
}

bool ForwardRenderer::IsGlass(int inMaterialIndex) const
{
	return inMaterialIndex >= 0 && inMaterialIndex < int(SceneRef->Materials.size())
	       && SceneRef->Materials[usize(inMaterialIndex)].Transmission > 0.0f;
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

glm::mat4 ForwardRenderer::ComputeSunViewProj() const
{
	const Light* sun = FindSun();
	Bounds bounds = SceneRef->ComputeBounds();
	if (!sun || !bounds.IsValid())
	{
		return glm::mat4(1.0f);
	}

	// An orthographic projection enclosing the whole scene bounding sphere.
	glm::vec3 center = bounds.Center();
	float radius = std::max(glm::length(bounds.Extent()) * 0.5f, 0.01f);
	glm::vec3 dir = glm::normalize(sun->Direction);
	glm::vec3 up = std::abs(dir.y) > 0.99f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
	glm::mat4 view = glm::lookAt(center - dir * radius * 2.0f, center, up);
	glm::mat4 proj = glm::ortho(-radius, radius, -radius, radius, radius, radius * 3.0f);
	return proj * view;
}

void ForwardRenderer::UpdateFrameData(const Camera& inCamera)
{
	SunViewProj = ComputeSunViewProj();
	const Light* sun = FindSun();

	LightsData lights{};
	int pointCount = 0;
	for (const Light& light : SceneRef->Lights)
	{
		if (light.Type != LightType::ePOINT || pointCount == kMAX_POINT_LIGHTS)
		{
			continue;
		}
		lights.Points[pointCount++] = {glm::vec4(light.Position, light.Range),
		                               glm::vec4(light.Color * light.Intensity, 0.0f)};
	}
	Device.UpdateBuffer(LightsBuffer, &lights, sizeof(lights));

	FrameData frame{};
	frame.View = inCamera.View();
	frame.Projection = inCamera.Projection();
	frame.ViewProj = frame.Projection * frame.View;
	frame.InvViewProj = glm::inverse(frame.ViewProj);
	frame.SunViewProj = SunViewProj;
	frame.CameraPosition = glm::vec4(inCamera.Position, 1.0f);
	frame.Ambient = glm::vec4(SceneRef->Ambient, SceneRef->Exposure);
	frame.Ibl = glm::vec4(Prefiltered && IblTable ? 1.0f : 0.0f,
	                      float(kIBL_LEVELS - 1),
	                      float(kIBL_TABLE_SIZE),
	                      float(kIBL_MAX_EXPONENT_LOG2));
	if (sun)
	{
		frame.SunDirection = glm::vec4(glm::normalize(sun->Direction), 0.0f);
		frame.SunColor = glm::vec4(sun->Color * sun->Intensity, 1.0f);
	}
	bool shadows = Settings.Shadows && sun && sun->CastShadows;
	frame.ShadowParams = glm::vec4(1.0f / float(Settings.ShadowMapSize), float(pointCount), 0.0f, shadows ? 1.0f : 0.0f);
	Device.UpdateBuffer(FrameBuffer, &frame, sizeof(frame));

	// Per-instance transforms, one aligned slot each.
	usize count = std::max<usize>(SceneRef->Instances.size(), 1);
	if (count > ObjectCapacity)
	{
		Device.DestroyBuffer(ObjectBuffer);
		ObjectBuffer = Device.CreateBuffer({BufferType::eUNIFORM, count * kUNIFORM_ALIGN, nullptr, true, "ObjectData"});
		ObjectCapacity = count;
	}
	std::vector<u8> bytes(count * kUNIFORM_ALIGN, 0);
	for (usize i = 0; i < SceneRef->Instances.size(); ++i)
	{
		const glm::mat4& model = SceneRef->Instances[i].Transform;
		const Bounds& b = SceneRef->Meshes[SceneRef->Instances[i].MeshIndex].Bounds;
		// shortcut: sphere of the largest half extent, exact for spheres; fine as a glass thickness guess.
		const float scale = std::max(
			{glm::length(glm::vec3(model[0])), glm::length(glm::vec3(model[1])), glm::length(glm::vec3(model[2]))});
		const glm::vec3 half = b.IsValid() ? b.Extent() * 0.5f : glm::vec3(0.0f);
		const glm::vec3 center = b.IsValid() ? glm::vec3(model * glm::vec4(b.Center(), 1.0f)) : glm::vec3(model[3]);
		ObjectData data{model,
		                glm::transpose(glm::inverse(model)),
		                glm::vec4(center, std::max({half.x, half.y, half.z}) * scale)};
		std::memcpy(bytes.data() + i * kUNIFORM_ALIGN, &data, sizeof(data));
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
			if (inFilter != DrawFilter::eALL
			    && IsTranslucent(sub.MaterialIndex) != (inFilter == DrawFilter::eTRANSLUCENT))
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
		int m = std::clamp(inSub.MaterialIndex, 0, int(Materials.size()) - 1);
		const GpuMaterial& mat = Materials[m];
		Device.BindUniformBuffer(kMATERIAL_SLOT, MaterialBuffer, m * kUNIFORM_ALIGN, sizeof(MaterialData));
		Device.BindTexture(kDIFFUSE_TEX_SLOT, mat.Diffuse, LinearSampler);
		Device.BindTexture(kNORMAL_TEX_SLOT, mat.Normal, LinearSampler);
		Device.BindTexture(kSPECULAR_TEX_SLOT, mat.Specular, LinearSampler);
	}
	Device.DrawIndexed(inSub.IndexCount, inSub.FirstIndex);
}

// Translucent sub-meshes, farthest first (by the centre of the instance's bounds).
void ForwardRenderer::DrawTranslucent(const Camera& inCamera)
{
	std::vector<TranslucentDraw> draws;
	for (usize i = 0; i < SceneRef->Instances.size(); ++i)
	{
		const MeshInstance& inst = SceneRef->Instances[i];
		const MeshData& mesh = SceneRef->Meshes[inst.MeshIndex];
		const glm::vec3 center(inst.Transform * glm::vec4(mesh.Bounds.Center(), 1.0f));
		const float distance = glm::length(center - inCamera.Position);
		for (usize s = 0; s < mesh.SubMeshes.size(); ++s)
		{
			if (IsTranslucent(mesh.SubMeshes[s].MaterialIndex))
			{
				draws.push_back({distance, i, s});
			}
		}
	}
	std::stable_sort(draws.begin(),
	                 draws.end(),
	                 [](const TranslucentDraw& inA, const TranslucentDraw& inB)
	                 { return inA.Distance > inB.Distance; });
	for (const TranslucentDraw& d : draws)
	{
		const SubMesh& sub = Meshes[SceneRef->Instances[d.Instance].MeshIndex].SubMeshes[d.SubMesh];
		Device.SetPipeline(IsGlass(sub.MaterialIndex) ? GlassPipeline : BlendPipeline);
		DrawSubMesh(d.Instance, sub, true);
	}
}

bool ForwardRenderer::EnsureOpaqueTarget()
{
	const glm::ivec2 size = Device.BackbufferSize();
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
		{.Format = Format::eRGB_A8, .Width = size.x, .Height = size.y, .Usage = usage, .DebugName = "OpaqueColor"});
	OpaqueDepth = Device.CreateTexture(
		{.Format = Format::eDEPTH32_F, .Width = size.x, .Height = size.y, .Usage = usage, .DebugName = "OpaqueDepth"});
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
		ShadowMap = Device.CreateTexture({.Format = Format::eDEPTH32_F,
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
	DrawScene(false);
	Device.EndPass();
}

glm::vec4 ForwardRenderer::ClearColor() const
{
	if (SceneRef && SceneRef->Background)
	{
		// Same tone map + gamma as forward.frag, so the sky matches the path tracer's.
		const glm::vec3 exposed = *SceneRef->Background * SceneRef->Exposure;
		glm::vec3 c = exposed / (1.0f + exposed);
		return glm::vec4(glm::pow(c, glm::vec3(1.0f / 2.2f)), 1.0f);
	}
	return Settings.ClearColor;
}

void ForwardRenderer::RenderMainPass(const Camera& /*camera*/)
{
	Device.BeginPass({.Color = ClearColor(), .DebugName = "Forward"});
	DrawSky();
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
	if (!ShadowMap || (Settings.Shadows && FindSun() && FindSun()->CastShadows))
	{
		RenderShadowPass();
	}
	if (HasTranslucent)
	{
		RenderTranslucentPasses(inCamera);
	}
	else
	{
		RenderMainPass(inCamera);
	}
}

} // namespace cr
