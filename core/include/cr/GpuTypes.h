#pragma once

#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"
#include "cr/base/String.h"

namespace cr
{

// ---------------------------------------------------------------------------
// Handles: a plain id, 0 means "invalid". The render kernel owns the objects.
// ---------------------------------------------------------------------------
template<typename Tag>
struct Handle
{
	u32 Id = 0;
	bool IsValid() const { return Id != 0; }
	explicit operator bool() const { return IsValid(); }
	bool operator==(const Handle&) const = default;
};

using BufferHandle = Handle<struct BufferTag>;
using TextureHandle = Handle<struct TextureTag>;
using SamplerHandle = Handle<struct SamplerTag>;
using ShaderHandle = Handle<struct ShaderTag>;
using PipelineHandle = Handle<struct PipelineTag>;
using FramebufferHandle = Handle<struct FramebufferTag>;

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------
enum class BufferType
{
	eVERTEX,
	eINDEX,
	eUNIFORM,
	eSTORAGE
};

struct BufferDesc
{
	BufferType Type = BufferType::eVERTEX;
	usize Size = 0;
	const void* Data = nullptr; // optional initial contents
	bool Dynamic = false;       // true if updated often with UpdateBuffer()
	cr::String DebugName;
};

// ---------------------------------------------------------------------------
// Textures and samplers
// ---------------------------------------------------------------------------
enum class TextureType
{
	eTEX2_D,
	eTEX2_D_ARRAY,
	eCUBE
};

enum class PixelFormat
{
	eUNKNOWN,
	eR8,
	eR_G8,
	eRGB_A8,
	eRGB_A8_S_RGB,
	eR16_F,
	eR_G16_F,
	eRGB_A16_F,
	eR32_F,
	eR_G32_F,
	eRGB_A32_F,
	eR32_UI,
	eDEPTH32_F,
	eDEPTH24_STENCIL8,
};

inline bool IsDepthFormat(PixelFormat inF)
{
	return inF == PixelFormat::eDEPTH32_F || inF == PixelFormat::eDEPTH24_STENCIL8;
}

enum class TextureUsage : u32
{
	eSAMPLED = 1 << 0,
	eRENDER_TARGET = 1 << 1, // color or depth attachment
	eSTORAGE = 1 << 2,       // image load/store
};

constexpr TextureUsage operator|(TextureUsage inA, TextureUsage inB)
{
	return TextureUsage(u32(inA) | u32(inB));
}

// True when `inFlags` contains every bit of `inBit`.
constexpr bool HasUsage(TextureUsage inFlags, TextureUsage inBit)
{
	return (u32(inFlags) & u32(inBit)) == u32(inBit);
}

struct TextureDesc
{
	TextureType Type = TextureType::eTEX2_D;
	PixelFormat Format = PixelFormat::eRGB_A8;
	int Width = 1;
	int Height = 1;
	int Layers = 1;    // array layers (Tex2DArray), 6 for cube maps
	int MipLevels = 1; // 0 = full mip chain
	TextureUsage Usage = TextureUsage::eSAMPLED;
	const void* Data = nullptr; // optional mip 0 / layer 0 contents
	cr::String DebugName;
};

enum class Filter
{
	eNEAREST,
	eLINEAR
};
enum class AddressMode
{
	eREPEAT,
	eCLAMP_TO_EDGE,
	eCLAMP_TO_BORDER,
	eMIRRORED_REPEAT
};
enum class CompareOp
{
	eNEVER,
	eLESS,
	eLESS_EQUAL,
	eEQUAL,
	eGREATER_EQUAL,
	eGREATER,
	eNOT_EQUAL,
	eALWAYS
};

struct SamplerDesc
{
	Filter MinFilter = Filter::eLINEAR;
	Filter MagFilter = Filter::eLINEAR;
	bool Mipmaps = true;
	AddressMode Address = AddressMode::eREPEAT;
	float MaxAnisotropy = 1.0f;
	bool Compare = false; // depth comparison (shadow samplers)
	CompareOp CompareOp = CompareOp::eLESS_EQUAL;
	cr::Float4 BorderColor{1.0f};
};

// ---------------------------------------------------------------------------
// Shaders and pipelines
// ---------------------------------------------------------------------------
// Source code in the language of the active backend (see IRenderDevice::ShaderLanguage()).
// A graphics shader has vertex + fragment, a compute shader only compute.
struct ShaderDesc
{
	cr::String Vertex;
	cr::String Fragment;
	cr::String Compute;
	cr::String DebugName;
};

enum class VertexFormat
{
	eFLOAT,
	eFLOAT2,
	eFLOAT3,
	eFLOAT4
};

struct VertexAttribute
{
	u32 Location = 0;
	VertexFormat Format = VertexFormat::eFLOAT3;
	u32 Offset = 0;
};

struct VertexLayout
{
	cr::Array<VertexAttribute> Attributes;
	u32 Stride = 0;
};

enum class PrimitiveType
{
	eTRIANGLES,
	eLINES,
	ePOINTS
};
enum class CullMode
{
	eNONE,
	eBACK,
	eFRONT
};
enum class BlendMode
{
	eOPAQUE,
	eALPHA, // "over": colour by the source alpha, and an opaque target stays opaque
	eADDITIVE
};

struct PipelineDesc
{
	ShaderHandle Shader;
	VertexLayout VertexLayout;
	PrimitiveType Primitive = PrimitiveType::eTRIANGLES;
	CullMode Cull = CullMode::eBACK;
	bool DepthTest = true;
	bool DepthWrite = true;
	CompareOp DepthCompare = CompareOp::eLESS_EQUAL;
	BlendMode Blend = BlendMode::eOPAQUE;
	bool ColorWrite = true;
	float DepthBiasConstant = 0.0f; // polygon offset units
	float DepthBiasSlope = 0.0f;    // polygon offset factor
	cr::String DebugName;
};

// ---------------------------------------------------------------------------
// Render targets and passes
// ---------------------------------------------------------------------------
struct FramebufferDesc
{
	cr::Array<TextureHandle> Colors;
	TextureHandle Depth;
	int DepthLayer = -1; // >= 0: attach a single layer of an array/cube depth texture
	cr::String DebugName;
};

struct Viewport
{
	int X = 0, Y = 0, Width = 0, Height = 0; // width/height 0 = whole target
};

struct PassDesc
{
	FramebufferHandle Framebuffer; // invalid = the window back buffer
	bool ClearColor = true;
	bool ClearDepth = true;
	cr::Float4 Color{0.0f, 0.0f, 0.0f, 1.0f};
	float Depth = 1.0f;
	Viewport Viewport;
	cr::String DebugName;
};

enum class IndexType
{
	eU_INT16,
	eU_INT32
};

struct DeviceCaps
{
	cr::String ApiName;
	cr::String DeviceName;
	bool Rasterization = false; // implements the raster part of IRenderDevice
	bool ComputeShaders = false;
	int MaxTextureSize = 0;
};

} // namespace cr
