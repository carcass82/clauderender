// DDS, KTX1 and KTX2 readers. Files are untrusted: every read goes through Reader::Has().

#include "CompressedImage.h"
#include <cr/Types.h>
#include <cr/base/Containers.h>
#include <cr/base/Math.h>
#include <cr/base/MathTransform.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>

#define BCDEC_STATIC
#define BCDEC_IMPLEMENTATION
#include <bcdec.h>

namespace cr
{

namespace
{

constexpr u32 kMAX_DIMENSION = 16384;
constexpr u32 kMAX_CUBE_SIZE = 4096;

constexpr u8 kKTX1_ID[12] = {0xAB, 'K', 'T', 'X', ' ', '1', '1', 0xBB, '\r', '\n', 0x1A, '\n'};
constexpr u8 kKTX2_ID[12] = {0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n'};

enum class Codec
{
	eNONE,
	eBC1,
	eBC1_OPAQUE,
	eBC2,
	eBC3,
	eBC4,
	eBC5,
	eBC6U,
	eBC6S,
	eBC7,
	eMASKS,
	eHALF, // RGB(A) half float
	eFLOAT // RGB(A) float
};

// How the texels are stored. For Codec::Masks: bytes per pixel and where each channel is.
struct Layout
{
	Codec Encoding = Codec::eNONE;
	u32 Bytes = 0;
	u32 Mask[4] = {0, 0, 0, 0}; // r, g, b, a; no alpha mask = opaque
	bool Grey = false;          // copy red to green and blue
};

// 8-bit channels in byte order; -1 = absent.
Layout Bytes(u32 inCount, i32 inR, i32 inG, i32 inB, i32 inA, bool inGrey = false)
{
	Layout layout{Codec::eMASKS, inCount, {}, inGrey};
	const i32 at[4] = {inR, inG, inB, inA};
	for (i32 i = 0; i < 4; ++i)
	{
		if (at[i] >= 0)
		{
			layout.Mask[i] = 0xffu << (8 * at[i]);
		}
	}
	return layout;
}

Layout Block(Codec inCodec)
{
	return {inCodec};
}

struct Reader
{
	const u8* Data;
	usize Size;
	bool Swap = false; // big-endian KTX1

	bool Has(u64 inOffset, u64 inCount) const { return inOffset <= Size && inCount <= Size - inOffset; }
	// The caller has checked the range.
	u32 U32(usize inOffset) const
	{
		const u8* p = Data + inOffset;
		const u32 v = u32(p[0]) | u32(p[1]) << 8 | u32(p[2]) << 16 | u32(p[3]) << 24;
		return Swap ? (v >> 24) | ((v >> 8) & 0xff00u) | ((v << 8) & 0xff0000u) | (v << 24) : v;
	}
	u64 U64(usize inOffset) const { return U32(inOffset) | u64(U32(inOffset + 4)) << 32; }
};

u8 Channel(u32 inPixel, u32 inMask, u8 inFallback)
{
	if (!inMask)
	{
		return inFallback;
	}
	u32 shift = 0;
	while (!((inMask >> shift) & 1u))
	{
		++shift;
	}
	const u32 max = inMask >> shift;
	return u8((u64((inPixel & inMask) >> shift) * 255 + max / 2) / max);
}

void DecodeBlock(Codec inCodec, const u8* inSrc, u8 (&outRgba)[64])
{
	for (i32 i = 0; i < 16; ++i)
	{
		outRgba[i * 4] = outRgba[i * 4 + 1] = outRgba[i * 4 + 2] = 0;
		outRgba[i * 4 + 3] = 255;
	}
	switch (inCodec)
	{
	case Codec::eBC1:
		bcdec_bc1(inSrc, outRgba, 16);
		break;
	case Codec::eBC1_OPAQUE:
		bcdec_bc1(inSrc, outRgba, 16);
		for (i32 i = 0; i < 16; ++i)
		{
			outRgba[i * 4 + 3] = 255;
		}
		break;
	case Codec::eBC2:
		bcdec_bc2(inSrc, outRgba, 16);
		break;
	case Codec::eBC3:
		bcdec_bc3(inSrc, outRgba, 16);
		break;
	case Codec::eBC7:
		bcdec_bc7(inSrc, outRgba, 16);
		break;
	case Codec::eBC4:
	{
		u8 r[16];
		bcdec_bc4(inSrc, r, 4);
		for (i32 i = 0; i < 16; ++i)
		{
			outRgba[i * 4] = r[i];
		}
		break;
	}
	case Codec::eBC5:
	{ // two-channel normal map: rebuild Z
		u8 rg[32];
		bcdec_bc5(inSrc, rg, 8);
		for (i32 i = 0; i < 16; ++i)
		{
			const f32 x = rg[i * 2] / 127.5f - 1.0f, y = rg[i * 2 + 1] / 127.5f - 1.0f;
			const f32 z = cr::Sqrt(cr::Max(0.0f, 1.0f - x * x - y * y));
			outRgba[i * 4] = rg[i * 2];
			outRgba[i * 4 + 1] = rg[i * 2 + 1];
			outRgba[i * 4 + 2] = u8((z + 1.0f) * 127.5f + 0.5f);
		}
		break;
	}
	case Codec::eBC6U:
	case Codec::eBC6S:
	{
		f32 rgb[48];
		bcdec_bc6h_float(inSrc, rgb, 12, inCodec == Codec::eBC6S);
		for (i32 i = 0; i < 48; ++i)
		{
			outRgba[i / 3 * 4 + i % 3] = u8(cr::Clamp(rgb[i], 0.0f, 1.0f) * 255.0f + 0.5f);
		}
		break;
	}
	default:
		break;
	}
}

// Where the top mip of each face is, as found by the container parsers.
struct Surfaces
{
	u32 Width = 0, Height = 0;
	Layout PixelLayout;
	u32 RowAlignment = 1; // uncompressed rows (KTX1: 4)
	bool BottomUp = false;
	u64 Offset = 0;     // face 0
	u64 FaceStride = 0; // 0 = from the size of face 0 (4-byte aligned)
	bool Cube = false;  // six faces, no array
};

bool IsBlocks(Codec inCodec)
{
	return inCodec != Codec::eMASKS && inCodec != Codec::eHALF && inCodec != Codec::eFLOAT;
}

u32 BlockBytes(Codec inCodec)
{
	return inCodec == Codec::eBC1 || inCodec == Codec::eBC1_OPAQUE || inCodec == Codec::eBC4 ? 8 : 16;
}

u64 RowBytes(const Layout& inLayout, u32 inWidth, u32 inRowAlignment)
{
	return IsBlocks(inLayout.Encoding) ? u64((inWidth + 3) / 4) * BlockBytes(inLayout.Encoding)
	                                   : (u64(inWidth) * inLayout.Bytes + inRowAlignment - 1) / inRowAlignment * inRowAlignment;
}

u64 Rows(const Layout& inLayout, u32 inHeight)
{
	return IsBlocks(inLayout.Encoding) ? (inHeight + 3) / 4 : inHeight;
}

bool Check(const Surfaces& inS, cr::String& outError)
{
	if (inS.PixelLayout.Encoding == Codec::eNONE)
	{
		outError = "unsupported pixel format";
		return false;
	}
	if (inS.Width == 0 || inS.Height == 0 || inS.Width > kMAX_DIMENSION || inS.Height > kMAX_DIMENSION)
	{
		outError = "invalid dimensions";
		return false;
	}
	return true;
}

// Points `src` at face `face`, after checking that the whole face is inside the file.
bool LocateFace(const Reader& inReader, const Surfaces& inS, i32 inFace, const u8*& outSrc, cr::String& outError)
{
	const u64 bytes = RowBytes(inS.PixelLayout, inS.Width, inS.RowAlignment) * Rows(inS.PixelLayout, inS.Height);
	const u64 stride = inS.FaceStride ? inS.FaceStride : (bytes + 3) / 4 * 4;
	const u64 offset = inS.Offset + stride * u64(inFace);
	if (offset < inS.Offset || !inReader.Has(offset, bytes))
	{
		outError = "file is truncated";
		return false;
	}
	outSrc = inReader.Data + offset;
	return true;
}

// Decodes face `face` to RGBA8, top row first.
bool DecodeRgba8(const Reader& inReader, const Surfaces& inS, i32 inFace, cr::Array<u8>& outPixels, cr::String& outError)
{
	const Layout& layout = inS.PixelLayout;
	const u32 width = inS.Width, height = inS.Height;
	const bool blocks = IsBlocks(layout.Encoding);
	const u32 blockBytes = BlockBytes(layout.Encoding);
	const u64 rowBytes = RowBytes(layout, width, inS.RowAlignment);
	const u64 rows = Rows(layout, height);
	const u8* src = nullptr;
	if (!LocateFace(inReader, inS, inFace, src, outError))
	{
		return false;
	}
	const bool bottomUp = inS.BottomUp;

	outPixels.assign(usize(width) * height * 4, 0);
	auto row = [&](u32 inY) { return &outPixels[usize(bottomUp ? height - 1 - inY : inY) * width * 4]; };
	if (blocks)
	{
		u8 block[64];
		for (u32 by = 0; by < rows; ++by)
		{
			for (u32 bx = 0; bx < (width + 3) / 4; ++bx)
			{
				DecodeBlock(layout.Encoding, src + by * rowBytes + bx * blockBytes, block);
				// Blocks at the right and bottom edges may be only partly inside the image.
				for (u32 y = 0; y < 4 && by * 4 + y < height; ++y)
				{
					cr::MemCopy(row(by * 4 + y) + bx * 16, &block[y * 16], cr::Min(4u, width - bx * 4) * 4);
				}
			}
		}
	}
	else
	{
		for (u32 y = 0; y < height; ++y)
		{
			for (u32 x = 0; x < width; ++x)
			{
				const u8* p = src + y * rowBytes + usize(x) * layout.Bytes;
				u32 value = 0;
				for (u32 i = 0; i < layout.Bytes; ++i)
				{
					value |= u32(p[i]) << (8 * i);
				}
				u8* out = row(y) + usize(x) * 4;
				out[0] = Channel(value, layout.Mask[0], 0);
				out[1] = layout.Grey ? out[0] : Channel(value, layout.Mask[1], 0);
				out[2] = layout.Grey ? out[0] : Channel(value, layout.Mask[2], 0);
				out[3] = Channel(value, layout.Mask[3], 255);
			}
		}
	}
	return true;
}

// Decodes face `face` to linear radiance, top row first.
bool DecodeRadiance(const Reader& inReader, const Surfaces& inS, i32 inFace, cr::Float3* outTexels, cr::String& outError)
{
	const Codec codec = inS.PixelLayout.Encoding;
	const u32 width = inS.Width, height = inS.Height;
	if (codec == Codec::eHALF || codec == Codec::eFLOAT || codec == Codec::eBC6U || codec == Codec::eBC6S)
	{
		const u64 rowBytes = RowBytes(inS.PixelLayout, width, inS.RowAlignment);
		const u64 rows = Rows(inS.PixelLayout, height);
		const u8* src = nullptr;
		if (!LocateFace(inReader, inS, inFace, src, outError))
		{
			return false;
		}
		auto row = [&](u32 inY) { return outTexels + usize(inS.BottomUp ? height - 1 - inY : inY) * width; };
		if (codec == Codec::eHALF || codec == Codec::eFLOAT)
		{
			// Little endian data, as the host.
			for (u32 y = 0; y < height; ++y)
			{
				for (u32 x = 0; x < width; ++x)
				{
					const u8* p = src + y * rowBytes + usize(x) * inS.PixelLayout.Bytes;
					for (i32 k = 0; k < 3; ++k)
					{
						if (codec == Codec::eHALF)
						{
							u16 h;
							cr::MemCopy(&h, p + 2 * k, 2);
							row(y)[x][k] = cr::UnpackHalf(h);
						}
						else
						{
							cr::MemCopy(&row(y)[x][k], p + 4 * k, 4);
						}
					}
				}
			}
			return true;
		}
		for (u32 by = 0; by < rows; ++by)
		{
			for (u32 bx = 0; bx < (width + 3) / 4; ++bx)
			{
				f32 rgb[48];
				bcdec_bc6h_float(src + by * rowBytes + bx * 16, rgb, 12, codec == Codec::eBC6S);
				for (u32 y = 0; y < 4 && by * 4 + y < height; ++y)
				{
					for (u32 x = 0; x < 4 && bx * 4 + x < width; ++x)
					{
						const f32* p = &rgb[(y * 4 + x) * 3];
						row(by * 4 + y)[bx * 4 + x] = {p[0], p[1], p[2]};
					}
				}
			}
		}
		return true;
	}

	cr::Array<u8> rgba;
	if (!DecodeRgba8(inReader, inS, inFace, rgba, outError))
	{
		return false;
	}
	for (usize i = 0; i < usize(width) * height; ++i)
	{
		for (i32 k = 0; k < 3; ++k)
		{
			const f32 c = rgba[i * 4 + k] / 255.0f; // sRGB -> linear
			outTexels[i][k] = c <= 0.04045f ? c / 12.92f : cr::Pow((c + 0.055f) / 1.055f, 2.4f);
		}
	}
	return true;
}

// --- DDS ---
constexpr u32 FourCc(const char (&inS)[5])
{
	return u32(inS[0]) | u32(inS[1]) << 8 | u32(inS[2]) << 16 | u32(inS[3]) << 24;
}

Layout DxgiLayout(u32 inFormat)
{
	switch (inFormat)
	{
	case 2: // R32G32B32A32_FLOAT
		return {Codec::eFLOAT, 16};
	case 10: // R16G16B16A16_FLOAT
		return {Codec::eHALF, 8};
	case 27:
	case 28:
	case 29:
		return Bytes(4, 0, 1, 2, 3); // R8G8B8A8
	case 87:
	case 90:
	case 91:
		return Bytes(4, 2, 1, 0, 3); // B8G8R8A8
	case 88:
	case 92:
	case 93:
		return Bytes(4, 2, 1, 0, -1); // B8G8R8X8
	case 48:
	case 49:
		return Bytes(2, 0, 1, -1, -1);
	case 60:
	case 61:
		return Bytes(1, 0, -1, -1, -1);
	case 70:
	case 71:
	case 72:
		return Block(Codec::eBC1);
	case 73:
	case 74:
	case 75:
		return Block(Codec::eBC2);
	case 76:
	case 77:
	case 78:
		return Block(Codec::eBC3);
	case 79:
	case 80:
		return Block(Codec::eBC4);
	case 82:
	case 83:
		return Block(Codec::eBC5);
	case 94:
	case 95:
		return Block(Codec::eBC6U);
	case 96:
		return Block(Codec::eBC6S);
	case 97:
	case 98:
	case 99:
		return Block(Codec::eBC7);
	default:
		return {};
	}
}

bool ParseDds(const Reader& inReader, Surfaces& outSurfaces, cr::String& outError)
{
	if (!inReader.Has(0, 128) || inReader.U32(4) != 124 || inReader.U32(76) != 32)
	{
		outError = "invalid DDS header";
		return false;
	}
	const u32 height = inReader.U32(12), width = inReader.U32(16);
	const u32 flags = inReader.U32(80), fourCc = inReader.U32(84), bits = inReader.U32(88);
	bool volume = (inReader.U32(112) & 0x200000u) != 0;
	u64 offset = 128;
	Layout layout;
	if (flags & 0x4u)
	{ // DDPF_FOURCC
		if (fourCc == FourCc("DX10"))
		{
			if (!inReader.Has(128, 20))
			{
				outError = "file is truncated";
				return false;
			}
			layout = DxgiLayout(inReader.U32(128));
			volume = volume || inReader.U32(132) == 4; // D3D10_RESOURCE_DIMENSION_TEXTURE3D
			offset = 148;
		}
		else if (fourCc == 113) // D3DFMT_A16B16G16R16F
		{
			layout = {Codec::eHALF, 8};
		}
		else if (fourCc == 116) // D3DFMT_A32B32G32R32F
		{
			layout = {Codec::eFLOAT, 16};
		}
		else if (fourCc == FourCc("DXT1"))
		{
			layout = Block(Codec::eBC1);
		}
		else if (fourCc == FourCc("DXT2") || fourCc == FourCc("DXT3"))
		{
			layout = Block(Codec::eBC2);
		}
		else if (fourCc == FourCc("DXT4") || fourCc == FourCc("DXT5"))
		{
			layout = Block(Codec::eBC3);
		}
		else if (fourCc == FourCc("ATI1") || fourCc == FourCc("BC4U"))
		{
			layout = Block(Codec::eBC4);
		}
		else if (fourCc == FourCc("ATI2") || fourCc == FourCc("BC5U"))
		{
			layout = Block(Codec::eBC5);
		}
	}
	else if ((flags & (0x40u | 0x20000u | 0x2u)) && bits >= 8 && bits <= 32 && bits % 8 == 0)
	{
		// RGB, luminance or alpha-only, described by bit masks.
		layout = {Codec::eMASKS,
		          bits / 8,
		          {inReader.U32(92), inReader.U32(96), inReader.U32(100), (flags & 0x3u) ? inReader.U32(104) : 0u},
		          (flags & 0x20000u) != 0};
	}
	if (volume)
	{
		outError = "volume textures are not supported";
		return false;
	}
	const u32 caps2 = inReader.U32(112);
	const bool dx10 = offset == 148;
	outSurfaces = {.Width = width, .Height = height, .PixelLayout = layout, .Offset = offset};
	outSurfaces.Cube = dx10 ? (inReader.U32(136) & 0x4u) != 0 && inReader.U32(140) == 1 : (caps2 & 0xFE00u) == 0xFE00u; // cube flag and all six faces
	if (outSurfaces.Cube && Check(outSurfaces, outError))
	{
		// Each face is followed by its own mip chain.
		const u32 mips = cr::Clamp(inReader.U32(28), 1u, 15u);
		for (u32 m = 0; m < mips; ++m)
		{
			outSurfaces.FaceStride += RowBytes(layout, cr::Max(width >> m, 1u), 1) * Rows(layout, cr::Max(height >> m, 1u));
		}
	}
	return true;
}

// --- KTX ---
// Value of `key` in a KTX key/value block (the same layout in both versions).
cr::StringView KtxValue(const Reader& inReader, u64 inOffset, u64 inLength, cr::StringView inKey)
{
	const u64 end = inOffset + inLength; // the caller has checked the range
	while (inOffset + 4 <= end)
	{
		const u32 size = inReader.U32(inOffset);
		inOffset += 4;
		if (size > end - inOffset)
		{
			break;
		}
		const cr::StringView entry(reinterpret_cast<const char*>(inReader.Data + inOffset), size);
		if (entry.size() > inKey.size() && entry.starts_with(inKey) && entry[inKey.size()] == '\0')
		{
			return entry.substr(inKey.size() + 1);
		}
		inOffset += (u64(size) + 3) / 4 * 4;
	}
	return {};
}

Layout GlLayout(u32 inType, u32 inFormat, u32 inInternalFormat)
{
	if (inType == 0)
	{ // compressed
		switch (inInternalFormat)
		{
		case 0x83F0:
		case 0x8C4C:
			return Block(Codec::eBC1_OPAQUE);
		case 0x83F1:
		case 0x8C4D:
			return Block(Codec::eBC1);
		case 0x83F2:
		case 0x8C4E:
			return Block(Codec::eBC2);
		case 0x83F3:
		case 0x8C4F:
			return Block(Codec::eBC3);
		case 0x8DBB:
			return Block(Codec::eBC4);
		case 0x8DBD:
			return Block(Codec::eBC5);
		case 0x8E8C:
		case 0x8E8D:
			return Block(Codec::eBC7);
		case 0x8E8E:
			return Block(Codec::eBC6S);
		case 0x8E8F:
			return Block(Codec::eBC6U);
		default:
			return {};
		}
	}
	if ((inType == 0x140B || inType == 0x1406) && (inFormat == 0x1907 || inFormat == 0x1908))
	{ // HALF_FLOAT / FLOAT, RGB / RGBA
		const u32 channels = inFormat == 0x1907 ? 3 : 4;
		return inType == 0x140B ? Layout{Codec::eHALF, channels * 2} : Layout{Codec::eFLOAT, channels * 4};
	}
	if (inType != 0x1401)
	{
		return {}; // GL_UNSIGNED_BYTE only
	}
	switch (inFormat)
	{
	case 0x1903:
		return Bytes(1, 0, -1, -1, -1); // RED
	case 0x8227:
		return Bytes(2, 0, 1, -1, -1); // RG
	case 0x1907:
		return Bytes(3, 0, 1, 2, -1); // RGB
	case 0x1908:
		return Bytes(4, 0, 1, 2, 3); // RGBA
	case 0x80E0:
		return Bytes(3, 2, 1, 0, -1); // BGR
	case 0x80E1:
		return Bytes(4, 2, 1, 0, 3); // BGRA
	case 0x1909:
		return Bytes(1, 0, -1, -1, -1, true); // LUMINANCE
	case 0x190A:
		return Bytes(2, 0, -1, -1, 1, true); // LUMINANCE_ALPHA
	default:
		return {};
	}
}

bool ParseKtx1(Reader& inReader, Surfaces& outSurfaces, cr::String& outError)
{
	if (!inReader.Has(0, 64))
	{
		outError = "file is truncated";
		return false;
	}
	inReader.Swap = inReader.U32(12) == 0x01020304u;
	if (inReader.U32(12) != 0x04030201u)
	{
		outError = "invalid KTX endianness field";
		return false;
	}
	const u32 width = inReader.U32(36), height = cr::Max(inReader.U32(40), 1u), depth = inReader.U32(44);
	const u32 keyValueBytes = inReader.U32(60);
	if (depth > 1)
	{
		outError = "volume textures are not supported";
		return false;
	}
	if (!inReader.Has(64, u64(keyValueBytes) + 4))
	{ // + imageSize of the first level
		outError = "file is truncated";
		return false;
	}
	const bool bottomUp = KtxValue(inReader, 64, keyValueBytes, "KTXorientation").find("T=u") != cr::StringView::npos;
	const Layout layout = GlLayout(inReader.U32(16), inReader.U32(24), inReader.U32(28));
	if (inReader.Swap && (layout.Encoding == Codec::eHALF || layout.Encoding == Codec::eFLOAT))
	{
		outError = "big endian float data is not supported";
		return false;
	}
	outSurfaces = {.Width = width,
	               .Height = height,
	               .PixelLayout = layout,
	               .RowAlignment = 4,
	               .BottomUp = bottomUp,
	               .Offset = 64 + u64(keyValueBytes) + 4,
	               .Cube = inReader.U32(52) == 6 && inReader.U32(48) == 0}; // faces, array elements
	return true;
}

Layout VkLayout(u32 inFormat)
{
	switch (inFormat)
	{
	case 97: // R16G16B16A16_SFLOAT
		return {Codec::eHALF, 8};
	case 109: // R32G32B32A32_SFLOAT
		return {Codec::eFLOAT, 16};
	case 9:
	case 15:
		return Bytes(1, 0, -1, -1, -1);
	case 16:
	case 22:
		return Bytes(2, 0, 1, -1, -1);
	case 23:
	case 29:
		return Bytes(3, 0, 1, 2, -1);
	case 30:
	case 36:
		return Bytes(3, 2, 1, 0, -1);
	case 37:
	case 43:
		return Bytes(4, 0, 1, 2, 3);
	case 44:
	case 50:
		return Bytes(4, 2, 1, 0, 3);
	case 131:
	case 132:
		return Block(Codec::eBC1_OPAQUE);
	case 133:
	case 134:
		return Block(Codec::eBC1);
	case 135:
	case 136:
		return Block(Codec::eBC2);
	case 137:
	case 138:
		return Block(Codec::eBC3);
	case 139:
		return Block(Codec::eBC4);
	case 141:
		return Block(Codec::eBC5);
	case 143:
		return Block(Codec::eBC6U);
	case 144:
		return Block(Codec::eBC6S);
	case 145:
	case 146:
		return Block(Codec::eBC7);
	default:
		return {};
	}
}

bool ParseKtx2(const Reader& inReader, Surfaces& outSurfaces, cr::String& outError)
{
	if (!inReader.Has(0, 80 + 24))
	{ // header + first level index entry
		outError = "file is truncated";
		return false;
	}
	const u32 format = inReader.U32(12), width = inReader.U32(20), height = cr::Max(inReader.U32(24), 1u), depth = inReader.U32(28);
	if (inReader.U32(44) != 0 || format == 0)
	{
		outError = "supercompressed and Basis Universal textures are not supported";
		return false;
	}
	if (depth > 1)
	{
		outError = "volume textures are not supported";
		return false;
	}
	const u32 kvOffset = inReader.U32(56), kvLength = inReader.U32(60);
	if (!inReader.Has(kvOffset, kvLength))
	{
		outError = "file is truncated";
		return false;
	}
	const cr::StringView orientation = KtxValue(inReader, kvOffset, kvLength, "KTXorientation");
	const bool bottomUp = orientation.size() > 1 && orientation[1] == 'u';
	outSurfaces = {.Width = width,
	               .Height = height,
	               .PixelLayout = VkLayout(format),
	               .BottomUp = bottomUp,
	               .Offset = inReader.U64(80),
	               .Cube = inReader.U32(36) == 6 && inReader.U32(32) == 0}; // faces, layers
	if (outSurfaces.Cube && Check(outSurfaces, outError))
	{ // faces are tightly packed
		outSurfaces.FaceStride = RowBytes(outSurfaces.PixelLayout, width, 1) * Rows(outSurfaces.PixelLayout, height);
	}
	return true;
}

bool StartsWith(const u8* inData, usize inSize, const void* inMagic, usize inLength)
{
	return inSize >= inLength && cr::MemCompare(inData, inMagic, inLength) == 0;
}

// Parses any of the containers; `in` may switch to big endian (KTX1).
bool Parse(Reader& inReader, Surfaces& outSurfaces, cr::String& outError)
{
	bool ok = false;
	if (StartsWith(inReader.Data, inReader.Size, "DDS ", 4))
	{
		ok = ParseDds(inReader, outSurfaces, outError);
	}
	else if (StartsWith(inReader.Data, inReader.Size, kKTX1_ID, 12))
	{
		ok = ParseKtx1(inReader, outSurfaces, outError);
	}
	else if (StartsWith(inReader.Data, inReader.Size, kKTX2_ID, 12))
	{
		ok = ParseKtx2(inReader, outSurfaces, outError);
	}
	else
	{
		outError = "not a DDS or KTX file";
	}
	return ok && Check(outSurfaces, outError);
}

} // namespace

bool IsDdsOrKtx(const u8* inData, usize inSize)
{
	return StartsWith(inData, inSize, "DDS ", 4) || StartsWith(inData, inSize, kKTX1_ID, 12) || StartsWith(inData, inSize, kKTX2_ID, 12);
}

bool DecodeDdsOrKtx(const u8* inData, usize inSize, Image& outImage, cr::String& outError)
{
	Reader in{inData, inSize};
	Surfaces surfaces;
	if (!Parse(in, surfaces, outError))
	{
		return false;
	}
	if (surfaces.PixelLayout.Encoding == Codec::eHALF || surfaces.PixelLayout.Encoding == Codec::eFLOAT)
	{
		outError = "float formats are only supported for environment cube maps";
		return false;
	}
	cr::Array<u8> pixels;
	if (!DecodeRgba8(in, surfaces, 0, pixels, outError))
	{
		return false;
	}
	outImage.Width = i32(surfaces.Width);
	outImage.Height = i32(surfaces.Height);
	outImage.Pixels = cr::Move(pixels);
	return true;
}

bool DecodeDdsOrKtxCube(const u8* inData, usize inSize, Environment& outEnvironment, cr::String& outError)
{
	Reader in{inData, inSize};
	Surfaces surfaces;
	if (!Parse(in, surfaces, outError))
	{
		return false;
	}
	if (!surfaces.Cube || surfaces.Width != surfaces.Height || surfaces.Width > kMAX_CUBE_SIZE)
	{
		outError = "not a single cube map (arrays and partial cubes are not supported)";
		return false;
	}
	Environment result;
	result.Size = i32(surfaces.Width);
	const usize faceTexels = usize(result.Size) * result.Size;
	result.Texels.resize(faceTexels * 6);
	for (i32 face = 0; face < 6; ++face)
	{
		if (!DecodeRadiance(in, surfaces, face, &result.Texels[faceTexels * face], outError))
		{
			return false;
		}
	}
	outEnvironment = cr::Move(result);
	return true;
}

} // namespace cr
