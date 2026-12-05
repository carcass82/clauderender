// DDS, KTX1 and KTX2 readers. Files are untrusted: every read goes through Reader::Has().

#include "CompressedImage.h"

#define BCDEC_STATIC
#define BCDEC_IMPLEMENTATION
#include <bcdec.h>

#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string_view>
#include <vector>

namespace cr
{

namespace
{

constexpr uint32_t kMaxDimension = 16384;
constexpr uint32_t kMaxCubeSize = 4096;

constexpr uint8_t kKtx1Id[12] = {0xAB, 'K', 'T', 'X', ' ', '1', '1', 0xBB, '\r', '\n', 0x1A, '\n'};
constexpr uint8_t kKtx2Id[12] = {0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n'};

enum class Codec
{
	None,
	Bc1,
	Bc1Opaque,
	Bc2,
	Bc3,
	Bc4,
	Bc5,
	Bc6u,
	Bc6s,
	Bc7,
	Masks,
	Half, // RGB(A) half float
	Float // RGB(A) float
};

// How the texels are stored. For Codec::Masks: bytes per pixel and where each channel is.
struct Layout
{
	Codec codec = Codec::None;
	uint32_t bytes = 0;
	uint32_t mask[4] = {0, 0, 0, 0}; // r, g, b, a; no alpha mask = opaque
	bool grey = false;               // copy red to green and blue
};

// 8-bit channels in byte order; -1 = absent.
Layout Bytes(uint32_t count, int r, int g, int b, int a, bool grey = false)
{
	Layout layout{Codec::Masks, count, {}, grey};
	const int at[4] = {r, g, b, a};
	for (int i = 0; i < 4; ++i)
	{
		if (at[i] >= 0)
		{
			layout.mask[i] = 0xffu << (8 * at[i]);
		}
	}
	return layout;
}

Layout Block(Codec codec)
{
	return {codec};
}

struct Reader
{
	const uint8_t* data;
	size_t size;
	bool swap = false; // big-endian KTX1

	bool Has(uint64_t offset, uint64_t count) const
	{
		return offset <= size && count <= size - offset;
	}
	// The caller has checked the range.
	uint32_t U32(size_t offset) const
	{
		const uint8_t* p = data + offset;
		const uint32_t v = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16
		                   | uint32_t(p[3]) << 24;
		return swap ? (v >> 24) | ((v >> 8) & 0xff00u) | ((v << 8) & 0xff0000u) | (v << 24) : v;
	}
	uint64_t U64(size_t offset) const { return U32(offset) | uint64_t(U32(offset + 4)) << 32; }
};

uint8_t Channel(uint32_t pixel, uint32_t mask, uint8_t fallback)
{
	if (!mask)
	{
		return fallback;
	}
	uint32_t shift = 0;
	while (!((mask >> shift) & 1u))
	{
		++shift;
	}
	const uint32_t max = mask >> shift;
	return uint8_t((uint64_t((pixel & mask) >> shift) * 255 + max / 2) / max);
}

void DecodeBlock(Codec codec, const uint8_t* src, uint8_t (&rgba)[64])
{
	for (int i = 0; i < 16; ++i)
	{
		rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = 0;
		rgba[i * 4 + 3] = 255;
	}
	switch (codec)
	{
	case Codec::Bc1:
		bcdec_bc1(src, rgba, 16);
		break;
	case Codec::Bc1Opaque:
		bcdec_bc1(src, rgba, 16);
		for (int i = 0; i < 16; ++i)
		{
			rgba[i * 4 + 3] = 255;
		}
		break;
	case Codec::Bc2:
		bcdec_bc2(src, rgba, 16);
		break;
	case Codec::Bc3:
		bcdec_bc3(src, rgba, 16);
		break;
	case Codec::Bc7:
		bcdec_bc7(src, rgba, 16);
		break;
	case Codec::Bc4:
	{
		uint8_t r[16];
		bcdec_bc4(src, r, 4);
		for (int i = 0; i < 16; ++i)
		{
			rgba[i * 4] = r[i];
		}
		break;
	}
	case Codec::Bc5:
	{ // two-channel normal map: rebuild Z
		uint8_t rg[32];
		bcdec_bc5(src, rg, 8);
		for (int i = 0; i < 16; ++i)
		{
			const float x = rg[i * 2] / 127.5f - 1.0f, y = rg[i * 2 + 1] / 127.5f - 1.0f;
			const float z = std::sqrt(std::max(0.0f, 1.0f - x * x - y * y));
			rgba[i * 4] = rg[i * 2];
			rgba[i * 4 + 1] = rg[i * 2 + 1];
			rgba[i * 4 + 2] = uint8_t((z + 1.0f) * 127.5f + 0.5f);
		}
		break;
	}
	case Codec::Bc6u:
	case Codec::Bc6s:
	{
		float rgb[48];
		bcdec_bc6h_float(src, rgb, 12, codec == Codec::Bc6s);
		for (int i = 0; i < 48; ++i)
		{
			rgba[i / 3 * 4 + i % 3] = uint8_t(std::clamp(rgb[i], 0.0f, 1.0f) * 255.0f + 0.5f);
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
	uint32_t width = 0, height = 0;
	Layout layout;
	uint32_t rowAlignment = 1; // uncompressed rows (KTX1: 4)
	bool bottomUp = false;
	uint64_t offset = 0;     // face 0
	uint64_t faceStride = 0; // 0 = from the size of face 0 (4-byte aligned)
	bool cube = false;       // six faces, no array
};

bool IsBlocks(Codec codec)
{
	return codec != Codec::Masks && codec != Codec::Half && codec != Codec::Float;
}

uint32_t BlockBytes(Codec codec)
{
	return codec == Codec::Bc1 || codec == Codec::Bc1Opaque || codec == Codec::Bc4 ? 8 : 16;
}

uint64_t RowBytes(const Layout& layout, uint32_t width, uint32_t rowAlignment)
{
	return IsBlocks(layout.codec)
			   ? uint64_t((width + 3) / 4) * BlockBytes(layout.codec)
			   : (uint64_t(width) * layout.bytes + rowAlignment - 1) / rowAlignment * rowAlignment;
}

uint64_t Rows(const Layout& layout, uint32_t height)
{
	return IsBlocks(layout.codec) ? (height + 3) / 4 : height;
}

bool Check(const Surfaces& s, std::string& error)
{
	if (s.layout.codec == Codec::None)
	{
		error = "unsupported pixel format";
		return false;
	}
	if (s.width == 0 || s.height == 0 || s.width > kMaxDimension || s.height > kMaxDimension)
	{
		error = "invalid dimensions";
		return false;
	}
	return true;
}

// Points `src` at face `face`, after checking that the whole face is inside the file.
bool LocateFace(
	const Reader& in, const Surfaces& s, int face, const uint8_t*& src, std::string& error)
{
	const uint64_t bytes = RowBytes(s.layout, s.width, s.rowAlignment) * Rows(s.layout, s.height);
	const uint64_t stride = s.faceStride ? s.faceStride : (bytes + 3) / 4 * 4;
	const uint64_t offset = s.offset + stride * uint64_t(face);
	if (offset < s.offset || !in.Has(offset, bytes))
	{
		error = "file is truncated";
		return false;
	}
	src = in.data + offset;
	return true;
}

// Decodes face `face` to RGBA8, top row first.
bool DecodeRgba8(
	const Reader& in, const Surfaces& s, int face, std::vector<uint8_t>& pixels, std::string& error)
{
	const Layout& layout = s.layout;
	const uint32_t width = s.width, height = s.height;
	const bool blocks = IsBlocks(layout.codec);
	const uint32_t blockBytes = BlockBytes(layout.codec);
	const uint64_t rowBytes = RowBytes(layout, width, s.rowAlignment);
	const uint64_t rows = Rows(layout, height);
	const uint8_t* src = nullptr;
	if (!LocateFace(in, s, face, src, error))
	{
		return false;
	}
	const bool bottomUp = s.bottomUp;

	pixels.assign(size_t(width) * height * 4, 0);
	auto row = [&](uint32_t y)
	{ return &pixels[size_t(bottomUp ? height - 1 - y : y) * width * 4]; };
	if (blocks)
	{
		uint8_t block[64];
		for (uint32_t by = 0; by < rows; ++by)
		{
			for (uint32_t bx = 0; bx < (width + 3) / 4; ++bx)
			{
				DecodeBlock(layout.codec, src + by * rowBytes + bx * blockBytes, block);
				// Blocks at the right and bottom edges may be only partly inside the image.
				for (uint32_t y = 0; y < 4 && by * 4 + y < height; ++y)
				{
					std::memcpy(row(by * 4 + y) + bx * 16,
					            &block[y * 16],
					            std::min(4u, width - bx * 4) * 4);
				}
			}
		}
	}
	else
	{
		for (uint32_t y = 0; y < height; ++y)
		{
			for (uint32_t x = 0; x < width; ++x)
			{
				const uint8_t* p = src + y * rowBytes + size_t(x) * layout.bytes;
				uint32_t value = 0;
				for (uint32_t i = 0; i < layout.bytes; ++i)
				{
					value |= uint32_t(p[i]) << (8 * i);
				}
				uint8_t* out = row(y) + size_t(x) * 4;
				out[0] = Channel(value, layout.mask[0], 0);
				out[1] = layout.grey ? out[0] : Channel(value, layout.mask[1], 0);
				out[2] = layout.grey ? out[0] : Channel(value, layout.mask[2], 0);
				out[3] = Channel(value, layout.mask[3], 255);
			}
		}
	}
	return true;
}

// Decodes face `face` to linear radiance, top row first.
bool DecodeRadiance(const Reader& in, const Surfaces& s, int face, glm::vec3* out, std::string& error)
{
	const Codec codec = s.layout.codec;
	const uint32_t width = s.width, height = s.height;
	if (codec == Codec::Half || codec == Codec::Float || codec == Codec::Bc6u
	    || codec == Codec::Bc6s)
	{
		const uint64_t rowBytes = RowBytes(s.layout, width, s.rowAlignment);
		const uint64_t rows = Rows(s.layout, height);
		const uint8_t* src = nullptr;
		if (!LocateFace(in, s, face, src, error))
		{
			return false;
		}
		auto row = [&](uint32_t y)
		{ return out + size_t(s.bottomUp ? height - 1 - y : y) * width; };
		if (codec == Codec::Half || codec == Codec::Float)
		{
			// Little endian data, as the host.
			for (uint32_t y = 0; y < height; ++y)
			{
				for (uint32_t x = 0; x < width; ++x)
				{
					const uint8_t* p = src + y * rowBytes + size_t(x) * s.layout.bytes;
					for (int k = 0; k < 3; ++k)
					{
						if (codec == Codec::Half)
						{
							uint16_t h;
							std::memcpy(&h, p + 2 * k, 2);
							row(y)[x][k] = glm::unpackHalf1x16(h);
						}
						else
						{
							std::memcpy(&row(y)[x][k], p + 4 * k, 4);
						}
					}
				}
			}
			return true;
		}
		for (uint32_t by = 0; by < rows; ++by)
		{
			for (uint32_t bx = 0; bx < (width + 3) / 4; ++bx)
			{
				float rgb[48];
				bcdec_bc6h_float(src + by * rowBytes + bx * 16, rgb, 12, codec == Codec::Bc6s);
				for (uint32_t y = 0; y < 4 && by * 4 + y < height; ++y)
				{
					for (uint32_t x = 0; x < 4 && bx * 4 + x < width; ++x)
					{
						const float* p = &rgb[(y * 4 + x) * 3];
						row(by * 4 + y)[bx * 4 + x] = {p[0], p[1], p[2]};
					}
				}
			}
		}
		return true;
	}

	std::vector<uint8_t> rgba;
	if (!DecodeRgba8(in, s, face, rgba, error))
	{
		return false;
	}
	for (size_t i = 0; i < size_t(width) * height; ++i)
	{
		for (int k = 0; k < 3; ++k)
		{
			const float c = rgba[i * 4 + k] / 255.0f; // sRGB -> linear
			out[i][k] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
		}
	}
	return true;
}

// --- DDS ---
constexpr uint32_t FourCc(const char (&s)[5])
{
	return uint32_t(s[0]) | uint32_t(s[1]) << 8 | uint32_t(s[2]) << 16 | uint32_t(s[3]) << 24;
}

Layout DxgiLayout(uint32_t format)
{
	switch (format)
	{
	case 2: // R32G32B32A32_FLOAT
		return {Codec::Float, 16};
	case 10: // R16G16B16A16_FLOAT
		return {Codec::Half, 8};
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
		return Block(Codec::Bc1);
	case 73:
	case 74:
	case 75:
		return Block(Codec::Bc2);
	case 76:
	case 77:
	case 78:
		return Block(Codec::Bc3);
	case 79:
	case 80:
		return Block(Codec::Bc4);
	case 82:
	case 83:
		return Block(Codec::Bc5);
	case 94:
	case 95:
		return Block(Codec::Bc6u);
	case 96:
		return Block(Codec::Bc6s);
	case 97:
	case 98:
	case 99:
		return Block(Codec::Bc7);
	default:
		return {};
	}
}

bool ParseDds(const Reader& in, Surfaces& out, std::string& error)
{
	if (!in.Has(0, 128) || in.U32(4) != 124 || in.U32(76) != 32)
	{
		error = "invalid DDS header";
		return false;
	}
	const uint32_t height = in.U32(12), width = in.U32(16);
	const uint32_t flags = in.U32(80), fourCc = in.U32(84), bits = in.U32(88);
	bool volume = (in.U32(112) & 0x200000u) != 0;
	uint64_t offset = 128;
	Layout layout;
	if (flags & 0x4u)
	{ // DDPF_FOURCC
		if (fourCc == FourCc("DX10"))
		{
			if (!in.Has(128, 20))
			{
				error = "file is truncated";
				return false;
			}
			layout = DxgiLayout(in.U32(128));
			volume = volume || in.U32(132) == 4; // D3D10_RESOURCE_DIMENSION_TEXTURE3D
			offset = 148;
		}
		else if (fourCc == 113) // D3DFMT_A16B16G16R16F
		{
			layout = {Codec::Half, 8};
		}
		else if (fourCc == 116) // D3DFMT_A32B32G32R32F
		{
			layout = {Codec::Float, 16};
		}
		else if (fourCc == FourCc("DXT1"))
		{
			layout = Block(Codec::Bc1);
		}
		else if (fourCc == FourCc("DXT2") || fourCc == FourCc("DXT3"))
		{
			layout = Block(Codec::Bc2);
		}
		else if (fourCc == FourCc("DXT4") || fourCc == FourCc("DXT5"))
		{
			layout = Block(Codec::Bc3);
		}
		else if (fourCc == FourCc("ATI1") || fourCc == FourCc("BC4U"))
		{
			layout = Block(Codec::Bc4);
		}
		else if (fourCc == FourCc("ATI2") || fourCc == FourCc("BC5U"))
		{
			layout = Block(Codec::Bc5);
		}
	}
	else if ((flags & (0x40u | 0x20000u | 0x2u)) && bits >= 8 && bits <= 32 && bits % 8 == 0)
	{
		// RGB, luminance or alpha-only, described by bit masks.
		layout = {Codec::Masks,
		          bits / 8,
		          {in.U32(92), in.U32(96), in.U32(100), (flags & 0x3u) ? in.U32(104) : 0u},
		          (flags & 0x20000u) != 0};
	}
	if (volume)
	{
		error = "volume textures are not supported";
		return false;
	}
	const uint32_t caps2 = in.U32(112);
	const bool dx10 = offset == 148;
	out = {.width = width, .height = height, .layout = layout, .offset = offset};
	out.cube = dx10 ? (in.U32(136) & 0x4u) != 0 && in.U32(140) == 1
	                : (caps2 & 0xFE00u) == 0xFE00u; // cube flag and all six faces
	if (out.cube && Check(out, error))
	{
		// Each face is followed by its own mip chain.
		const uint32_t mips = std::clamp(in.U32(28), 1u, 15u);
		for (uint32_t m = 0; m < mips; ++m)
		{
			out.faceStride += RowBytes(layout, std::max(width >> m, 1u), 1)
			                  * Rows(layout, std::max(height >> m, 1u));
		}
	}
	return true;
}

// --- KTX ---
// Value of `key` in a KTX key/value block (the same layout in both versions).
std::string_view KtxValue(const Reader& in, uint64_t offset, uint64_t length, std::string_view key)
{
	const uint64_t end = offset + length; // the caller has checked the range
	while (offset + 4 <= end)
	{
		const uint32_t size = in.U32(offset);
		offset += 4;
		if (size > end - offset)
		{
			break;
		}
		const std::string_view entry(reinterpret_cast<const char*>(in.data + offset), size);
		if (entry.size() > key.size() && entry.starts_with(key) && entry[key.size()] == '\0')
		{
			return entry.substr(key.size() + 1);
		}
		offset += (uint64_t(size) + 3) / 4 * 4;
	}
	return {};
}

Layout GlLayout(uint32_t type, uint32_t format, uint32_t internalFormat)
{
	if (type == 0)
	{ // compressed
		switch (internalFormat)
		{
		case 0x83F0:
		case 0x8C4C:
			return Block(Codec::Bc1Opaque);
		case 0x83F1:
		case 0x8C4D:
			return Block(Codec::Bc1);
		case 0x83F2:
		case 0x8C4E:
			return Block(Codec::Bc2);
		case 0x83F3:
		case 0x8C4F:
			return Block(Codec::Bc3);
		case 0x8DBB:
			return Block(Codec::Bc4);
		case 0x8DBD:
			return Block(Codec::Bc5);
		case 0x8E8C:
		case 0x8E8D:
			return Block(Codec::Bc7);
		case 0x8E8E:
			return Block(Codec::Bc6s);
		case 0x8E8F:
			return Block(Codec::Bc6u);
		default:
			return {};
		}
	}
	if ((type == 0x140B || type == 0x1406) && (format == 0x1907 || format == 0x1908))
	{ // HALF_FLOAT / FLOAT, RGB / RGBA
		const uint32_t channels = format == 0x1907 ? 3 : 4;
		return type == 0x140B ? Layout{Codec::Half, channels * 2}
		                      : Layout{Codec::Float, channels * 4};
	}
	if (type != 0x1401)
	{
		return {}; // GL_UNSIGNED_BYTE only
	}
	switch (format)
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

bool ParseKtx1(Reader& in, Surfaces& out, std::string& error)
{
	if (!in.Has(0, 64))
	{
		error = "file is truncated";
		return false;
	}
	in.swap = in.U32(12) == 0x01020304u;
	if (in.U32(12) != 0x04030201u)
	{
		error = "invalid KTX endianness field";
		return false;
	}
	const uint32_t width = in.U32(36), height = std::max(in.U32(40), 1u), depth = in.U32(44);
	const uint32_t keyValueBytes = in.U32(60);
	if (depth > 1)
	{
		error = "volume textures are not supported";
		return false;
	}
	if (!in.Has(64, uint64_t(keyValueBytes) + 4))
	{ // + imageSize of the first level
		error = "file is truncated";
		return false;
	}
	const bool bottomUp = KtxValue(in, 64, keyValueBytes, "KTXorientation").find("T=u")
	                      != std::string_view::npos;
	const Layout layout = GlLayout(in.U32(16), in.U32(24), in.U32(28));
	if (in.swap && (layout.codec == Codec::Half || layout.codec == Codec::Float))
	{
		error = "big endian float data is not supported";
		return false;
	}
	out = {.width = width,
	       .height = height,
	       .layout = layout,
	       .rowAlignment = 4,
	       .bottomUp = bottomUp,
	       .offset = 64 + uint64_t(keyValueBytes) + 4,
	       .cube = in.U32(52) == 6 && in.U32(48) == 0}; // faces, array elements
	return true;
}

Layout VkLayout(uint32_t format)
{
	switch (format)
	{
	case 97: // R16G16B16A16_SFLOAT
		return {Codec::Half, 8};
	case 109: // R32G32B32A32_SFLOAT
		return {Codec::Float, 16};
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
		return Block(Codec::Bc1Opaque);
	case 133:
	case 134:
		return Block(Codec::Bc1);
	case 135:
	case 136:
		return Block(Codec::Bc2);
	case 137:
	case 138:
		return Block(Codec::Bc3);
	case 139:
		return Block(Codec::Bc4);
	case 141:
		return Block(Codec::Bc5);
	case 143:
		return Block(Codec::Bc6u);
	case 144:
		return Block(Codec::Bc6s);
	case 145:
	case 146:
		return Block(Codec::Bc7);
	default:
		return {};
	}
}

bool ParseKtx2(const Reader& in, Surfaces& out, std::string& error)
{
	if (!in.Has(0, 80 + 24))
	{ // header + first level index entry
		error = "file is truncated";
		return false;
	}
	const uint32_t format = in.U32(12), width = in.U32(20), height = std::max(in.U32(24), 1u),
				   depth = in.U32(28);
	if (in.U32(44) != 0 || format == 0)
	{
		error = "supercompressed and Basis Universal textures are not supported";
		return false;
	}
	if (depth > 1)
	{
		error = "volume textures are not supported";
		return false;
	}
	const uint32_t kvOffset = in.U32(56), kvLength = in.U32(60);
	if (!in.Has(kvOffset, kvLength))
	{
		error = "file is truncated";
		return false;
	}
	const std::string_view orientation = KtxValue(in, kvOffset, kvLength, "KTXorientation");
	const bool bottomUp = orientation.size() > 1 && orientation[1] == 'u';
	out = {.width = width,
	       .height = height,
	       .layout = VkLayout(format),
	       .bottomUp = bottomUp,
	       .offset = in.U64(80),
	       .cube = in.U32(36) == 6 && in.U32(32) == 0}; // faces, layers
	if (out.cube && Check(out, error))
	{ // faces are tightly packed
		out.faceStride = RowBytes(out.layout, width, 1) * Rows(out.layout, height);
	}
	return true;
}

bool StartsWith(const uint8_t* data, size_t size, const void* magic, size_t length)
{
	return size >= length && std::memcmp(data, magic, length) == 0;
}

// Parses any of the containers; `in` may switch to big endian (KTX1).
bool Parse(Reader& in, Surfaces& out, std::string& error)
{
	bool ok = false;
	if (StartsWith(in.data, in.size, "DDS ", 4))
	{
		ok = ParseDds(in, out, error);
	}
	else if (StartsWith(in.data, in.size, kKtx1Id, 12))
	{
		ok = ParseKtx1(in, out, error);
	}
	else if (StartsWith(in.data, in.size, kKtx2Id, 12))
	{
		ok = ParseKtx2(in, out, error);
	}
	else
	{
		error = "not a DDS or KTX file";
	}
	return ok && Check(out, error);
}

} // namespace

bool IsDdsOrKtx(const uint8_t* data, size_t size)
{
	return StartsWith(data, size, "DDS ", 4) || StartsWith(data, size, kKtx1Id, 12)
	       || StartsWith(data, size, kKtx2Id, 12);
}

bool DecodeDdsOrKtx(const uint8_t* data, size_t size, Image& image, std::string& error)
{
	Reader in{data, size};
	Surfaces surfaces;
	if (!Parse(in, surfaces, error))
	{
		return false;
	}
	if (surfaces.layout.codec == Codec::Half || surfaces.layout.codec == Codec::Float)
	{
		error = "float formats are only supported for environment cube maps";
		return false;
	}
	std::vector<uint8_t> pixels;
	if (!DecodeRgba8(in, surfaces, 0, pixels, error))
	{
		return false;
	}
	image.width = int(surfaces.width);
	image.height = int(surfaces.height);
	image.pixels = std::move(pixels);
	return true;
}

bool DecodeDdsOrKtxCube(const uint8_t* data,
                        size_t size,
                        Environment& environment,
                        std::string& error)
{
	Reader in{data, size};
	Surfaces surfaces;
	if (!Parse(in, surfaces, error))
	{
		return false;
	}
	if (!surfaces.cube || surfaces.width != surfaces.height || surfaces.width > kMaxCubeSize)
	{
		error = "not a single cube map (arrays and partial cubes are not supported)";
		return false;
	}
	Environment result;
	result.size = int(surfaces.width);
	const size_t faceTexels = size_t(result.size) * result.size;
	result.texels.resize(faceTexels * 6);
	for (int face = 0; face < 6; ++face)
	{
		if (!DecodeRadiance(in, surfaces, face, &result.texels[faceTexels * face], error))
		{
			return false;
		}
	}
	environment = std::move(result);
	return true;
}

} // namespace cr
