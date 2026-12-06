// Self-test of the DDS / KTX decoder on small in-memory files.
#include "Ibl.h"
#include "loaders/CompressedImage.h"

#include "cr/CubeMap.h"
#include "cr/EnvironmentSampling.h"
#include "cr/Types.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace
{

int failures = 0;
#define CHECK(x) \
	if (!(x)) \
	std::printf("line %d: %s\n", __LINE__, #x), ++failures

using Data = std::vector<u8>;

void Put(Data& inoutData, usize inOffset, u32 inV)
{
	if (inoutData.size() < inOffset + 4)
	{
		inoutData.resize(inOffset + 4);
	}
	for (int i = 0; i < 4; ++i)
	{
		inoutData[inOffset + i] = u8(inV >> (8 * i));
	}
}
void Append(Data& inoutData, std::initializer_list<u8> inBytes)
{
	inoutData.insert(inoutData.end(), inBytes);
}

Data Dds(u32 inWidth, u32 inHeight, const char* inFourCc, u32 inDxgi = 0)
{
	Data d(128, 0);
	std::memcpy(d.data(), "DDS ", 4);
	Put(d, 4, 124);
	Put(d, 12, inHeight);
	Put(d, 16, inWidth);
	Put(d, 76, 32);
	Put(d, 80, 4);
	std::memcpy(&d[84], inFourCc, 4);
	if (inDxgi)
	{
		d.resize(148, 0);
		Put(d, 128, inDxgi);
		Put(d, 132, 3);
	}
	return d;
}

// 1x2 RGB8: red above green in file order.
Data Ktx1(const char* inOrientation)
{
	Data d = {0xAB, 'K', 'T', 'X', ' ', '1', '1', 0xBB, '\r', '\n', 0x1A, '\n'};
	const u32 header[13] = {0x04030201, 0x1401, 1, 0x1907, 0x8051, 0x1907, 1, 2, 0, 0, 1, 1, 0};
	for (int i = 0; i < 13; ++i)
	{
		Put(d, 12 + i * 4, header[i]);
	}
	if (inOrientation)
	{
		std::string entry = std::string("KTXorientation") + '\0' + inOrientation + '\0';
		const usize start = d.size();
		Put(d, start, u32(entry.size()));
		d.insert(d.end(), entry.begin(), entry.end());
		while (d.size() % 4)
		{
			d.push_back(0);
		}
		Put(d, 60, u32(d.size() - start));
	}
	Put(d, d.size(), 8);
	Append(d, {255, 0, 0, 0, 0, 255, 0, 0}); // rows padded to 4 bytes
	return d;
}

Data Ktx2(u32 inFormat, u32 inWidth, u32 inHeight, std::initializer_list<u8> inPayload)
{
	Data d = {0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n'};
	d.resize(104, 0);
	Put(d, 12, inFormat);
	Put(d, 20, inWidth);
	Put(d, 24, inHeight);
	Put(d, 80, 104);
	Append(d, inPayload);
	return d;
}

bool Decode(const Data& inD, cr::Image& outImage)
{
	std::string error;
	outImage = {};
	return cr::DecodeDdsOrKtx(inD.data(), inD.size(), outImage, error);
}

bool Pixel(const cr::Image& inImage, int inX, int inY, int inR, int inG, int inB, int inA = 255)
{
	const u8* p = &inImage.Pixels[usize(inY * inImage.Width + inX) * 4];
	return p[0] == inR && p[1] == inG && p[2] == inB && p[3] == inA;
}

// 1x1 faces, face i holds red = 40 * i. DDS: each face has a second (1x1) mip that must be skipped.
Data DdsCube()
{
	Data d = Dds(1, 1, "DX10", 28); // R8G8B8A8
	Put(d, 28, 2);                  // mip count
	Put(d, 136, 4);                 // cube
	Put(d, 140, 1);                 // array size
	for (int f = 0; f < 6; ++f)
	{
		Append(d, {u8(40 * f), 0, 0, 255, 9, 9, 9, 9});
	}
	return d;
}

Data Ktx1Cube(u32 inArrayElements)
{
	Data d = {0xAB, 'K', 'T', 'X', ' ', '1', '1', 0xBB, '\r', '\n', 0x1A, '\n'};
	const u32 header[13] = {0x04030201, 0x1406, 4, 0x1908, 0x8814, 0x1908, 1, 1, 0, inArrayElements, 6, 1, 0};
	for (int i = 0; i < 13; ++i)
	{
		Put(d, 12 + i * 4, header[i]);
	}
	Put(d, d.size(), 16); // size of one face
	for (int f = 0; f < 6; ++f)
	{
		const float texel[4] = {float(f) * 2.0f, 0.5f, 100.0f, 1.0f};
		d.resize(d.size() + 16);
		std::memcpy(&d[d.size() - 16], texel, 16);
	}
	return d;
}

bool DecodeCube(const Data& inD, cr::Environment& outEnv)
{
	std::string error;
	outEnv = {};
	return cr::DecodeDdsOrKtxCube(inD.data(), inD.size(), outEnv, error);
}

void TestCubes()
{
	cr::Environment env;
	CHECK(DecodeCube(DdsCube(), env) && env.IsValid() && env.Texels[0].r == 0.0f);
	// sRGB 200 -> linear 0.5776
	CHECK(env.IsValid() && env.Texels[5].r > 0.577f && env.Texels[5].r < 0.579f);
	CHECK(DecodeCube(Ktx1Cube(0), env) && env.Texels[5] == glm::vec3(10.0f, 0.5f, 100.0f));
	CHECK(!DecodeCube(Ktx1Cube(3), env));                  // cube array
	CHECK(!DecodeCube(Ktx2(37, 1, 1, {1, 2, 3, 4}), env)); // not a cube
	for (const Data& file : {DdsCube(), Ktx1Cube(0)})
	{
		// The DDS mip after the last face is not needed.
		const usize needed = file[0] == 'D' ? file.size() - 4 : file.size();
		for (usize n = 0; n < needed; ++n)
		{
			CHECK(!DecodeCube(Data(file.begin(), file.begin() + n), env));
		}
	}
	// KTX2: faces tightly packed.
	Data ktx2 = Ktx2(37, 1, 1, {0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 0, 0, 255});
	ktx2[36] = 6;
	CHECK(DecodeCube(ktx2, env) && env.Texels[5].r == 1.0f && env.Texels[4].r == 0.0f);
	// Face selection and its inverse agree on every face.
	for (int face = 0; face < 6; ++face)
	{
		const cr::CubeCoord c = cr::CubeFromDirection(cr::CubeDirection(face, 0.25f, 0.8f));
		CHECK(c.Face == face && std::abs(c.S - 0.25f) < 1e-6f && std::abs(c.T - 0.8f) < 1e-6f);
	}
}

void TestEnvironmentSampling()
{
	cr::Environment env;
	env.Size = 5;
	env.Texels.assign(6 * 25, glm::vec3(0.0f));
	CHECK(cr::BuildEnvironmentCdf(env).empty()); // all black
	for (usize i = 0; i < env.Texels.size(); ++i)
	{
		env.Texels[i] = glm::vec3(i == 37 ? 500.0f : float(i % 7)); // zeros and one bright texel
	}
	const std::vector<float> cdf = cr::BuildEnvironmentCdf(env);
	CHECK(cdf.size() == 150 && cdf.back() == 1.0f);
	if (cdf.size() != 150)
	{
		return;
	}

	// The pdf integrates to 1 over the sphere.
	const int n = 600;
	double integral = 0.0;
	for (int y = 0; y < n; ++y)
	{
		for (int x = 0; x < 2 * n; ++x)
		{
			const double z = 1.0 - 2.0 * (y + 0.5) / n, phi = 3.14159265358979 * (x + 0.5) / n;
			const double r = std::sqrt(1.0 - z * z);
			integral += cr::EnvironmentPdf(cdf.data(),
			                               5,
			                               {float(r * std::cos(phi)), float(r * std::sin(phi)), float(z)});
		}
	}
	integral *= 4.0 * 3.14159265358979 / (2.0 * n * n);
	CHECK(std::abs(integral - 1.0) < 0.01);

	// Samples carry the pdf of their own direction (off the cell borders).
	for (int i = 0; i < 1000; ++i)
	{
		float pdf = 0.0f;
		const glm::vec3 d = cr::SampleEnvironment(cdf.data(),
		                                          5,
		                                          (i + 0.5f) / 1000.0f,
		                                          0.1f + 0.8f * float(i % 11) / 11.0f,
		                                          0.1f + 0.8f * float(i % 13) / 13.0f,
		                                          pdf);
		CHECK(pdf > 0.0f && std::abs(cr::EnvironmentPdf(cdf.data(), 5, d) - pdf) < 1e-3f * pdf);
	}
}

void TestLegacyFloatDds()
{
	Data d = Dds(1, 1, "DXT1");
	Put(d, 84, 116); // D3DFMT_A32B32G32R32F as the fourCC
	Put(d, 112, 0xFE00);
	for (int f = 0; f < 6; ++f)
	{
		const float texel[4] = {3.0f, float(f), 0.0f, 1.0f};
		d.resize(d.size() + 16);
		std::memcpy(&d[d.size() - 16], texel, 16);
	}
	cr::Environment env;
	CHECK(DecodeCube(d, env) && env.Texels[5] == glm::vec3(3.0f, 5.0f, 0.0f));
}

void TestIbl()
{
	cr::Environment env;
	env.Size = 5;
	env.Texels.assign(6 * 25, glm::vec3(1.0f));
	for (const auto& level : cr::BuildIbl(env).Prefiltered)
	{
		for (const glm::vec3& c : level)
		{
			CHECK(std::abs(c.x - 1.0f) < 1e-4f);
		}
	}

	// Radiance 1 + d.y: the cosine-weighted average around a normal N is 1 + 2/3 N.y.
	env.Size = 32;
	env.Texels.clear();
	for (int face = 0; face < 6; ++face)
	{
		for (int y = 0; y < 32; ++y)
		{
			for (int x = 0; x < 32; ++x)
			{
				env.Texels.emplace_back(1.0f
				                        + glm::normalize(cr::CubeDirection(face, (x + 0.5f) / 32, (y + 0.5f) / 32)).y);
			}
		}
	}
	const cr::Ibl ibl = cr::BuildIbl(env);
	const int size = cr::kIBL_SIZE >> (cr::kIBL_LEVELS - 1);
	for (int face = 0; face < 6; ++face)
	{
		const glm::vec3 n = glm::normalize(cr::CubeDirection(face, 0.5f / size, 0.5f / size));
		const float got = ibl.Prefiltered.back()[usize(face) * size * size].x;
		CHECK(std::abs(got - (1.0f + n.y * 2.0f / 3.0f)) < 0.02f);
	}

	// At normal incidence the lobe integrates to 1 for every exponent.
	for (int row = 0; row < cr::kIBL_TABLE_SIZE; ++row)
	{
		const float v = ibl.Table[usize(row + 1) * cr::kIBL_TABLE_SIZE - 1];
		CHECK(std::abs(v - 1.0f) < 0.01f);
	}
}

} // namespace

int main()
{
	cr::Image image;
	// BC1 block of solid red, cut to 3x2 by the image size.
	Data dds = Dds(3, 2, "DXT1");
	Append(dds, {0x00, 0xF8, 0x00, 0xF8, 0, 0, 0, 0});
	CHECK(Decode(dds, image) && image.Width == 3 && image.Height == 2 && Pixel(image, 2, 1, 255, 0, 0));

	// BC4 (DX10 header): both endpoints 200.
	Data bc4 = Dds(4, 4, "DX10", 80);
	Append(bc4, {200, 200, 0, 0, 0, 0, 0, 0});
	CHECK(Decode(bc4, image) && Pixel(image, 3, 3, 200, 0, 0));

	// BC5: flat normal, Z rebuilt.
	Data bc5 = Dds(4, 4, "ATI2");
	Append(bc5, {128, 128, 0, 0, 0, 0, 0, 0, 128, 128, 0, 0, 0, 0, 0, 0});
	CHECK(Decode(bc5, image) && Pixel(image, 0, 0, 128, 128, 255));

	// BC6H and BC7: all-zero blocks are valid input (reserved BC7 mode decodes to zero).
	for (u32 format : {95u, 98u})
	{
		Data block = Dds(4, 4, "DX10", format);
		block.resize(block.size() + 16, 0);
		CHECK(Decode(block, image) && image.Pixels.size() == 64);
	}

	// Uncompressed BGRA by bit masks.
	Data bgra = Dds(1, 1, "\0\0\0\0");
	Put(bgra, 80, 0x41);
	Put(bgra, 88, 32);
	Put(bgra, 92, 0x00ff0000);
	Put(bgra, 96, 0x0000ff00);
	Put(bgra, 100, 0x000000ff);
	Put(bgra, 104, 0xff000000);
	Append(bgra, {10, 20, 30, 40});
	CHECK(Decode(bgra, image) && Pixel(image, 0, 0, 30, 20, 10, 40));

	CHECK(Decode(Ktx1(nullptr), image) && Pixel(image, 0, 0, 255, 0, 0) && Pixel(image, 0, 1, 0, 255, 0));
	CHECK(Decode(Ktx1("S=r,T=u"), image) && Pixel(image, 0, 0, 0, 255, 0) && Pixel(image, 0, 1, 255, 0, 0));
	CHECK(Decode(Ktx2(37, 1, 1, {1, 2, 3, 4}), image) && Pixel(image, 0, 0, 1, 2, 3, 4));

	// Bad input: every truncation fails cleanly, as do huge sizes, offsets and unknown formats.
	for (const Data& file : {dds, bc4, Ktx1("S=r,T=u"), Ktx2(37, 1, 1, {1, 2, 3, 4})})
	{
		for (usize n = 0; n < file.size(); ++n)
		{
			const Data cut(file.begin(), file.begin() + n);
			CHECK(!Decode(cut, image));
		}
	}
	CHECK(!Decode(Dds(0xFFFFFFFF, 0xFFFFFFFF, "DXT1"), image));
	CHECK(!Decode(Dds(4, 4, "ABCD"), image));
	Data farOffset = Ktx2(37, 1, 1, {1, 2, 3, 4});
	Put(farOffset, 80, 0xFFFFFFF0);
	Put(farOffset, 84, 0xFFFFFFFF);
	CHECK(!Decode(farOffset, image));
	Data basis = Ktx2(0, 1, 1, {1, 2, 3, 4});
	CHECK(!Decode(basis, image));

	TestCubes();
	TestLegacyFloatDds();
	TestIbl();
	TestEnvironmentSampling();

	std::printf("%d failure(s)\n", failures);
	return failures ? 1 : 0;
}
