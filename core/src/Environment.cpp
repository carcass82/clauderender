#include "cr/Environment.h"
#include "cr/Types.h"

#include "cr/CubeMap.h"
#include "cr/Log.h"
#include "loaders/CompressedImage.h"

#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>

#include <stb_image.h> // implementation in Image.cpp

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>

namespace cr
{

namespace
{

Environment FromEquirect(const float* inRgb, int inWidth, int inHeight)
{
	Environment env;
	env.Size = std::clamp(inHeight / 2, 1, 2048);
	env.Texels.resize(usize(env.Size) * env.Size * 6);
	auto texel = [&](int inX, int inY)
	{
		inX = (inX % inWidth + inWidth) % inWidth; // longitude wraps
		inY = std::clamp(inY, 0, inHeight - 1);
		const float* p = &inRgb[(usize(inY) * inWidth + inX) * 3];
		return glm::vec3(p[0], p[1], p[2]);
	};
	usize i = 0;
	for (int face = 0; face < 6; ++face)
	{
		for (int y = 0; y < env.Size; ++y)
		{
			for (int x = 0; x < env.Size; ++x)
			{
				const glm::vec3 d = CubeFromWorld(
					glm::normalize(CubeDirection(face, (x + 0.5f) / env.Size, (y + 0.5f) / env.Size)));
				const float u = std::atan2(d.x, -d.z) / glm::two_pi<float>() + 0.5f;
				const float v = std::acos(std::clamp(d.y, -1.0f, 1.0f)) / glm::pi<float>();
				const float px = u * inWidth - 0.5f, py = v * inHeight - 0.5f;
				const int x0 = int(std::floor(px)), y0 = int(std::floor(py));
				const float tx = px - x0, ty = py - y0;
				env.Texels[i++] = glm::mix(glm::mix(texel(x0, y0), texel(x0 + 1, y0), tx),
				                           glm::mix(texel(x0, y0 + 1), texel(x0 + 1, y0 + 1), tx),
				                           ty);
			}
		}
	}
	return env;
}

} // namespace

bool LoadEnvironment(const std::string& inPath, Environment& outEnvironment)
{
	std::ifstream file(inPath, std::ios::binary);
	if (!file)
	{
		LogError("Failed to open environment '{}'", inPath);
		return false;
	}
	const std::vector<u8> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
	Environment result;
	if (IsDdsOrKtx(bytes.data(), bytes.size()))
	{
		std::string error;
		if (!DecodeDdsOrKtxCube(bytes.data(), bytes.size(), result, error))
		{
			LogError("Failed to load environment '{}': {}", inPath, error);
			return false;
		}
	}
	else
	{
		int width = 0, height = 0, channels = 0;
		float* data = stbi_loadf(inPath.c_str(), &width, &height, &channels, 3);
		if (!data)
		{
			LogError("Failed to load environment '{}': {}", inPath, stbi_failure_reason());
			return false;
		}
		result = FromEquirect(data, width, height);
		stbi_image_free(data);
	}
	// Keep every kernel finite and inside the half float range of the raster cube texture.
	for (glm::vec3& c : result.Texels)
	{
		for (int k = 0; k < 3; ++k)
		{
			c[k] = c[k] > 0.0f ? std::min(c[k], 65504.0f) : 0.0f; // NaN fails the test: 0
		}
	}
	LogInfo("Environment '{}': {}x{} cube", inPath, result.Size, result.Size);
	outEnvironment = std::move(result);
	return true;
}

} // namespace cr
