#include "cr/Environment.h"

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

Environment FromEquirect(const float* rgb, int width, int height)
{
	Environment env;
	env.size = std::clamp(height / 2, 1, 2048);
	env.texels.resize(size_t(env.size) * env.size * 6);
	auto texel = [&](int x, int y)
	{
		x = (x % width + width) % width; // longitude wraps
		y = std::clamp(y, 0, height - 1);
		const float* p = &rgb[(size_t(y) * width + x) * 3];
		return glm::vec3(p[0], p[1], p[2]);
	};
	size_t i = 0;
	for (int face = 0; face < 6; ++face)
	{
		for (int y = 0; y < env.size; ++y)
		{
			for (int x = 0; x < env.size; ++x)
			{
				const glm::vec3 d = CubeFromWorld(glm::normalize(
					CubeDirection(face, (x + 0.5f) / env.size, (y + 0.5f) / env.size)));
				const float u = std::atan2(d.x, -d.z) / glm::two_pi<float>() + 0.5f;
				const float v = std::acos(std::clamp(d.y, -1.0f, 1.0f)) / glm::pi<float>();
				const float px = u * width - 0.5f, py = v * height - 0.5f;
				const int x0 = int(std::floor(px)), y0 = int(std::floor(py));
				const float tx = px - x0, ty = py - y0;
				env.texels[i++] = glm::mix(glm::mix(texel(x0, y0), texel(x0 + 1, y0), tx),
				                           glm::mix(texel(x0, y0 + 1), texel(x0 + 1, y0 + 1), tx),
				                           ty);
			}
		}
	}
	return env;
}

} // namespace

bool LoadEnvironment(const std::string& path, Environment& environment)
{
	std::ifstream file(path, std::ios::binary);
	if (!file)
	{
		LogError("Failed to open environment '{}'", path);
		return false;
	}
	const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(file),
	                                 std::istreambuf_iterator<char>()};
	Environment result;
	if (IsDdsOrKtx(bytes.data(), bytes.size()))
	{
		std::string error;
		if (!DecodeDdsOrKtxCube(bytes.data(), bytes.size(), result, error))
		{
			LogError("Failed to load environment '{}': {}", path, error);
			return false;
		}
	}
	else
	{
		int width = 0, height = 0, channels = 0;
		float* data = stbi_loadf(path.c_str(), &width, &height, &channels, 3);
		if (!data)
		{
			LogError("Failed to load environment '{}': {}", path, stbi_failure_reason());
			return false;
		}
		result = FromEquirect(data, width, height);
		stbi_image_free(data);
	}
	// Keep every kernel finite and inside the half float range of the raster cube texture.
	for (glm::vec3& c : result.texels)
	{
		for (int k = 0; k < 3; ++k)
		{
			c[k] = c[k] > 0.0f ? std::min(c[k], 65504.0f) : 0.0f; // NaN fails the test: 0
		}
	}
	LogInfo("Environment '{}': {}x{} cube", path, result.size, result.size);
	environment = std::move(result);
	return true;
}

} // namespace cr
