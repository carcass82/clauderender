#include "cr/Environment.h"

#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/FileSystem.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

#include "cr/CubeMap.h"
#include "cr/Log.h"
#include "loaders/CompressedImage.h"

#include <stb_image.h> // implementation in Image.cpp

namespace cr
{

namespace
{

Environment FromEquirect(const float* inRgb, int inWidth, int inHeight)
{
	Environment env;
	env.Size = cr::Clamp(inHeight / 2, 1, 2048);
	env.Texels.resize(usize(env.Size) * env.Size * 6);
	auto texel = [&](int inX, int inY)
	{
		inX = (inX % inWidth + inWidth) % inWidth; // longitude wraps
		inY = cr::Clamp(inY, 0, inHeight - 1);
		const float* p = &inRgb[(usize(inY) * inWidth + inX) * 3];
		return cr::Float3(p[0], p[1], p[2]);
	};
	usize i = 0;
	for (int face = 0; face < 6; ++face)
	{
		for (int y = 0; y < env.Size; ++y)
		{
			for (int x = 0; x < env.Size; ++x)
			{
				const cr::Float3 d = CubeFromWorld(cr::Normalize(CubeDirection(face, (x + 0.5f) / env.Size, (y + 0.5f) / env.Size)));
				const float u = cr::Atan2(d.x, -d.z) / cr::kTWO_PI + 0.5f;
				const float v = cr::Acos(cr::Clamp(d.y, -1.0f, 1.0f)) / cr::kPI;
				const float px = u * inWidth - 0.5f, py = v * inHeight - 0.5f;
				const int x0 = int(cr::Floor(px)), y0 = int(cr::Floor(py));
				const float tx = px - x0, ty = py - y0;
				env.Texels[i++] = cr::Mix(cr::Mix(texel(x0, y0), texel(x0 + 1, y0), tx), cr::Mix(texel(x0, y0 + 1), texel(x0 + 1, y0 + 1), tx), ty);
			}
		}
	}
	return env;
}

} // namespace

bool LoadEnvironment(const cr::String& inPath, Environment& outEnvironment)
{
	cr::Array<u8> bytes;
	if (!cr::ReadFile(inPath, bytes))
	{
		LogError("Failed to open environment '{}'", inPath);
		return false;
	}
	Environment result;
	if (IsDdsOrKtx(bytes.data(), bytes.size()))
	{
		cr::String error;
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
	for (cr::Float3& c : result.Texels)
	{
		for (int k = 0; k < 3; ++k)
		{
			c[k] = c[k] > 0.0f ? cr::Min(c[k], 65504.0f) : 0.0f; // NaN fails the test: 0
		}
	}
	LogInfo("Environment '{}': {}x{} cube", inPath, result.Size, result.Size);
	outEnvironment = cr::Move(result);
	return true;
}

} // namespace cr
