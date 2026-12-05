#pragma once

#include "cr/Platform.h"

#include <glm/vec3.hpp>

#include <string>
#include <vector>

namespace cr
{

// HDR sky / environment cube map in linear radiance. Faces +X, -X, +Y, -Y, +Z, -Z one after the
// other, each size x size with the top row first (layout and lookup: cr/CubeMap.h, CubeFromWorld()).
struct Environment
{
	int size = 0;
	std::vector<glm::vec3> texels;

	bool IsValid() const { return size > 0 && texels.size() == size_t(size) * size * 6; }
};

// Loads a DDS / KTX cube map, or an equirectangular image (.hdr, or anything stb reads) which is
// converted to a cube. Equirectangular convention: the image centre looks down -Z, +X is to its
// right, the top row is +Y. Returns false (with an error logged) on failure.
CR_API bool LoadEnvironment(const std::string& path, Environment& environment);

} // namespace cr
