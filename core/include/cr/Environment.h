#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"
#include "cr/base/String.h"

namespace cr
{

// HDR sky / environment cube map in linear radiance. Faces +X, -X, +Y, -Y, +Z, -Z one after the
// other, each size x size with the top row first (layout and lookup: cr/CubeMap.h, CubeFromWorld()).
struct Environment
{
	int Size = 0;
	cr::Array<cr::Float3> Texels;

	bool IsValid() const { return Size > 0 && Texels.size() == usize(Size) * Size * 6; }
};

// Loads a DDS / KTX cube map, or an equirectangular image (.hdr, or anything stb reads) which is
// converted to a cube. Equirectangular convention: the image centre looks down -Z, +X is to its
// right, the top row is +Y. Returns false (with an error logged) on failure.
CR_API bool LoadEnvironment(const cr::String& inPath, Environment& outEnvironment);

} // namespace cr
