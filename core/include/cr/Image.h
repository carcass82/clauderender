#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cr
{

// CPU image, always RGBA8 (4 bytes per pixel), top row first.
struct CR_API Image
{
	int Width = 0;
	int Height = 0;
	std::vector<u8> Pixels;
	std::string Path;

	bool IsValid() const { return Width > 0 && Height > 0; }

	static Image Load(const std::string& inPath);
	static Image Solid(u8 inR, u8 inG, u8 inB, u8 inA = 255);
	bool SavePng(const std::string& inPath) const;
};

} // namespace cr
