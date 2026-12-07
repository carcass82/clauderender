#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/String.h"

namespace cr
{

// CPU image, always RGBA8 (4 bytes per pixel), top row first.
struct CR_API Image
{
	i32 Width = 0;
	i32 Height = 0;
	cr::Array<u8> Pixels;
	cr::String Path;

	bool IsValid() const { return Width > 0 && Height > 0; }

	static Image Load(const cr::String& inPath);
	static Image Solid(u8 inR, u8 inG, u8 inB, u8 inA = 255);
	bool SavePng(const cr::String& inPath) const;
};

} // namespace cr
