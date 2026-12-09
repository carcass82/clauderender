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

// Writes linear float RGB (3 floats per pixel, top row first) as a PFM file (rows are stored bottom-up in the file).
CR_API bool SavePfm(const cr::String& inPath, const cr::Array<f32>& inRgb, i32 inWidth, i32 inHeight);

} // namespace cr
