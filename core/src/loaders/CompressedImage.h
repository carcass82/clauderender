#pragma once

#include "cr/Environment.h"
#include "cr/Image.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cr
{

// True if the bytes start like a DDS, KTX1 or KTX2 file.
bool IsDdsOrKtx(const uint8_t* data, size_t size);

// Decodes the top mip of the first layer / face of a DDS, KTX1 or KTX2 file to RGBA8, top row first.
// Supports BC1-BC7 (unsigned BC4/BC5; BC6H clamped to 0..1) and 8-bit uncompressed formats.
// On failure returns false and sets `error`; `image` is left untouched.
bool DecodeDdsOrKtx(const uint8_t* data, size_t size, Image& image, std::string& error);

// Decodes mip 0 of the six faces of a DDS / KTX cube map to linear radiance. Also reads half and float
// RGBA, and keeps BC6H unclamped. 8-bit and BC1-BC5 / BC7 data is taken as sRGB. Cube arrays fail.
bool DecodeDdsOrKtxCube(const uint8_t* data,
                        size_t size,
                        Environment& environment,
                        std::string& error);

} // namespace cr
