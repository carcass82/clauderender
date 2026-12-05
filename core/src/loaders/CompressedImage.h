#pragma once

#include "cr/Image.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cr {

// True if the bytes start like a DDS, KTX1 or KTX2 file.
bool IsDdsOrKtx(const uint8_t* data, size_t size);

// Decodes the top mip of the first layer / face of a DDS, KTX1 or KTX2 file to RGBA8, top row first.
// Supports BC1-BC7 (unsigned BC4/BC5; BC6H clamped to 0..1) and 8-bit uncompressed formats.
// On failure returns false and sets `error`; `image` is left untouched.
bool DecodeDdsOrKtx(const uint8_t* data, size_t size, Image& image, std::string& error);

} // namespace cr
