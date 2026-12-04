#pragma once

#include "cr/Platform.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cr {

// CPU image, always RGBA8 (4 bytes per pixel), top row first.
struct CR_API Image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels;
    std::string path;

    bool IsValid() const { return width > 0 && height > 0; }

    static Image Load(const std::string& path);
    static Image Solid(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255);
    bool SavePng(const std::string& path) const;
};

} // namespace cr
