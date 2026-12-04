#include "cr/Image.h"
#include "cr/Log.h"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <cstring>

namespace cr {

Image Image::Load(const std::string& path)
{
    Image image;
    int channels = 0;
    stbi_uc* data = stbi_load(path.c_str(), &image.width, &image.height, &channels, 4);
    if (!data) {
        LogError("Failed to load image '{}': {}", path, stbi_failure_reason());
        return {};
    }
    image.pixels.assign(data, data + size_t(image.width) * image.height * 4);
    image.path = path;
    stbi_image_free(data);
    return image;
}

Image Image::Solid(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
    Image image;
    image.width = image.height = 1;
    image.pixels = {r, g, b, a};
    return image;
}

bool Image::SavePng(const std::string& path) const
{
    if (!IsValid() || !stbi_write_png(path.c_str(), width, height, 4, pixels.data(), width * 4)) {
        LogError("Failed to write PNG '{}'", path);
        return false;
    }
    return true;
}

} // namespace cr
