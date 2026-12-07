#include "cr/Image.h"

#include "cr/Log.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/FileSystem.h"
#include "cr/base/String.h"
#include "loaders/CompressedImage.h"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace cr
{

Image Image::Load(const cr::String& inPath)
{
	Image image;
	// DDS and KTX are recognised by content; everything else goes to stb.
	u8 magic[12] = {};
	if (IsDdsOrKtx(magic, cr::ReadFileHead(inPath, magic, sizeof(magic))))
	{
		cr::Array<u8> bytes;
		cr::ReadFile(inPath, bytes);
		cr::String error;
		if (!DecodeDdsOrKtx(bytes.data(), bytes.size(), image, error))
		{
			LogError("Failed to load image '{}': {}", inPath, error);
			return {};
		}
		image.Path = inPath;
		return image;
	}
	int channels = 0;
	stbi_uc* data = stbi_load(inPath.c_str(), &image.Width, &image.Height, &channels, 4);
	if (!data)
	{
		LogError("Failed to load image '{}': {}", inPath, stbi_failure_reason());
		return {};
	}
	image.Pixels.assign(data, data + usize(image.Width) * image.Height * 4);
	image.Path = inPath;
	stbi_image_free(data);
	return image;
}

Image Image::Solid(u8 inR, u8 inG, u8 inB, u8 inA)
{
	Image image;
	image.Width = image.Height = 1;
	image.Pixels = {inR, inG, inB, inA};
	return image;
}

bool Image::SavePng(const cr::String& inPath) const
{
	if (!IsValid() || !stbi_write_png(inPath.c_str(), Width, Height, 4, Pixels.data(), Width * 4))
	{
		LogError("Failed to write PNG '{}'", inPath);
		return false;
	}
	return true;
}

} // namespace cr
