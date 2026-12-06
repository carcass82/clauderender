#include "cr/Log.h"
#include "cr/Scene.h"

#include <algorithm>
#include <cctype>
#include <filesystem>

namespace cr
{

// Implemented in loaders/*.cpp.
bool LoadJsonScene(const std::string& inPath, Scene& outScene);
bool LoadObj(const std::string& inPath, Scene& outScene);
bool LoadGltf(const std::string& inPath, Scene& outScene);

bool LoadScene(const std::string& inPath, Scene& outScene)
{
	std::string ext = std::filesystem::path(inPath).extension().string();
	std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char inC) { return char(std::tolower(inC)); });

	bool ok = false;
	if (ext == ".json")
	{
		ok = LoadJsonScene(inPath, outScene);
	}
	else if (ext == ".obj")
	{
		ok = LoadObj(inPath, outScene);
	}
	else if (ext == ".gltf" || ext == ".glb")
	{
		ok = LoadGltf(inPath, outScene);
	}
	else
	{
		LogError("Unsupported scene format '{}'", ext);
	}
	if (ok)
	{
		LogInfo("Loaded '{}': {} meshes, {} materials, {} images",
		        inPath,
		        outScene.Meshes.size(),
		        outScene.Materials.size(),
		        outScene.Images.size());
	}
	return ok;
}

} // namespace cr
