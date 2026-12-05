#include "cr/Log.h"
#include "cr/Scene.h"

#include <algorithm>
#include <cctype>
#include <filesystem>

namespace cr
{

// Implemented in loaders/*.cpp.
bool LoadJsonScene(const std::string& path, Scene& scene);
bool LoadObj(const std::string& path, Scene& scene);
bool LoadGltf(const std::string& path, Scene& scene);

bool LoadScene(const std::string& path, Scene& scene)
{
	std::string ext = std::filesystem::path(path).extension().string();
	std::transform(ext.begin(),
	               ext.end(),
	               ext.begin(),
	               [](unsigned char c) { return char(std::tolower(c)); });

	bool ok = false;
	if (ext == ".json")
	{
		ok = LoadJsonScene(path, scene);
	}
	else if (ext == ".obj")
	{
		ok = LoadObj(path, scene);
	}
	else if (ext == ".gltf" || ext == ".glb")
	{
		ok = LoadGltf(path, scene);
	}
	else
	{
		LogError("Unsupported scene format '{}'", ext);
	}
	if (ok)
	{
		LogInfo("Loaded '{}': {} meshes, {} materials, {} images",
		        path,
		        scene.meshes.size(),
		        scene.materials.size(),
		        scene.images.size());
	}
	return ok;
}

} // namespace cr
