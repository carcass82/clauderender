#include "cr/Log.h"
#include "cr/Scene.h"
#include "cr/base/Algorithm.h"
#include "cr/base/FileSystem.h"
#include "cr/base/String.h"

namespace cr
{

// Implemented in loaders/*.cpp.
bool LoadJsonScene(const cr::String& inPath, Scene& outScene);
bool LoadObj(const cr::String& inPath, Scene& outScene);
bool LoadGltf(const cr::String& inPath, Scene& outScene);

bool LoadScene(const cr::String& inPath, Scene& outScene)
{
	cr::String ext = cr::Path(inPath).extension().string();
	cr::Transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char inC) { return char(cr::ToLower(inC)); });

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
		LogInfo("Loaded '{}': {} meshes, {} materials, {} images", inPath, outScene.Meshes.size(), outScene.Materials.size(), outScene.Images.size());
	}
	return ok;
}

} // namespace cr
