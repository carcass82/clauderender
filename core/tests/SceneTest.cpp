// Self-test of the JSON scene loader: the "material" of a "model" object.
#include "cr/Scene.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/String.h"

namespace
{

i32 failures = 0;
#define CHECK(x) \
	if (!(x)) \
	cr::Print("line %d: %s\n", __LINE__, #x), ++failures

i32 MaterialOf(const cr::Scene& inScene, usize inInstance, usize inSubMesh)
{
	return inScene.Meshes[usize(inScene.Instances[inInstance].MeshIndex)].SubMeshes[inSubMesh].MaterialIndex;
}

void TestModelMaterialOverride()
{
	cr::Scene scene;
	CHECK(cr::LoadScene(cr::String(CR_TEST_DATA_DIR) + "/override.json", scene));
	// Materials: default, copper, then the two of the first model; the second model's are dropped.
	CHECK(scene.Materials.size() == 4);
	CHECK(scene.Instances.size() == 2);
	CHECK(scene.Meshes.size() == 2);
	if (scene.Materials.size() != 4 || scene.Instances.size() != 2)
	{
		return;
	}
	CHECK(scene.Materials[2].Name == "red" && scene.Materials[3].Name == "blue");
	CHECK(MaterialOf(scene, 0, 0) == 2 && MaterialOf(scene, 0, 1) == 3);
	CHECK(scene.Materials[1].Name == "copper");
	CHECK(scene.Meshes[usize(scene.Instances[1].MeshIndex)].SubMeshes.size() == 2);
	CHECK(MaterialOf(scene, 1, 0) == 1 && MaterialOf(scene, 1, 1) == 1);
}

void TestUnknownOverrideMaterial()
{
	cr::Scene scene;
	CHECK(!cr::LoadScene(cr::String(CR_TEST_DATA_DIR) + "/override_unknown.json", scene));
	CHECK(scene.Meshes.empty()); // refused before the model is loaded
}

} // namespace

int main()
{
	TestModelMaterialOverride();
	TestUnknownOverrideMaterial();
	cr::Print("%d failure(s)\n", failures);
	return failures ? 1 : 0;
}
