#pragma once

#include "cr/Scene.h"

namespace cr
{

CR_API MeshData MakeCube(float size = 1.0f);
CR_API MeshData MakePlane(float size = 10.0f, float uvScale = 1.0f);
// Quad in the XY plane facing +Z, centered at the origin.
CR_API MeshData MakeQuad(float width = 1.0f, float height = 1.0f);
CR_API MeshData MakeSphere(float radius = 0.5f, int segments = 32, int rings = 16);

// A small scene used when no model is given: ground, boxes, spheres, a sun and two point lights.
CR_API Scene MakeDemoScene();

} // namespace cr
