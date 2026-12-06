#pragma once

#include "cr/Scene.h"

namespace cr
{

CR_API MeshData MakeCube(float inSize = 1.0f);
CR_API MeshData MakePlane(float inSize = 10.0f, float inUvScale = 1.0f);
// Quad in the XY plane facing +Z, centered at the origin.
CR_API MeshData MakeQuad(float inWidth = 1.0f, float inHeight = 1.0f);
CR_API MeshData MakeSphere(float inRadius = 0.5f, int inSegments = 32, int inRings = 16);

// A small scene used when no model is given: ground, boxes, spheres, a sun and two point lights.
CR_API Scene MakeDemoScene();

} // namespace cr
