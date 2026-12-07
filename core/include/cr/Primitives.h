#pragma once

#include "cr/Scene.h"

namespace cr
{

CR_API MeshData MakeCube(f32 inSize = 1.0f);
CR_API MeshData MakePlane(f32 inSize = 10.0f, f32 inUvScale = 1.0f);
// Quad in the XY plane facing +Z, centered at the origin.
CR_API MeshData MakeQuad(f32 inWidth = 1.0f, f32 inHeight = 1.0f);
CR_API MeshData MakeSphere(f32 inRadius = 0.5f, i32 inSegments = 32, i32 inRings = 16);

// A small scene used when no model is given: ground, boxes, spheres, a sun and two point lights.
CR_API Scene MakeDemoScene();

} // namespace cr
