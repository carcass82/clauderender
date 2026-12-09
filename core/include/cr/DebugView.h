#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/String.h"

namespace cr
{

// A debug view replaces the lit image by one kind of surface data of the first visible surface, unlit, on every render kernel:
//   - the raw value is written to the back buffer: no exposure, tone map or gamma (a linear 0.8 reads as 204);
//   - the background is black (no sky, no clear colour);
//   - cut-out surfaces (not blended, opacity x texture alpha < 0.5) and fully transparent blended ones are looked through;
//     other blended surfaces and glass count as opaque and show their own data;
//   - the path tracers evaluate one primary ray through the pixel centre: no bounces, no noise.
// The values are those the shading code uses, textures included:
//   eBASE_COLOR        colour x texture (linear), glass: its tint
//   eNORMAL            world space shading normal after normal mapping, back faces flipped, x 0.5 + 0.5
//   eROUGHNESS         roughness x texture G, at least kMIN_ROUGHNESS, grey
//   eMETALLIC          metallic x texture B, grey
//   eAMBIENT_OCCLUSION occlusion x texture R, grey
//   eEMISSIVE          emissive x texture
//   eOPACITY           opacity x base colour texture alpha, grey
// The values are part of the shaders (shaders/glsl/forward.frag, pathtrace.rgen, shaders/hlsl/pathtrace.hlsl): keep them in step.
enum class DebugView : i32
{
	eNONE = 0, // normal rendering
	eBASE_COLOR,
	eNORMAL,
	eROUGHNESS,
	eMETALLIC,
	eAMBIENT_OCCLUSION,
	eEMISSIVE,
	eOPACITY,
	eCOUNT
};

// Display names in enum order ("None", "BaseColor", ...): the entries of a selector.
CR_API const cr::Array<cr::String>& DebugViewNames();

// By name, ignoring case, spaces, '-' and '_' ("basecolor", "ambient-occlusion", "ao"). False if unknown.
CR_API bool ParseDebugView(const cr::String& inName, DebugView& outView);

} // namespace cr
