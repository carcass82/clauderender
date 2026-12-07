#pragma once

#include "cr/Input.h"
#include "cr/base/MathTypes.h"

namespace cr
{

class CR_API Camera
{
public:
	cr::Float3 Position{0.0f, 2.0f, 6.0f};
	float Yaw = -90.0f;   // degrees, -90 looks down -Z
	float Pitch = -10.0f; // degrees
	float FovY = 60.0f;   // degrees
	float NearPlane = 0.05f;
	float FarPlane = 200.0f;
	float Aspect = 16.0f / 9.0f;

	cr::Float3 Forward() const;
	cr::Float3 Right() const;
	cr::Float4x4 View() const;
	cr::Float4x4 Projection() const;
	void LookAt(const cr::Float3& inTarget);
	// Vectors such that normalize(forward + ndc.x * right + ndc.y * up) is the world-space ray
	// through a point in normalized device coordinates ([-1,1], +y up). Same view as Projection() * View().
	void RayBasis(cr::Float3& outForward, cr::Float3& outRight, cr::Float3& outUp) const;
	cr::Float3 RayDirection(const cr::Float2& inNdc) const;
};

// WASD + QE to move, hold right mouse button to look around, Shift to go faster.
class CR_API FlyCameraController
{
public:
	float MoveSpeed = 4.0f;
	float LookSpeed = 0.15f; // degrees per pixel

	void Update(Camera& inoutCamera, const InputState& inInput, float inDt);
};

} // namespace cr
