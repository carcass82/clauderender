#pragma once

#include "cr/Input.h"

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

namespace cr
{

class CR_API Camera
{
public:
	glm::vec3 Position{0.0f, 2.0f, 6.0f};
	float Yaw = -90.0f;   // degrees, -90 looks down -Z
	float Pitch = -10.0f; // degrees
	float FovY = 60.0f;   // degrees
	float NearPlane = 0.05f;
	float FarPlane = 200.0f;
	float Aspect = 16.0f / 9.0f;

	glm::vec3 Forward() const;
	glm::vec3 Right() const;
	glm::mat4 View() const;
	glm::mat4 Projection() const;
	void LookAt(const glm::vec3& inTarget);
	// Vectors such that normalize(forward + ndc.x * right + ndc.y * up) is the world-space ray
	// through a point in normalized device coordinates ([-1,1], +y up). Same view as Projection() * View().
	void RayBasis(glm::vec3& outForward, glm::vec3& outRight, glm::vec3& outUp) const;
	glm::vec3 RayDirection(const glm::vec2& inNdc) const;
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
