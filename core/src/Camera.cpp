#include "cr/Camera.h"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>

#include <algorithm>
#include <cmath>

namespace cr
{

glm::vec3 Camera::Forward() const
{
	float y = glm::radians(Yaw), p = glm::radians(Pitch);
	return glm::normalize(glm::vec3(std::cos(y) * std::cos(p), std::sin(p), std::sin(y) * std::cos(p)));
}

glm::vec3 Camera::Right() const
{
	return glm::normalize(glm::cross(Forward(), glm::vec3(0, 1, 0)));
}

glm::mat4 Camera::View() const
{
	return glm::lookAt(Position, Position + Forward(), glm::vec3(0, 1, 0));
}

glm::mat4 Camera::Projection() const
{
	return glm::perspective(glm::radians(FovY), Aspect, NearPlane, FarPlane);
}

void Camera::LookAt(const glm::vec3& inTarget)
{
	glm::vec3 d = glm::normalize(inTarget - Position);
	Pitch = glm::degrees(std::asin(std::clamp(d.y, -1.0f, 1.0f)));
	Yaw = glm::degrees(std::atan2(d.z, d.x));
}

void Camera::RayBasis(glm::vec3& outForward, glm::vec3& outRight, glm::vec3& outUp) const
{
	float tanHalf = std::tan(glm::radians(FovY) * 0.5f);
	outForward = Forward();
	outRight = Right() * tanHalf * Aspect;
	outUp = glm::cross(Right(), outForward) * tanHalf;
}

glm::vec3 Camera::RayDirection(const glm::vec2& inNdc) const
{
	glm::vec3 f, r, u;
	RayBasis(f, r, u);
	return glm::normalize(f + inNdc.x * r + inNdc.y * u);
}

void FlyCameraController::Update(Camera& inoutCamera, const InputState& inInput, float inDt)
{
	if (inInput.IsDown(MouseButton::eRIGHT))
	{
		inoutCamera.Yaw += inInput.MouseDelta.x * LookSpeed;
		inoutCamera.Pitch = std::clamp(inoutCamera.Pitch - inInput.MouseDelta.y * LookSpeed, -89.0f, 89.0f);
	}

	glm::vec3 move(0.0f);
	if (inInput.IsDown(Key::eW))
	{
		move += inoutCamera.Forward();
	}
	if (inInput.IsDown(Key::eS))
	{
		move -= inoutCamera.Forward();
	}
	if (inInput.IsDown(Key::eD))
	{
		move += inoutCamera.Right();
	}
	if (inInput.IsDown(Key::eA))
	{
		move -= inoutCamera.Right();
	}
	if (inInput.IsDown(Key::eE))
	{
		move.y += 1.0f;
	}
	if (inInput.IsDown(Key::eQ))
	{
		move.y -= 1.0f;
	}
	if (glm::dot(move, move) > 0.0f)
	{
		float speed = MoveSpeed * (inInput.IsDown(Key::eLEFT_SHIFT) ? 4.0f : 1.0f);
		inoutCamera.Position += glm::normalize(move) * speed * inDt;
	}
}

} // namespace cr
