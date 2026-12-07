#include "cr/Camera.h"

#include "cr/base/Math.h"
#include "cr/base/MathTransform.h"
#include "cr/base/MathTypes.h"

namespace cr
{

cr::Float3 Camera::Forward() const
{
	float y = cr::Radians(Yaw), p = cr::Radians(Pitch);
	return cr::Normalize(cr::Float3(cr::Cos(y) * cr::Cos(p), cr::Sin(p), cr::Sin(y) * cr::Cos(p)));
}

cr::Float3 Camera::Right() const
{
	return cr::Normalize(cr::Cross(Forward(), cr::Float3(0, 1, 0)));
}

cr::Float4x4 Camera::View() const
{
	return cr::LookAt(Position, Position + Forward(), cr::Float3(0, 1, 0));
}

cr::Float4x4 Camera::Projection() const
{
	return cr::Perspective(cr::Radians(FovY), Aspect, NearPlane, FarPlane);
}

void Camera::LookAt(const cr::Float3& inTarget)
{
	cr::Float3 d = cr::Normalize(inTarget - Position);
	Pitch = cr::Degrees(cr::Asin(cr::Clamp(d.y, -1.0f, 1.0f)));
	Yaw = cr::Degrees(cr::Atan2(d.z, d.x));
}

void Camera::RayBasis(cr::Float3& outForward, cr::Float3& outRight, cr::Float3& outUp) const
{
	float tanHalf = cr::Tan(cr::Radians(FovY) * 0.5f);
	outForward = Forward();
	outRight = Right() * tanHalf * Aspect;
	outUp = cr::Cross(Right(), outForward) * tanHalf;
}

cr::Float3 Camera::RayDirection(const cr::Float2& inNdc) const
{
	cr::Float3 f, r, u;
	RayBasis(f, r, u);
	return cr::Normalize(f + inNdc.x * r + inNdc.y * u);
}

void FlyCameraController::Update(Camera& inoutCamera, const InputState& inInput, float inDt)
{
	if (inInput.IsDown(MouseButton::eRIGHT))
	{
		inoutCamera.Yaw += inInput.MouseDelta.x * LookSpeed;
		inoutCamera.Pitch = cr::Clamp(inoutCamera.Pitch - inInput.MouseDelta.y * LookSpeed, -89.0f, 89.0f);
	}

	cr::Float3 move(0.0f);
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
	if (cr::Dot(move, move) > 0.0f)
	{
		float speed = MoveSpeed * (inInput.IsDown(Key::eLEFT_SHIFT) ? 4.0f : 1.0f);
		inoutCamera.Position += cr::Normalize(move) * speed * inDt;
	}
}

} // namespace cr
