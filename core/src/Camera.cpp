#include "cr/Camera.h"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>

#include <algorithm>
#include <cmath>

namespace cr {

glm::vec3 Camera::Forward() const
{
    float y = glm::radians(yaw), p = glm::radians(pitch);
    return glm::normalize(glm::vec3(std::cos(y) * std::cos(p), std::sin(p), std::sin(y) * std::cos(p)));
}

glm::vec3 Camera::Right() const
{
    return glm::normalize(glm::cross(Forward(), glm::vec3(0, 1, 0)));
}

glm::mat4 Camera::View() const
{
    return glm::lookAt(position, position + Forward(), glm::vec3(0, 1, 0));
}

glm::mat4 Camera::Projection() const
{
    return glm::perspective(glm::radians(fovY), aspect, nearPlane, farPlane);
}

void Camera::LookAt(const glm::vec3& target)
{
    glm::vec3 d = glm::normalize(target - position);
    pitch = glm::degrees(std::asin(std::clamp(d.y, -1.0f, 1.0f)));
    yaw = glm::degrees(std::atan2(d.z, d.x));
}

void Camera::RayBasis(glm::vec3& forward, glm::vec3& right, glm::vec3& up) const
{
    float tanHalf = std::tan(glm::radians(fovY) * 0.5f);
    forward = Forward();
    right = Right() * tanHalf * aspect;
    up = glm::cross(Right(), forward) * tanHalf;
}

glm::vec3 Camera::RayDirection(const glm::vec2& ndc) const
{
    glm::vec3 f, r, u;
    RayBasis(f, r, u);
    return glm::normalize(f + ndc.x * r + ndc.y * u);
}

void FlyCameraController::Update(Camera& camera, const InputState& input, float dt)
{
    if (input.IsDown(MouseButton::Right)) {
        camera.yaw += input.mouseDelta.x * lookSpeed;
        camera.pitch = std::clamp(camera.pitch - input.mouseDelta.y * lookSpeed, -89.0f, 89.0f);
    }

    glm::vec3 move(0.0f);
    if (input.IsDown(Key::W)) move += camera.Forward();
    if (input.IsDown(Key::S)) move -= camera.Forward();
    if (input.IsDown(Key::D)) move += camera.Right();
    if (input.IsDown(Key::A)) move -= camera.Right();
    if (input.IsDown(Key::E)) move.y += 1.0f;
    if (input.IsDown(Key::Q)) move.y -= 1.0f;
    if (glm::dot(move, move) > 0.0f) {
        float speed = moveSpeed * (input.IsDown(Key::LeftShift) ? 4.0f : 1.0f);
        camera.position += glm::normalize(move) * speed * dt;
    }
}

} // namespace cr
