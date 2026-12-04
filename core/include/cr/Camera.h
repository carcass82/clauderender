#pragma once

#include "cr/Input.h"

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

namespace cr {

class CR_API Camera {
public:
    glm::vec3 position{0.0f, 2.0f, 6.0f};
    float yaw = -90.0f;     // degrees, -90 looks down -Z
    float pitch = -10.0f;   // degrees
    float fovY = 60.0f;     // degrees
    float nearPlane = 0.05f;
    float farPlane = 200.0f;
    float aspect = 16.0f / 9.0f;

    glm::vec3 Forward() const;
    glm::vec3 Right() const;
    glm::mat4 View() const;
    glm::mat4 Projection() const;
    void LookAt(const glm::vec3& target);
    // Vectors such that normalize(forward + ndc.x * right + ndc.y * up) is the world-space ray
    // through a point in normalized device coordinates ([-1,1], +y up). Same view as Projection() * View().
    void RayBasis(glm::vec3& forward, glm::vec3& right, glm::vec3& up) const;
    glm::vec3 RayDirection(const glm::vec2& ndc) const;
};

// WASD + QE to move, hold right mouse button to look around, Shift to go faster.
class CR_API FlyCameraController {
public:
    float moveSpeed = 4.0f;
    float lookSpeed = 0.15f;   // degrees per pixel

    void Update(Camera& camera, const InputState& input, float dt);
};

} // namespace cr
