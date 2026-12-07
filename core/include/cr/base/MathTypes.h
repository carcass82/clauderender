#pragma once

// Vector, matrix and quaternion types. One of the wrapper headers in cr/base: the only places that
// name glm or the STL, so that either can be replaced here.

#include <glm/ext/quaternion_float.hpp>
#include <glm/mat2x2.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace cr
{

using Float2 = glm::vec2;
using Float3 = glm::vec3;
using Float4 = glm::vec4;
using Int2 = glm::ivec2;
// Column-major, indexed as m[column][row].
using Float2x2 = glm::mat2;
using Float3x3 = glm::mat3;
using Float4x4 = glm::mat4;
using Quaternion = glm::quat;

} // namespace cr
