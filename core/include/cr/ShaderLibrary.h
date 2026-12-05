#pragma once

#include "cr/RenderDevice.h"

#include <string>

namespace cr
{

// Reads a shader file and expands `#include "file"` lines (relative to the file,
// then to the backend's shader folder).
CR_API std::string LoadShaderSource(const std::string& path, const std::string& languageDir);

// Creates a shader from "<dir>/<language>/<name>.vert/.frag/.comp" (whichever exist).
// `dir` defaults to the framework shader folder; apps can pass their own folder.
// Returns an invalid handle (and logs) on failure.
CR_API ShaderHandle LoadShader(IRenderDevice& device,
                               const std::string& name,
                               const std::string& dir = CR_SHADER_DIR);

} // namespace cr
