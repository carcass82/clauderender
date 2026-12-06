#pragma once

#include "cr/RenderDevice.h"

#include <string>

namespace cr
{

// Reads a shader file and expands `#include "file"` lines (relative to the file,
// then to the backend's shader folder).
CR_API std::string LoadShaderSource(const std::string& inPath, const std::string& inLanguageDir);

// Creates a shader from "<dir>/<language>/<name>.vert/.frag/.comp" (whichever exist).
// `dir` defaults to the framework shader folder; apps can pass their own folder.
// Returns an invalid handle (and logs) on failure.
CR_API ShaderHandle LoadShader(IRenderDevice& inDevice,
                               const std::string& inName,
                               const std::string& inDir = CR_SHADER_DIR);

} // namespace cr
