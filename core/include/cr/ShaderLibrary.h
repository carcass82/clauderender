#pragma once

#include "cr/RenderDevice.h"
#include "cr/base/String.h"

namespace cr
{

// Reads a shader file and expands `#include "file"` lines (relative to the file,
// then to the backend's shader folder).
CR_API cr::String LoadShaderSource(const cr::String& inPath, const cr::String& inLanguageDir);

// Creates a shader from "<dir>/<language>/<name>.vert/.frag/.comp" (whichever exist).
// `dir` defaults to the framework shader folder; apps can pass their own folder.
// Returns an invalid handle (and logs) on failure.
CR_API ShaderHandle LoadShader(IRenderDevice& inDevice, const cr::String& inName, const cr::String& inDir = CR_SHADER_DIR);

} // namespace cr
