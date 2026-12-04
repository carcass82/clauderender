#include "cr/ShaderLibrary.h"
#include "cr/Log.h"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace cr {

namespace {

bool ReadFile(const fs::path& path, std::string& out)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    std::stringstream ss;
    ss << file.rdbuf();
    out = ss.str();
    return true;
}

std::string Expand(const fs::path& path, const fs::path& languageDir, int depth)
{
    std::string text;
    if (depth > 16 || !ReadFile(path, text)) {
        LogError("Shader: cannot read '{}'", path.string());
        return {};
    }
    std::istringstream in(text);
    std::string out, line;
    while (std::getline(in, line)) {
        // Only the simple form is supported: #include "file"
        if (line.starts_with("#include")) {
            auto q0 = line.find('"'), q1 = line.rfind('"');
            if (q0 != std::string::npos && q1 > q0) {
                std::string name = line.substr(q0 + 1, q1 - q0 - 1);
                fs::path local = path.parent_path() / name;
                out += Expand(fs::exists(local) ? local : languageDir / name, languageDir, depth + 1);
                continue;
            }
        }
        out += line;
        out += '\n';
    }
    return out;
}

} // namespace

std::string LoadShaderSource(const std::string& path, const std::string& languageDir)
{
    return Expand(path, languageDir, 0);
}

ShaderHandle LoadShader(IRenderDevice& device, const std::string& name, const std::string& dir)
{
    const std::string lang = device.ShaderLanguage();
    const fs::path base = fs::path(dir) / lang / name;
    const fs::path frameworkLangDir = fs::path(CR_SHADER_DIR) / lang;

    auto load = [&](const char* ext) {
        fs::path p = base;
        p += ext;
        return fs::exists(p) ? LoadShaderSource(p.string(), frameworkLangDir.string()) : std::string();
    };

    ShaderDesc desc;
    desc.vertex = load(".vert");
    desc.fragment = load(".frag");
    desc.compute = load(".comp");
    desc.debugName = name;
    if (desc.compute.empty() && (desc.vertex.empty() || desc.fragment.empty())) {
        LogError("Shader '{}' not found in '{}'", name, base.parent_path().string());
        return {};
    }
    return device.CreateShader(desc);
}

} // namespace cr
