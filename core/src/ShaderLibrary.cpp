#include "cr/ShaderLibrary.h"
#include "cr/Log.h"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace cr
{

namespace
{

bool ReadFile(const fs::path& inPath, std::string& outContents)
{
	std::ifstream file(inPath, std::ios::binary);
	if (!file)
	{
		return false;
	}
	std::stringstream ss;
	ss << file.rdbuf();
	outContents = ss.str();
	return true;
}

std::string Expand(const fs::path& inPath, const fs::path& inLanguageDir, int inDepth)
{
	std::string text;
	if (inDepth > 16 || !ReadFile(inPath, text))
	{
		LogError("Shader: cannot read '{}'", inPath.string());
		return {};
	}
	std::istringstream in(text);
	std::string out, line;
	while (std::getline(in, line))
	{
		// Only the simple form is supported: #include "file"
		if (line.starts_with("#include"))
		{
			auto q0 = line.find('"'), q1 = line.rfind('"');
			if (q0 != std::string::npos && q1 > q0)
			{
				std::string name = line.substr(q0 + 1, q1 - q0 - 1);
				fs::path local = inPath.parent_path() / name;
				out += Expand(fs::exists(local) ? local : inLanguageDir / name, inLanguageDir, inDepth + 1);
				continue;
			}
		}
		out += line;
		out += '\n';
	}
	return out;
}

} // namespace

std::string LoadShaderSource(const std::string& inPath, const std::string& inLanguageDir)
{
	return Expand(inPath, inLanguageDir, 0);
}

ShaderHandle LoadShader(IRenderDevice& inDevice, const std::string& inName, const std::string& inDir)
{
	const std::string lang = inDevice.ShaderLanguage();
	const fs::path base = fs::path(inDir) / lang / inName;
	const fs::path frameworkLangDir = fs::path(CR_SHADER_DIR) / lang;

	auto load = [&](const char* inExt)
	{
		fs::path p = base;
		p += inExt;
		return fs::exists(p) ? LoadShaderSource(p.string(), frameworkLangDir.string()) : std::string();
	};

	ShaderDesc desc;
	desc.Vertex = load(".vert");
	desc.Fragment = load(".frag");
	desc.Compute = load(".comp");
	desc.DebugName = inName;
	if (desc.Compute.empty() && (desc.Vertex.empty() || desc.Fragment.empty()))
	{
		LogError("Shader '{}' not found in '{}'", inName, base.parent_path().string());
		return {};
	}
	return inDevice.CreateShader(desc);
}

} // namespace cr
