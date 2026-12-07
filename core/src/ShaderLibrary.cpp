#include "cr/ShaderLibrary.h"

#include "cr/Log.h"
#include "cr/base/FileSystem.h"
#include "cr/base/String.h"

namespace cr
{

namespace
{

cr::String Expand(const cr::Path& inPath, const cr::Path& inLanguageDir, i32 inDepth)
{
	cr::String text;
	if (inDepth > 16 || !cr::ReadFile(inPath, text))
	{
		LogError("Shader: cannot read '{}'", inPath.string());
		return {};
	}
	cr::String out;
	for (const cr::String& line : cr::SplitLines(text))
	{
		// Only the simple form is supported: #include "file"
		if (line.starts_with("#include"))
		{
			auto q0 = line.find('"'), q1 = line.rfind('"');
			if (q0 != cr::String::npos && q1 > q0)
			{
				cr::String name = line.substr(q0 + 1, q1 - q0 - 1);
				cr::Path local = inPath.parent_path() / name;
				out += Expand(cr::FileExists(local) ? local : inLanguageDir / name, inLanguageDir, inDepth + 1);
				continue;
			}
		}
		out += line;
		out += '\n';
	}
	return out;
}

} // namespace

cr::String LoadShaderSource(const cr::String& inPath, const cr::String& inLanguageDir)
{
	return Expand(inPath, inLanguageDir, 0);
}

ShaderHandle LoadShader(IRenderDevice& inDevice, const cr::String& inName, const cr::String& inDir)
{
	const cr::String lang = inDevice.ShaderLanguage();
	const cr::Path base = cr::Path(inDir) / lang / inName;
	const cr::Path frameworkLangDir = cr::Path(CR_SHADER_DIR) / lang;

	auto load = [&](const char* inExt)
	{
		cr::Path p = base;
		p += inExt;
		return cr::FileExists(p) ? LoadShaderSource(p.string(), frameworkLangDir.string()) : cr::String();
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
