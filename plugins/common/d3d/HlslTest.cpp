// Self-test of the GLSL -> HLSL translation: every raster shader in shaders/glsl is translated
// (with and without the y flip) and the HLSL is compiled with FXC (shader models 5.0 and 5.1).
// Run by ctest (cr_hlsl_test).

#include "HlslTranslator.h"

#include <cr/ShaderLibrary.h>
#include <cr/base/FileSystem.h>
#include <cr/base/String.h>

#include <d3dcompiler.h>
#include <wrl/client.h>

namespace
{

i32 GFailures = 0;

bool CompileHlsl(const cr::String& inHlsl, ShaderStage inStage, const cr::String& inName, i32 inModel)
{
	Microsoft::WRL::ComPtr<ID3DBlob> code, errors;
	const bool vertex = inStage == ShaderStage::eVERTEX;
	const char* target = inModel == 51 ? (vertex ? "vs_5_1" : "ps_5_1") : (vertex ? "vs_5_0" : "ps_5_0");
	const HRESULT hr
	    = D3DCompile(inHlsl.data(), inHlsl.size(), inName.c_str(), nullptr, nullptr, "main", target, D3DCOMPILE_ENABLE_STRICTNESS, 0, &code, &errors);
	if (FAILED(hr))
	{
		cr::Print("FAIL %s: D3DCompile: %s\n", inName.c_str(), errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no message");
		return false;
	}
	return true;
}

void Test(const cr::Path& inFile, ShaderStage inStage)
{
	const cr::String source = cr::LoadShaderSource(inFile.string(), (cr::Path(CR_SHADER_DIR) / "glsl").string());
	for (i32 model : {50, 51})
	{
		for (bool flip : {false, true})
		{
			if (flip && inStage != ShaderStage::eVERTEX)
			{
				continue;
			}
			cr::String hlsl;
			const cr::String name = inFile.filename().string() + (flip ? " (flipY)" : "") + " sm" + cr::ToString(model);
			if (source.empty() || !TranslateGlslToHlsl(source, inStage, name, {.ShaderModel = model, .FlipY = flip}, hlsl)
			    || !CompileHlsl(hlsl, inStage, name, model))
			{
				++GFailures;
			}
		}
	}
}

} // namespace

int main()
{
	i32 count = 0;
	for (const cr::Path& entry : cr::ListDirectory(cr::Path(CR_SHADER_DIR) / "glsl"))
	{
		const cr::String ext = entry.extension().string();
		if (ext == ".vert" || ext == ".frag")
		{
			Test(entry, ext == ".vert" ? ShaderStage::eVERTEX : ShaderStage::eFRAGMENT);
			++count;
		}
	}
	cr::Print("%d shaders, %d failures\n", count, GFailures);
	return GFailures == 0 && count > 0 ? 0 : 1;
}
