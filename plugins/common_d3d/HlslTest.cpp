// Self-test of the GLSL -> HLSL translation: every raster shader in shaders/glsl is translated
// (with and without the y flip) and the HLSL is compiled with FXC (shader models 5.0 and 5.1).
// Run by ctest (cr_hlsl_test).

#include "HlslTranslator.h"

#include <cr/ShaderLibrary.h>

#include <d3dcompiler.h>
#include <wrl/client.h>

#include <cstdio>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

namespace
{

int GFailures = 0;

bool CompileHlsl(const std::string& inHlsl, ShaderStage inStage, const std::string& inName, int inModel)
{
	Microsoft::WRL::ComPtr<ID3DBlob> code, errors;
	const bool vertex = inStage == ShaderStage::eVERTEX;
	const char* target = inModel == 51 ? (vertex ? "vs_5_1" : "ps_5_1") : (vertex ? "vs_5_0" : "ps_5_0");
	const HRESULT hr = D3DCompile(inHlsl.data(),
	                              inHlsl.size(),
	                              inName.c_str(),
	                              nullptr,
	                              nullptr,
	                              "main",
	                              target,
	                              D3DCOMPILE_ENABLE_STRICTNESS,
	                              0,
	                              &code,
	                              &errors);
	if (FAILED(hr))
	{
		std::printf("FAIL %s: D3DCompile: %s\n",
		            inName.c_str(),
		            errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no message");
		return false;
	}
	return true;
}

void Test(const fs::path& inFile, ShaderStage inStage)
{
	const std::string source = cr::LoadShaderSource(inFile.string(), (fs::path(CR_SHADER_DIR) / "glsl").string());
	for (int model : {50, 51})
	{
		for (bool flip : {false, true})
		{
			if (flip && inStage != ShaderStage::eVERTEX)
			{
				continue;
			}
			std::string hlsl;
			const std::string name = inFile.filename().string() + (flip ? " (flipY)" : "") + " sm"
			                         + std::to_string(model);
			if (source.empty()
			    || !TranslateGlslToHlsl(source, inStage, name, {.ShaderModel = model, .FlipY = flip}, hlsl)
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
	int count = 0;
	for (const auto& entry : fs::directory_iterator(fs::path(CR_SHADER_DIR) / "glsl"))
	{
		const std::string ext = entry.path().extension().string();
		if (ext == ".vert" || ext == ".frag")
		{
			Test(entry.path(), ext == ".vert" ? ShaderStage::eVERTEX : ShaderStage::eFRAGMENT);
			++count;
		}
	}
	std::printf("%d shaders, %d failures\n", count, GFailures);
	return GFailures == 0 && count > 0 ? 0 : 1;
}
