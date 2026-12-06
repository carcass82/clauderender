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

int g_failures = 0;

bool CompileHlsl(const std::string& hlsl, ShaderStage stage, const std::string& name, int model)
{
	Microsoft::WRL::ComPtr<ID3DBlob> code, errors;
	const bool vertex = stage == ShaderStage::Vertex;
	const char* target = model == 51 ? (vertex ? "vs_5_1" : "ps_5_1")
	                                 : (vertex ? "vs_5_0" : "ps_5_0");
	const HRESULT hr = D3DCompile(hlsl.data(),
	                              hlsl.size(),
	                              name.c_str(),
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
		            name.c_str(),
		            errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no message");
		return false;
	}
	return true;
}

void Test(const fs::path& file, ShaderStage stage)
{
	const std::string source = cr::LoadShaderSource(file.string(),
	                                                (fs::path(CR_SHADER_DIR) / "glsl").string());
	for (int model : {50, 51})
	{
		for (bool flip : {false, true})
		{
			if (flip && stage != ShaderStage::Vertex)
			{
				continue;
			}
			std::string hlsl;
			const std::string name = file.filename().string() + (flip ? " (flipY)" : "") + " sm"
			                         + std::to_string(model);
			if (source.empty()
			    || !TranslateGlslToHlsl(source,
			                            stage,
			                            name,
			                            {.shaderModel = model, .flipY = flip},
			                            hlsl)
			    || !CompileHlsl(hlsl, stage, name, model))
			{
				++g_failures;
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
			Test(entry.path(), ext == ".vert" ? ShaderStage::Vertex : ShaderStage::Fragment);
			++count;
		}
	}
	std::printf("%d shaders, %d failures\n", count, g_failures);
	return g_failures == 0 && count > 0 ? 0 : 1;
}
