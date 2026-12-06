// Self-test of the SPIR-V interpreter: small GLSL fragment shaders compiled like the real ones,
// run on one 2x2 quad and compared with values computed here. Run by ctest (cr_spirv_test).

#include "Spirv.h"
#include "GlslCompiler.h"

#include <glm/glm.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace
{

int g_failures = 0;

void Check(bool ok, const char* test, const std::string& detail)
{
	if (!ok)
	{
		++g_failures;
		std::printf("FAIL %s: %s\n", test, detail.c_str());
	}
}

bool Near(float a, float b)
{
	return std::abs(a - b) <= 1e-4f * std::max(1.0f, std::abs(b));
}

std::shared_ptr<sw::Program> Build(const char* body)
{
	std::string source = std::string("#version 450 core\n")
	                     + "layout(location = 0) in vec4 v;\n"
	                       "layout(location = 0) out vec4 o;\n"
	                     + body;
	std::vector<uint32_t> spirv = CompileGlsl(source, ShaderStage::Fragment, "test", nullptr, true);
	std::string error;
	auto program = spirv.empty() ? nullptr : sw::Program::Load(spirv, error);
	if (!program)
	{
		std::printf("load error: %s\n", error.c_str());
	}
	return program;
}

// Runs `program` with input v[lane] and returns the discard mask; outputs in out[lane].
uint32_t Run(const std::shared_ptr<sw::Program>& program,
             const glm::vec4 v[4],
             glm::vec4 out[4],
             const sw::Resources& resources = {})
{
	sw::Invocation inv(program);
	const sw::Interface& in = program->inputs.at(0);
	for (int l = 0; l < 4; ++l)
	{
		for (int s = 0; s < 4; ++s)
		{
			inv.At(in.memOffset + uint32_t(s), l).f = v[l][s];
		}
	}
	uint32_t discarded = inv.Run(resources, 0xF);
	const sw::Interface& o = program->outputs.at(0);
	for (int l = 0; l < 4; ++l)
	{
		for (int s = 0; s < 4; ++s)
		{
			out[l][s] = inv.At(o.memOffset + uint32_t(s), l).f;
		}
	}
	return discarded;
}

void TestDivergentLoop()
{
	auto p = Build(R"(
        void main() {
            int n = int(v.x);
            float sum = 0.0;
            for (int i = 0; i < 10; ++i) {
                if (i >= n) break;
                if (i == 2) continue;
                sum += float(i);
            }
            o = vec4(sum, n > 2 ? 1.0 : -1.0, 0.0, 1.0);
        })");
	if (!p)
	{
		return Check(false, "loop", "build");
	}
	glm::vec4 in[4] = {{0, 0, 0, 0}, {3, 0, 0, 0}, {5, 0, 0, 0}, {10, 0, 0, 0}}, out[4];
	Run(p, in, out);
	const float expected[4] = {0, 1, 8, 43};
	for (int l = 0; l < 4; ++l)
	{
		Check(Near(out[l].x, expected[l]),
		      "loop",
		      std::to_string(out[l].x) + " != " + std::to_string(expected[l]));
		Check(Near(out[l].y, in[l].x > 2 ? 1.0f : -1.0f), "loop select", std::to_string(out[l].y));
	}
}

void TestDiscardAndReturn()
{
	auto p = Build(R"(
        float F(float x) {
            if (x < 0.0) return -1.0;
            switch (int(x)) { case 1: return 10.0; case 2: return 20.0; default: break; }
            return x * 2.0;
        }
        void main() {
            if (v.y > 0.5) discard;
            o = vec4(F(v.x));
        })");
	if (!p)
	{
		return Check(false, "discard", "build");
	}
	glm::vec4 in[4] = {{-3, 0, 0, 0}, {1, 0, 0, 0}, {2, 1, 0, 0}, {7, 0, 0, 0}}, out[4];
	const uint32_t discarded = Run(p, in, out);
	Check(discarded == 4, "discard", "mask " + std::to_string(discarded));
	const float expected[4] = {-1, 10, 0, 14};
	for (int l : {0, 1, 3})
	{
		Check(Near(out[l].x, expected[l]), "function", std::to_string(out[l].x));
	}
}

void TestUniformsAndMatrices()
{
	auto p = Build(R"(
        struct Light { vec4 a; vec4 b; };
        layout(std140, binding = 0) uniform U { mat4 m; Light lights[4]; float scale; mat3 n; } u;
        void main() {
            vec4 t = u.m * v;
            vec3 r = mat3(u.m) * v.xyz + u.n * v.zyx;
            int i = int(v.w);
            o = vec4(t.x + r.y, u.lights[i].b.y * u.scale, dot(t, v), length(r));
        })");
	if (!p)
	{
		return Check(false, "uniforms", "build");
	}
	// std140: m at 0 (64 bytes), lights at 64 (4 x 32), scale at 192, n at 208 (3 columns x 16).
	std::vector<float> data(64, 0.0f);
	glm::mat4 m(1.0f);
	for (int c = 0; c < 4; ++c)
	{
		for (int r = 0; r < 4; ++r)
		{
			m[c][r] = float(c * 4 + r) * 0.25f - 1.0f;
		}
	}
	std::memcpy(data.data(), &m, 64);
	for (int i = 0; i < 4; ++i)
	{
		data[size_t(16 + i * 8 + 5)] = float(i + 1) * 10.0f; // lights[i].b.y
	}
	data[48] = 0.5f;
	glm::mat3 n(0.0f);
	for (int c = 0; c < 3; ++c)
	{
		for (int r = 0; r < 3; ++r)
		{
			n[c][r] = float(c - r) + 0.5f;
			data[size_t(52 + c * 4 + r)] = n[c][r];
		}
	}
	sw::Resources res;
	res.uniforms[0] = {reinterpret_cast<const uint8_t*>(data.data()), data.size() * 4};
	glm::vec4 in[4] = {{1, 2, 3, 0}, {-1, 0.5f, 2, 1}, {0, 0, 1, 2}, {4, -2, 1, 3}}, out[4];
	Run(p, in, out, res);
	for (int l = 0; l < 4; ++l)
	{
		const glm::vec4 t = m * in[l];
		const glm::vec3 r = glm::mat3(m) * glm::vec3(in[l])
		                    + n * glm::vec3(in[l].z, in[l].y, in[l].x);
		const glm::vec4 e(t.x + r.y,
		                  float(int(in[l].w) + 1) * 10.0f * 0.5f,
		                  glm::dot(t, in[l]),
		                  glm::length(r));
		for (int s = 0; s < 4; ++s)
		{
			Check(Near(out[l][s], e[s]),
			      "uniforms",
			      "lane " + std::to_string(l) + " comp " + std::to_string(s) + ": "
			          + std::to_string(out[l][s]) + " != " + std::to_string(e[s]));
		}
	}
}

void TestDerivatives()
{
	auto p = Build(R"(
        void main() { o = vec4(dFdx(v.x), dFdy(v.x), fwidth(v.x), 0.0); })");
	if (!p)
	{
		return Check(false, "derivatives", "build");
	}
	// v.x = 2x + 3y over the quad.
	glm::vec4 in[4] = {{0, 0, 0, 0}, {2, 0, 0, 0}, {3, 0, 0, 0}, {5, 0, 0, 0}}, out[4];
	Run(p, in, out);
	for (int l = 0; l < 4; ++l)
	{
		Check(Near(out[l].x, 2.0f), "dFdx", std::to_string(out[l].x));
		Check(Near(out[l].y, 3.0f), "dFdy", std::to_string(out[l].y));
		Check(Near(out[l].z, 5.0f), "fwidth", std::to_string(out[l].z));
	}
}

void TestCubeMap()
{
	auto p = Build(R"(
        layout(binding = 0) uniform samplerCube sky;
        void main() { o = textureLod(sky, v.xyz, 0.0); })");
	if (!p)
	{
		return Check(false, "cube", "build");
	}
	Check(!Build(R"(
        layout(binding = 0) uniform samplerCube sky;
        void main() { o = textureGrad(sky, v.xyz, vec3(0), vec3(0)); })"),
	      "cube",
	      "textureGrad must be rejected");
	sw::SwTexture texture;
	texture.Create(
		{.type = cr::TextureType::Cube, .format = cr::Format::RGBA32F, .width = 2, .height = 2});
	for (int face = 0; face < 6; ++face)
	{
		for (int i = 0; i < 4; ++i)
		{
			texture.Store(0, face, i % 2, i / 2, {float(face), 0.0f, 0.0f, 1.0f});
		}
	}
	const sw::SwSampler sampler;
	sw::Resources res;
	res.textures[0] = &texture;
	res.samplers[0] = &sampler;
	glm::vec4 in[4] = {{1, 0, 0, 0}, {0, -1, 0, 0}, {0, 0, 1, 0}, {1, 0, 1, 0}}, out[4];
	Run(p, in, out, res);
	// The last direction lies on the edge between +Z (4) and +X (0): seamless filtering averages them.
	const float expected[4] = {0.0f, 3.0f, 4.0f, 2.0f};
	for (int l = 0; l < 4; ++l)
	{
		Check(Near(out[l].x, expected[l]), "cube", std::to_string(out[l].x));
	}
}

} // namespace

int main()
{
	TestDivergentLoop();
	TestDiscardAndReturn();
	TestUniformsAndMatrices();
	TestDerivatives();
	TestCubeMap();
	std::printf(g_failures ? "%d check(s) failed\n" : "all SPIR-V interpreter checks passed\n",
	            g_failures);
	return g_failures ? 1 : 0;
}
