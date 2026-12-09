// Self-test of the material model in cr/Brdf.h and of its DFG table.
#include "Ibl.h"

#include "cr/Brdf.h"
#include "cr/PathTracing.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"
#include "cr/base/String.h"

namespace
{

i32 Failures = 0;

void Check(bool inOk, const char* inWhat, f32 inRoughness, f32 inNoV, f64 inGot, f64 inExpected)
{
	if (!inOk)
	{
		cr::Print("%s: roughness %g, N.V %g: got %g, expected %g\n", inWhat, f64(inRoughness), f64(inNoV), inGot, inExpected);
		++Failures;
	}
}

// Midpoint rule over the sphere (or its upper half), the normal along +Z: calls inF(direction, solid angle).
template<typename F>
void ForSphere(bool inUpperHalf, F&& inF)
{
	constexpr i32 kTHETA = 500;
	constexpr i32 kPHI = 800;
	const f32 dTheta = (inUpperHalf ? 0.5f : 1.0f) * cr::kPI / kTHETA;
	const f32 dPhi = cr::kTWO_PI / kPHI;
	for (i32 t = 0; t < kTHETA; ++t)
	{
		const f32 theta = (f32(t) + 0.5f) * dTheta;
		const f32 solidAngle = cr::Sin(theta) * dTheta * dPhi;
		for (i32 p = 0; p < kPHI; ++p)
		{
			const f32 phi = (f32(p) + 0.5f) * dPhi;
			inF(cr::Float3(cr::Sin(theta) * cr::Cos(phi), cr::Sin(theta) * cr::Sin(phi), cr::Cos(theta)), solidAngle);
		}
	}
}

// Stratified samples of the specular lobe: calls inF(reflected direction), the normal along +Z.
template<typename F>
void ForSamples(const cr::Float3& inV, f32 inAlpha, F&& inF)
{
	constexpr i32 kSIDE = 256;
	for (i32 y = 0; y < kSIDE; ++y)
	{
		for (i32 x = 0; x < kSIDE; ++x)
		{
			const cr::Float2 u((f32(x) + 0.5f) / kSIDE, (f32(y) + 0.5f) / kSIDE);
			const cr::Float3 h = cr::SampleGgxVisibleNormal(inV, inAlpha, u);
			inF(h * (2.0f * cr::Dot(inV, h)) - inV);
		}
	}
}

cr::Float3 ViewDirection(f32 inNoV)
{
	return {cr::Sqrt(1.0f - inNoV * inNoV), 0.0f, inNoV};
}

constexpr f32 kSAMPLES = 256.0f * 256.0f;
const cr::Float3 kNORMAL(0.0f, 0.0f, 1.0f);

void TestDistribution()
{
	for (const f32 roughness : {0.2f, 0.5f, 1.0f})
	{
		const f32 alpha = cr::RoughnessToAlpha(roughness);
		f64 projectedArea = 0.0;
		ForSphere(true, [&](const cr::Float3& inH, f32 inSolidAngle) { projectedArea += cr::GgxD(inH.z, alpha) * inH.z * inSolidAngle; });
		Check(cr::Abs(projectedArea - 1.0) < 0.002, "D normalisation", roughness, 1.0f, projectedArea, 1.0);
	}
}

// The pdf integrates to 1, the samples are distributed by it, and BrdfEval gives the same integral
// by sampling as by quadrature.
void TestSampling()
{
	for (const f32 roughness : {0.25f, 0.5f, 1.0f})
	{
		for (const f32 noV : {0.15f, 0.6f, 1.0f})
		{
			const f32 alpha = cr::RoughnessToAlpha(roughness);
			const cr::Float3 v = ViewDirection(noV);
			cr::Brdf metal; // no energy compensation, no diffuse
			metal.F0 = cr::Float3(1.0f);
			metal.F90 = 1.0f;
			metal.Alpha = alpha;

			auto pdfOf = [&](const cr::Float3& inL) { return cr::GgxReflectionPdf(noV, cr::Normalize(v + inL).z, alpha); };
			f64 total = 0.0, below = 0.0, x = 0.0, z = 0.0, quadrature = 0.0;
			ForSphere(false,
			          [&](const cr::Float3& inL, f32 inSolidAngle)
			          {
						  const f64 weight = f64(pdfOf(inL)) * inSolidAngle;
						  total += weight;
						  below += inL.z <= 0.0f ? weight : 0.0;
						  x += weight * inL.x;
						  z += weight * inL.z;
						  quadrature += f64(cr::BrdfEval(metal, kNORMAL, v, inL).x * cr::Max(inL.z, 0.0f)) * inSolidAngle;
					  });
			Check(cr::Abs(total - 1.0) < 0.005, "pdf integral", roughness, noV, total, 1.0);

			f64 sampledBelow = 0.0, sampledX = 0.0, sampledZ = 0.0, sampled = 0.0;
			ForSamples(v,
			           alpha,
			           [&](const cr::Float3& inL)
			           {
						   sampledBelow += inL.z <= 0.0f ? 1.0 : 0.0;
						   sampledX += inL.x;
						   sampledZ += inL.z;
						   if (inL.z > 0.0f)
						   {
							   sampled += cr::BrdfEval(metal, kNORMAL, v, inL).x * inL.z / pdfOf(inL);
						   }
					   });
			Check(cr::Abs(sampledBelow / kSAMPLES - below) < 0.005, "share below the surface", roughness, noV, sampledBelow / kSAMPLES, below);
			Check(cr::Abs(sampledX / kSAMPLES - x) < 0.005, "mean sample x", roughness, noV, sampledX / kSAMPLES, x);
			Check(cr::Abs(sampledZ / kSAMPLES - z) < 0.005, "mean sample z", roughness, noV, sampledZ / kSAMPLES, z);
			Check(cr::Abs(sampled / kSAMPLES - quadrature) < 0.005, "albedo by sampling", roughness, noV, sampled / kSAMPLES, quadrature);
		}
	}
}

// With energy compensation a white metal reflects everything it receives.
void TestWhiteMetal(const cr::Array<cr::Float2>& inDfg)
{
	f64 worst = 0.0;
	for (const f32 roughness : {0.0f, 0.1f, 0.3f, 0.5f, 0.75f, 0.9f, 1.0f})
	{
		for (const f32 noV : {0.02f, 0.1f, 0.3f, 0.7f, 1.0f})
		{
			const cr::Brdf metal = cr::MakeBrdf(cr::Float3(1.0f), 1.0f, roughness, 0.5f, inDfg.data(), noV);
			const cr::Float3 v = ViewDirection(noV);
			f64 sum = 0.0;
			ForSamples(v,
			           metal.Alpha,
			           [&](const cr::Float3& inL)
			           {
						   if (inL.z > 0.0f)
						   {
							   const f32 pdf = cr::GgxReflectionPdf(noV, cr::Normalize(v + inL).z, metal.Alpha);
							   sum += cr::BrdfEval(metal, kNORMAL, v, inL).x * inL.z / pdf;
						   }
					   });
			worst = cr::Max(worst, cr::Abs(sum / kSAMPLES - 1.0));
			Check(cr::Abs(sum / kSAMPLES - 1.0) < 0.01, "white metal albedo", roughness, noV, sum / kSAMPLES, 1.0);
		}
	}
	cr::Print("white metal: largest error %g\n", worst);
}

void TestParameters(const cr::Array<cr::Float2>& inDfg)
{
	// reflectance 0.5 is 4% for a non-metal; 0 leaves pure Lambert.
	const cr::Brdf plastic = cr::MakeBrdf(cr::Float3(0.5f), 0.0f, 0.5f, 0.5f, inDfg.data(), 0.5f);
	Check(cr::Abs(plastic.F0.x - 0.04f) < 1e-6f && plastic.F90 == 1.0f, "F0 of a non-metal", 0.5f, 0.5f, plastic.F0.x, 0.04);
	const cr::Brdf lambert = cr::MakeBrdf(cr::Float3(0.5f), 0.0f, 0.5f, 0.0f, inDfg.data(), 0.5f);
	const cr::Float3 f = cr::BrdfEval(lambert, kNORMAL, ViewDirection(0.5f), cr::Float3(-0.6f, 0.0f, 0.8f));
	Check(f == cr::Float3(0.5f * cr::kONE_OVER_PI), "Lambert", 0.5f, 0.5f, f.x, 0.5 * cr::kONE_OVER_PI);

	for (const cr::Float2& entry : inDfg)
	{
		if (!(entry.x >= 0.0f && entry.x <= entry.y && entry.y > 0.0f && entry.y <= 1.0001f))
		{
			Check(false, "DFG entry out of range", 0.0f, 0.0f, entry.y, 1.0);
			break;
		}
	}
}

// Rough glass: the weights of the sampled reflections and refractions average to the interface's albedo.
// That is below 1 (single scattering loses the paths that need a second microfacet bounce) but close for
// smooth surfaces, and never above it.
void TestRoughDielectric()
{
	cr::PtMaterial glass;
	glass.Ior = 1.5f;
	constexpr i32 kSIDE = 128;
	for (const bool entering : {true, false})
	{
		for (const f32 roughness : {0.1f, 0.3f, 0.6f})
		{
			for (const f32 noV : {0.2f, 0.6f, 1.0f})
			{
				const f32 alpha = cr::RoughnessToAlpha(roughness);
				const cr::Float3 v = ViewDirection(noV);
				f64 sum = 0.0, refractedShare = 0.0;
				for (i32 y = 0; y < kSIDE; ++y)
				{
					for (i32 x = 0; x < kSIDE; ++x)
					{
						const cr::Float2 u2((f32(x) + 0.5f) / kSIDE, (f32(y) + 0.5f) / kSIDE);
						const f32 golden = f32(y * kSIDE + x) * 0.61803398875f;
						const f32 choice = golden - cr::Floor(golden);
						cr::Float3 wi;
						bool refracted = false;
						f32 weight = 0.0f;
						if (cr::PtSampleRoughDielectric(glass, entering, kNORMAL, kNORMAL, v, alpha, choice, u2, wi, refracted, weight))
						{
							sum += weight;
							refractedShare += refracted ? 1.0 : 0.0;
						}
					}
				}
				const f64 albedo = sum / f64(kSIDE * kSIDE);
				Check(albedo <= 1.001 && albedo > (roughness < 0.2f ? 0.93 : 0.65), entering ? "glass albedo (entering)" : "glass albedo (leaving)", roughness, noV, albedo, 1.0);
				Check(refractedShare > 0.0 || !entering, "glass refracts", roughness, noV, refractedShare, 1.0);
			}
		}
	}
}

} // namespace

int main()
{
	const cr::Array<cr::Float2> dfg = cr::BuildDfgTable();
	TestDistribution();
	TestSampling();
	TestWhiteMetal(dfg);
	TestParameters(dfg);
	TestRoughDielectric();
	cr::Print("%s\n", Failures == 0 ? "OK" : "FAILED");
	return Failures == 0 ? 0 : 1;
}
