// Direct3D 12 ray tracing (DXR) path tracer render kernel. Like `pt`, `cuda` and `vkpt` it does not
// rasterize: it provides its own IRenderer (Dx12PathTracer) and presents through
// IWindow::PresentPixels(), so it needs no swap chain or window handle.

#include "Dx12PathTracer.h"

#include <cr/Plugin.h>

#include <dxgi1_6.h>

#include <string>

namespace
{

using namespace cr;
using Microsoft::WRL::ComPtr;

std::string Narrow(const wchar_t* text)
{
	const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
	std::string out(size > 1 ? size_t(size) - 1 : 0, '\0');
	if (size > 1)
	{
		WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), size, nullptr, nullptr);
	}
	return out;
}

// Empty string if the adapter can run this kernel, otherwise the reason it cannot.
std::string CheckAdapter(IDXGIAdapter1* adapter)
{
	DXGI_ADAPTER_DESC1 desc{};
	adapter->GetDesc1(&desc);
	if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
	{
		return "software adapter";
	}
	ComPtr<ID3D12Device5> device;
	if (FAILED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))))
	{
		return "no Direct3D 12 (feature level 12_0)";
	}
	D3D12_FEATURE_DATA_D3D12_OPTIONS5 rt{};
	if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &rt, sizeof(rt)))
	    || rt.RaytracingTier < D3D12_RAYTRACING_TIER_1_0)
	{
		return "no DXR ray tracing";
	}
	D3D12_FEATURE_DATA_D3D12_OPTIONS1 options1{};
	if (FAILED(
			device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &options1, sizeof(options1)))
	    || !options1.Int64ShaderOps)
	{
		return "missing 64-bit shader integers";
	}
	D3D12_FEATURE_DATA_SHADER_MODEL model{D3D_SHADER_MODEL_6_3};
	if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model)))
	    || model.HighestShaderModel < D3D_SHADER_MODEL_6_3)
	{
		return "needs shader model 6.3";
	}
	return {};
}

class Dx12PtDevice final : public RendererOnlyDevice
{
public:
	~Dx12PtDevice() override { Shutdown(); }

	bool Init(IWindow& window, const DeviceOptions& options) override
	{
		if (!CreateDevice(options.debug, options.gpuIndex))
		{
			return false;
		}
		return RendererOnlyDevice::Init(window, options);
	}

	void Shutdown() override
	{
		if (m_infoQueue)
		{
			const UINT64 messages = m_infoQueue->GetNumStoredMessagesAllowedByRetrievalFilter();
			if (messages > 0)
			{
				LogWarning("Direct3D 12 debug layer: {} message(s) reported", messages);
			}
			m_infoQueue.Reset();
		}
		m_context = {};
	}

	std::unique_ptr<IRenderer> CreateRenderer() override
	{
		return std::make_unique<Dx12PathTracer>(m_context, *m_window, Framebuffer());
	}

private:
	// --gpu <n>, else the first suitable adapter in high-performance order.
	bool CreateDevice(bool debug, int gpuIndex)
	{
		if (debug)
		{
			ComPtr<ID3D12Debug> layer;
			if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&layer))))
			{
				layer->EnableDebugLayer();
			}
			else
			{
				LogWarning("Direct3D 12: the debug layer is not installed, running without it");
			}
		}
		ComPtr<IDXGIFactory6> factory;
		if (FAILED(CreateDXGIFactory2(debug ? DXGI_CREATE_FACTORY_DEBUG : 0, IID_PPV_ARGS(&factory)))
		    && FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))))
		{
			LogError("Direct3D 12: cannot create the DXGI factory");
			return false;
		}
		ComPtr<IDXGIAdapter1> chosen;
		for (UINT i = 0;; ++i)
		{
			ComPtr<IDXGIAdapter1> adapter;
			if (factory->EnumAdapterByGpuPreference(i,
			                                        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
			                                        IID_PPV_ARGS(&adapter))
			    == DXGI_ERROR_NOT_FOUND)
			{
				break;
			}
			DXGI_ADAPTER_DESC1 desc{};
			adapter->GetDesc1(&desc);
			const std::string problem = CheckAdapter(adapter.Get());
			LogInfo("Direct3D 12 GPU {}: {}{}",
			        i,
			        Narrow(desc.Description),
			        problem.empty() ? "" : " (unusable: " + problem + ")");
			if (gpuIndex >= 0 ? int(i) == gpuIndex : (problem.empty() && !chosen))
			{
				if (!problem.empty())
				{
					LogError("Direct3D 12: --gpu {} is not a usable GPU", gpuIndex);
					return false;
				}
				chosen = adapter;
			}
		}
		if (!chosen)
		{
			if (gpuIndex >= 0)
			{
				LogError("Direct3D 12: --gpu {} is out of range", gpuIndex);
			}
			else
			{
				LogError("Direct3D 12: no GPU with DXR ray tracing found");
			}
			return false;
		}
		if (FAILED(D3D12CreateDevice(chosen.Get(),
		                             D3D_FEATURE_LEVEL_12_0,
		                             IID_PPV_ARGS(&m_context.device))))
		{
			LogError("Direct3D 12: cannot create the device");
			return false;
		}
		D3D12_COMMAND_QUEUE_DESC queue{};
		queue.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		if (FAILED(m_context.device->CreateCommandQueue(&queue, IID_PPV_ARGS(&m_context.queue))))
		{
			LogError("Direct3D 12: cannot create the command queue");
			return false;
		}
		if (debug)
		{
			m_context.device.As(&m_infoQueue);
		}
		DXGI_ADAPTER_DESC1 desc{};
		chosen->GetDesc1(&desc);
		m_caps.apiName = "Direct3D 12 ray tracing path tracer";
		m_caps.deviceName = Narrow(desc.Description);
		LogInfo("Direct3D 12: using {}", m_caps.deviceName);
		return true;
	}

	Dx12PtContext m_context;
	ComPtr<ID3D12InfoQueue> m_infoQueue;
};

} // namespace

CR_DECLARE_PLUGIN(Render, "dx12pt", Dx12PtDevice)
