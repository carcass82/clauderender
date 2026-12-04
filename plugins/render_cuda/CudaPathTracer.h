#pragma once

#include <cr/PtScene.h>
#include <cr/Renderer.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/Window.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <utility>
#include <vector>

// Logs failing CUDA calls with the expression text. Returns true on success.
#define CUDA_CHECK(expr) CudaCheck((expr), #expr)
bool CudaCheck(cudaError_t result, const char* expr);

// Device copy of a host array (freed on destruction or on the next Upload).
template <typename T>
class DeviceArray {
public:
    DeviceArray() = default;
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    DeviceArray(DeviceArray&& o) noexcept : m_data(std::exchange(o.m_data, nullptr)), m_count(std::exchange(o.m_count, 0)) {}
    ~DeviceArray() { Free(); }

    bool Allocate(size_t count)
    {
        Free();
        m_count = count;
        return count == 0 || CUDA_CHECK(cudaMalloc(&m_data, count * sizeof(T)));
    }
    bool Upload(const T* data, size_t count)
    {
        // Same size: reuse the allocation (cudaFree syncs the whole device).
        return (count == m_count || Allocate(count)) &&
               (count == 0 || CUDA_CHECK(cudaMemcpy(m_data, data, count * sizeof(T), cudaMemcpyHostToDevice)));
    }
    bool Upload(const std::vector<T>& v) { return Upload(v.data(), v.size()); }
    void Free()
    {
        if (m_data) cudaFree(m_data);
        m_data = nullptr;
        m_count = 0;
    }
    T* Data() const { return m_data; }
    size_t Count() const { return m_count; }

private:
    T* m_data = nullptr;
    size_t m_count = 0;
};

// GPU driver of the shared path tracing integrator (cr/PathTracing.h): same scene preparation
// (cr::PtScene), same per-pixel code, one CUDA thread per pixel. Progressive like the CPU `pt`.
class CudaPathTracer final : public cr::IRenderer {
public:
    CudaPathTracer(cr::IWindow& window, cr::CpuFramebuffer& framebuffer);

    bool Init() override { return true; }
    void SetScene(const cr::Scene& scene) override;
    void Render(const cr::Camera& camera) override;
    std::string Status() const override;

private:
    cr::IWindow& m_window;
    cr::CpuFramebuffer& m_framebuffer;

    cr::PtScene m_scene;   // host copy, uploaded below
    DeviceArray<cr::BvhNode> m_nodes;
    DeviceArray<cr::BvhTriangle> m_bvhTriangles;
    DeviceArray<cr::PtTriangle> m_triangles;
    DeviceArray<cr::PtMaterial> m_materials;
    DeviceArray<cr::Light> m_lights;   // re-uploaded every frame: lights may change
    std::vector<DeviceArray<uint8_t>> m_texels;
    DeviceArray<cr::PtTexture> m_textures;
    DeviceArray<float> m_srgbToLinear;
    cr::PtSceneView m_deviceView;
    bool m_sceneReady = false;

    cr::PtView m_view;
    DeviceArray<glm::vec3> m_accum;
    DeviceArray<uint32_t> m_pixels;
    uint32_t m_sampleCount = 0;
    double m_totalMs = 0.0;
};
