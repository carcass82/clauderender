cr_add_plugin(render_cuda
    SOURCES CudaDevice.cpp CudaPathTracer.cpp CudaPathTracer.h ShadeKernel.cu ShadeKernel.h
    LIBS CUDA::cudart_static)
# No fused multiply-add and IEEE division/sqrt (nvcc's defaults otherwise), so the shared
# integrator computes what the CPU computes. Relaxed constexpr: std::min/max/clamp in device code.
target_compile_options(cr_render_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--expt-relaxed-constexpr>")
