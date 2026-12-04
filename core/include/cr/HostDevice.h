#pragma once

// CR_HD marks code compiled for both the CPU and CUDA GPUs (the path tracing integrator is
// shared by the `pt` and `cuda` kernels). Outside nvcc it expands to nothing.
#if defined(__CUDACC__)
    #define CR_HD __host__ __device__
#else
    #define CR_HD
#endif
