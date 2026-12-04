#version 460
#extension GL_EXT_ray_tracing : require

layout(location = 0) rayPayloadInEXT int hitTriangle;

// Only the triangle: pathtrace.rgen recomputes t, u, v the way the CPU and CUDA kernels do.
void main() { hitTriangle = gl_PrimitiveID; }
