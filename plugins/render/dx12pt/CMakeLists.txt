cr_add_plugin(render_dx12pt
    SOURCES Dx12PtDevice.cpp Dx12PathTracer.cpp Dx12PathTracer.h
    LIBS d3d12 dxgi dxcompiler)

# DXC compiles pathtrace.hlsl at runtime; dxil.dll (next to it) signs the result. The plugin loader
# resolves dependencies from the plugin's own folder.
add_custom_command(TARGET cr_render_dx12pt POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CR_DXC_BIN_DIR}/dxcompiler.dll" "${CR_DXC_BIN_DIR}/dxil.dll"
        "${CR_PLUGIN_DIR}")
