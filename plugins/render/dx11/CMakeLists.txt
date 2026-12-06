cr_add_plugin(render_dx11
    SOURCES Dx11Device.cpp
    LIBS cr_hlsl d3d11 dxgi d3dcompiler dxguid)
