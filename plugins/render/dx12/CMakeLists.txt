cr_add_plugin(render_dx12
    SOURCES Dx12Device.cpp
    LIBS cr_hlsl d3d12 dxgi d3dcompiler dxguid)
