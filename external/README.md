# Vendored third-party code

Only the files needed by the build are copied, plus each project's license.
To update, replace the files with the ones from a newer tag and update the table.

| Library | Repository | Tag | Commit | Files |
|---|---|---|---|---|
| tinyobjloader | https://github.com/tinyobjloader/tinyobjloader | v2.0.0rc13 | 2945a967c5303b2c8c14174117c45f3302591150 | `tiny_obj_loader.h`, `LICENSE` |
| bcdec | https://github.com/iOrange/bcdec | v0.985 | 80859ed3b7afb1c527a2a99d70c61457bea72d0c | `bcdec.h`, `LICENSE` |
| tinygltf | https://github.com/syoyo/tinygltf | v2.9.7 | 488a70a3df62a4df1a736e9e56fb8836580c4888 | `tiny_gltf.h`, `LICENSE` |
| volk | https://github.com/zeux/volk | vulkan-sdk-1.4.363.0 | 54fc0d7a72887cbfc5b030d26897b2b40ac53fb8 | `volk.h`, `volk.c`, `LICENSE.md` |
| VulkanMemoryAllocator | https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator | v3.5.0 | 0f1a757da579831283413295cc7f3b47eb521c77 | `vk_mem_alloc.h`, `LICENSE.txt` |

tinygltf's bundled `json.hpp`, `stb_image.h` and `stb_image_write.h` are deliberately not copied:
the loader uses the system nlohmann_json and stb (see `core/src/loaders/GltfLoader.cpp`).
tinygltf v3.x is a different, C-only API; this project uses the v2 C++ header.

volk and VMA are only built with the Vulkan kernel (`CR_BUILD_RENDER_VK`).
Do not confuse `external/volk` with GNU Radio's VOLK (`/usr/include/volk`, CMake package `Volk`),
an unrelated vector-math library some distributions install: the build never looks it up.
