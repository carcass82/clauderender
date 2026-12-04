#pragma once

// CR_API marks symbols exported from the crcore shared library.
// CR_PLUGIN_EXPORT marks the single entry point exported by each plugin.
#if defined(_WIN32)
    #if defined(CR_BUILDING_CORE)
        #define CR_API __declspec(dllexport)
    #else
        #define CR_API __declspec(dllimport)
    #endif
    #define CR_PLUGIN_EXPORT __declspec(dllexport)
#else
    #define CR_API __attribute__((visibility("default")))
    #define CR_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif
