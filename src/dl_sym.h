/*
 * Portability shim for resolving a sibling PHP extension's exported entry
 * symbol.  POSIX looks up the captured module handle with dlsym; on Windows
 * the same handle is an HMODULE and goes through GetProcAddress.
 */

#ifndef PHP_ORT_TEXT_DL_SYM_H
#define PHP_ORT_TEXT_DL_SYM_H

#ifdef _WIN32
#include <windows.h>

namespace ortt {

inline void *resolveModuleSymbol(void *handle, const char *symbol) {
    if (handle == nullptr) return nullptr;
    return reinterpret_cast<void *>(
        GetProcAddress(reinterpret_cast<HMODULE>(handle), symbol));
}

inline void *resolveGlobalSymbol(const char *symbol) {
    HMODULE process = GetModuleHandleA(nullptr);
    if (process == nullptr) return nullptr;
    return reinterpret_cast<void *>(GetProcAddress(process, symbol));
}

}  // namespace ortt

#else
#include <dlfcn.h>

namespace ortt {

inline void *resolveModuleSymbol(void *handle, const char *symbol) {
    return dlsym(handle, symbol);
}

inline void *resolveGlobalSymbol(const char *symbol) {
    return dlsym(RTLD_DEFAULT, symbol);
}

}  // namespace ortt

#endif

#endif  // PHP_ORT_TEXT_DL_SYM_H
