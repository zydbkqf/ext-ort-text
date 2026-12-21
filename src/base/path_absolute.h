/*
 * Pure absolute-path classification, with no Zend/PHP dependency so it can be
 * exercised by the engine harness.
 */

#ifndef ORTT_PATH_ABSOLUTE_H
#define ORTT_PATH_ABSOLUTE_H

#include <string_view>

namespace ortt {

// True only for a complete filesystem absolute path.
//
// POSIX: a leading `/`. Windows: a drive `C:\` / `C:/` or a UNC
// `\\server\share` / `//server/share`. A single leading separator, a
// drive-relative path such as `C:foo`, and any relative segment are rejected.
// The drive letter is checked with plain ASCII ranges, not a locale-aware
// character class.
inline bool isAbsolutePath(std::string_view p) {
    if (p.empty()) return false;
#if defined(_WIN32)
    const bool drive = p.size() >= 3 &&
        ((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z')) &&
        p[1] == ':' && (p[2] == '\\' || p[2] == '/');
    if (drive) return true;
    const bool unc = p.size() >= 2 &&
        (p[0] == '\\' || p[0] == '/') && p[1] == p[0];
    return unc;
#else
    return p[0] == '/';
#endif
}

}  // namespace ortt

#endif
