/*
 * Pure absolute-path classification, with no Zend/PHP dependency so it can be
 * exercised by the engine harness.
 */

#ifndef ORTT_PATH_ABSOLUTE_H
#define ORTT_PATH_ABSOLUTE_H

#include <string_view>

namespace ortt {

// A UNC path needs two identical leading separators, a non-empty server, a
// separator after it, and a non-empty share. Bare `\\`, `//`, `\\server` and
// `\\server\` do not qualify.
inline bool isValidUncPath(std::string_view p) {
    if (p.size() < 2 || p[0] != p[1]) return false;
    const char sep = p[0];
    if (sep != '\\' && sep != '/') return false;

    size_t i = 2;
    const size_t serverStart = i;
    while (i < p.size() && p[i] != sep) ++i;
    if (i == serverStart || i >= p.size()) return false;

    const size_t shareStart = i + 1;
    size_t j = shareStart;
    while (j < p.size() && p[j] == sep) ++j;
    return j < p.size();
}

// True only for a complete filesystem absolute path.
//
// POSIX: a leading `/`. Windows: a drive `C:\` / `C:/` or a well-formed UNC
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
    return isValidUncPath(p);
#else
    return p[0] == '/';
#endif
}

// True if any path segment is a literal `..` parent reference. Such segments
// are rejected at parse time; traversal outside the configured asset root is
// never resolved against the filesystem.
inline bool containsParentSegment(std::string_view p) {
    size_t i = 0;
    while (i < p.size()) {
        size_t end = i;
        while (end < p.size() && p[end] != '/' && p[end] != '\\') ++end;
        std::string_view seg(p.data() + i, end - i);
        if (seg == "..") return true;
        i = end + 1;
    }
    return false;
}

// True if the path embeds a NUL byte, which must never reach the filesystem API.
inline bool containsNul(std::string_view p) {
    return p.find('\0') != std::string_view::npos;
}

}  // namespace ortt

#endif
