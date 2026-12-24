#include "base/asset_path.h"
#include "base/path_absolute.h"
#include "base/sha256.h"

#include <string>
#include <string_view>

#include <algorithm>
#include <cstring>

#include "text_error.h"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#else
#include <windows.h>
#endif

namespace ortt {

namespace {

bool isSupportedBase(std::string_view base) {
    return base == "absolute";
}

// Caller-supplied dictionary/rule bytes are external input: cap the file size
// so a malformed or oversized path cannot drive an unbounded read.
constexpr std::size_t kMaxAssetBytes = 16 * 1024 * 1024;

// Reject embedded NUL bytes and literal `..` segments before the path reaches
// the filesystem; traversal outside the asset location is not resolved.
void rejectTraversal(const std::string &path, const char *field) {
    if (containsNul(path)) {
        throw TextError(TextErrorCode::ConfigInvalid, std::string(field) + " path must not contain NUL");
    }
    if (containsParentSegment(path)) {
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string(field) + " path must not contain '..' segments");
    }
}

#if !defined(_WIN32)
// Open the asset with `O_NOFOLLOW` so the final component cannot be a symlink,
// then fstat the descriptor to confirm a regular file. The link check and the
// open share one descriptor, so there is no check-then-open race window.
// `ENOENT` reports ASSET_NOT_FOUND; any other open/type failure reports the
// matching config error instead of being silently skipped.
//
// Residual gap: `O_NOFOLLOW` constrains only the final component; a symbolic
// link in an intermediate directory is still followed by the kernel during
// path lookup. Walking every ancestor to reject links is deliberately not
// enforced: system anchor chains (e.g. /tmp -> /private/tmp) are symlinks that
// must not be rejected, so a blanket ancestor-link check would false-positive.
// Assets are expected to be loaded from a trusted base directory.
int openAssetFd(const std::string &path, const char *what) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        const TextErrorCode code =
            errno == ENOENT ? TextErrorCode::AssetNotFound : TextErrorCode::ConfigInvalid;
        throw TextError(code, std::string(what) + ": cannot open '" + path + "'");
    }
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": cannot stat '" + path + "'");
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string(what) + " path must be a regular file");
    }
    return fd;
}
#else
// Windows has no O_NOFOLLOW-style atomic "open and reject if the final
// component is a link" flag. The check is split into two opens:
//  1. Open the final component itself with FILE_FLAG_OPEN_REPARSE_POINT. On a
//     handle opened this way GetFileInformationByHandle reports the reparse bit
//     (a follow handle does not), so a symlink/junction is rejected here,
//     alongside any directory.
//  2. Close the check handle and reopen a normal follow handle for reading.
// Residual gap: between the check handle close and the read-handle reopen the
// final component could be swapped; Windows offers no way to close that atomically.
// Intermediate-directory links are still followed, matching the POSIX limit.
// A missing path reports ASSET_NOT_FOUND; any other open/type failure reports
// CONFIG_INVALID.
TextErrorCode winOpenError(DWORD err) {
    return err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND || err == ERROR_INVALID_NAME
               ? TextErrorCode::AssetNotFound
               : TextErrorCode::ConfigInvalid;
}

HANDLE openAssetHandle(const std::string &path, const char *what) {
    int wideLen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                      path.data(), static_cast<int>(path.size()), nullptr, 0);
    if (wideLen <= 0) {
        throw TextError(TextErrorCode::ConfigInvalid, std::string(what) + ": path is not valid UTF-8");
    }
    std::wstring wpath(static_cast<std::size_t>(wideLen), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(),
                        static_cast<int>(path.size()), wpath.data(), wideLen);

    const DWORD checkFlags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT |
                             FILE_FLAG_BACKUP_SEMANTICS;
    HANDLE check = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                nullptr, OPEN_EXISTING, checkFlags, nullptr);
    if (check == INVALID_HANDLE_VALUE) {
        throw TextError(winOpenError(GetLastError()),
                        std::string(what) + ": cannot open '" + path + "'");
    }
    BY_HANDLE_FILE_INFORMATION info;
    if (!GetFileInformationByHandle(check, &info)) {
        CloseHandle(check);
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": cannot stat '" + path + "'");
    }
    if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
        CloseHandle(check);
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string(what) + " path must not be a symbolic link");
    }
    if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
        CloseHandle(check);
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string(what) + " path must be a regular file");
    }
    CloseHandle(check);

    HANDLE handle = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_BACKUP_SEMANTICS,
                                nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        throw TextError(winOpenError(GetLastError()),
                        std::string(what) + ": cannot open '" + path + "'");
    }
    return handle;
}
#endif

}  // namespace

ModelPath parseModelPath(zval *zv, const char *field) {
    if (Z_TYPE_P(zv) == IS_STRING) {
        ModelPath mp;
        mp.path.assign(Z_STRVAL_P(zv), Z_STRLEN_P(zv));
        if (mp.path.empty()) {
            throw TextError(TextErrorCode::ConfigInvalid, std::string(field) + " path must not be empty");
        }
        if (!isAbsolutePath(mp.path)) {
            throw TextError(TextErrorCode::ConfigInvalid, std::string(field) + " must be an absolute filesystem path");
        }
        rejectTraversal(mp.path, field);
        return mp;
    }

    if (Z_TYPE_P(zv) != IS_ARRAY) {
        throw TextError(TextErrorCode::ConfigInvalid, std::string(field) + " must be a path string or a {path, base} map");
    }

    HashTable *ht = Z_ARRVAL_P(zv);
    zval *pathZ = zend_hash_str_find(ht, "path", sizeof("path") - 1);
    if (pathZ == nullptr || Z_TYPE_P(pathZ) != IS_STRING) {
        throw TextError(TextErrorCode::ConfigInvalid, std::string(field) + ".path must be a string");
    }

    ModelPath mp;
    mp.path.assign(Z_STRVAL_P(pathZ), Z_STRLEN_P(pathZ));
    if (mp.path.empty()) {
        throw TextError(TextErrorCode::ConfigInvalid, std::string(field) + ".path must not be empty");
    }
    if (!isAbsolutePath(mp.path)) {
        throw TextError(TextErrorCode::ConfigInvalid, std::string(field) + ".path must be an absolute filesystem path");
    }
    rejectTraversal(mp.path, field);

    zval *baseZ = zend_hash_str_find(ht, "base", sizeof("base") - 1);
    if (baseZ != nullptr && Z_TYPE_P(baseZ) == IS_STRING) {
        mp.base.assign(Z_STRVAL_P(baseZ), Z_STRLEN_P(baseZ));
    }
    if (!isSupportedBase(mp.base)) {
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string(field) + ": base '" + mp.base + "' is not supported; only an absolute path base is accepted");
    }
    return mp;
}

std::string readAssetBytes(const ModelPath &mp, const char *what) {
#if !defined(_WIN32)
    const int fd = openAssetFd(mp.path, what);
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": cannot stat '" + mp.path + "'");
    }
    if (static_cast<std::uint64_t>(st.st_size) > kMaxAssetBytes) {
        ::close(fd);
        throw TextError(TextErrorCode::MemoryLimitExceeded,
                        std::string(what) + " exceeds the " + std::to_string(kMaxAssetBytes) + " byte limit");
    }

    std::string bytes;
    if (st.st_size > 0) {
        bytes.reserve(static_cast<std::size_t>(st.st_size));
    }
    char buffer[64 * 1024];
    while (true) {
        const ssize_t n = ::read(fd, buffer, sizeof(buffer));
        if (n < 0) {
            ::close(fd);
            throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": failed reading '" + mp.path + "'");
        }
        if (n == 0) break;
        if (bytes.size() + static_cast<std::size_t>(n) > kMaxAssetBytes) {
            ::close(fd);
            throw TextError(TextErrorCode::MemoryLimitExceeded,
                            std::string(what) + " exceeds the " + std::to_string(kMaxAssetBytes) + " byte limit");
        }
        bytes.append(buffer, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return bytes;
#else
    HANDLE handle = openAssetHandle(mp.path, what);
    LARGE_INTEGER fileSize;
    if (!GetFileSizeEx(handle, &fileSize)) {
        CloseHandle(handle);
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": cannot size '" + mp.path + "'");
    }
    if (fileSize.QuadPart > static_cast<LONGLONG>(kMaxAssetBytes)) {
        CloseHandle(handle);
        throw TextError(TextErrorCode::MemoryLimitExceeded,
                        std::string(what) + " exceeds the " + std::to_string(kMaxAssetBytes) + " byte limit");
    }

    const std::size_t byteCount = static_cast<std::size_t>(fileSize.QuadPart);
    std::string bytes(byteCount, '\0');
    std::size_t done = 0;
    char readBuffer[64 * 1024];
    while (done < byteCount) {
        const DWORD want = static_cast<DWORD>(
            std::min<std::size_t>(sizeof(readBuffer), byteCount - done));
        DWORD got = 0;
        if (!ReadFile(handle, readBuffer, want, &got, nullptr)) {
            CloseHandle(handle);
            throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": failed reading '" + mp.path + "'");
        }
        if (got == 0) break;
        std::memcpy(bytes.data() + done, readBuffer, got);
        done += got;
    }
    if (done < byteCount) {
        CloseHandle(handle);
        throw TextError(TextErrorCode::AssetNotFound,
                        std::string(what) + ": truncated while reading '" + mp.path +
                        "' (read " + std::to_string(done) + " of " + std::to_string(byteCount) + " bytes)");
    }
    CloseHandle(handle);
    return bytes;
#endif
}

std::string sha256File(const ModelPath &mp, const char *what) {
#if !defined(_WIN32)
    const int fd = openAssetFd(mp.path, what);
    Sha256 hash;
    char buffer[64 * 1024];
    while (true) {
        const ssize_t n = ::read(fd, buffer, sizeof(buffer));
        if (n < 0) {
            ::close(fd);
            throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": failed reading '" + mp.path + "'");
        }
        if (n == 0) break;
        hash.update(std::string_view(buffer, static_cast<std::size_t>(n)));
    }
    ::close(fd);
    return hash.hexDigest();
#else
    HANDLE handle = openAssetHandle(mp.path, what);
    Sha256 hash;
    char buffer[64 * 1024];
    while (true) {
        DWORD got = 0;
        if (!ReadFile(handle, buffer, sizeof(buffer), &got, nullptr)) {
            CloseHandle(handle);
            throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": failed reading '" + mp.path + "'");
        }
        if (got == 0) break;
        hash.update(std::string_view(buffer, static_cast<std::size_t>(got)));
    }
    CloseHandle(handle);
    return hash.hexDigest();
#endif
}

}  // namespace ortt
