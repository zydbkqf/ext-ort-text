#include "base/asset_path.h"
#include "base/path_absolute.h"
#include "base/sha256.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include "text_error.h"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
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
// The last path component must resolve to a regular asset file, not a symbolic
// link. `symlink_status` does not follow the link; a missing path is left to
// the open call, which reports ASSET_NOT_FOUND.
//
// TOCTOU note: the link check and the subsequent `ifstream` open below are not
// the same handle, so a theoretical check-then-open race remains between the
// two calls. The POSIX path closes this gap by opening with O_NOFOLLOW on a
// single descriptor and fstat-ing it. Reaching parity on Windows would require a
// descriptor-based check (reparse-point inspection on the opened handle)
// instead of a separate status probe; the Windows build is advisory and this
// residual gap is documented rather than closed here.
void rejectSymlink(const std::string &path, const char *field) {
    std::error_code ec;
    const auto status = std::filesystem::symlink_status(std::filesystem::path(path), ec);
    if (ec) {
        throw TextError(TextErrorCode::AssetNotFound, std::string(field) + ": cannot stat '" + path + "'");
    }
    if (std::filesystem::is_symlink(status)) {
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string(field) + " path must not be a symbolic link");
    }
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
    rejectSymlink(mp.path, what);
    std::ifstream stream(mp.path, std::ios::binary);
    if (!stream.is_open()) {
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": cannot open '" + mp.path + "'");
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff total = stream.tellg();
    if (total < 0) {
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": cannot size '" + mp.path + "'");
    }
    if (total > kMaxAssetBytes) {
        throw TextError(TextErrorCode::MemoryLimitExceeded,
                        std::string(what) + " exceeds the " + std::to_string(kMaxAssetBytes) + " byte limit");
    }
    stream.seekg(0, std::ios::beg);

    const std::size_t byteCount = static_cast<std::size_t>(total);
    std::string bytes(byteCount, '\0');
    if (byteCount > 0) {
        stream.read(bytes.data(), byteCount);
        if (!stream) {
            throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": failed reading '" + mp.path + "'");
        }
    }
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
    rejectSymlink(mp.path, what);
    std::ifstream stream(mp.path, std::ios::binary);
    if (!stream.is_open()) {
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": cannot open '" + mp.path + "'");
    }
    Sha256 hash;
    char buffer[64 * 1024];
    while (stream) {
        stream.read(buffer, sizeof(buffer));
        const auto count = stream.gcount();
        if (count > 0) hash.update(std::string_view(buffer, static_cast<std::size_t>(count)));
    }
    if (stream.bad()) {
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": failed reading '" + mp.path + "'");
    }
    return hash.hexDigest();
#endif
}

}  // namespace ortt
