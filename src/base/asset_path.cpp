#include "base/asset_path.h"
#include "base/path_absolute.h"
#include "base/sha256.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include "text_error.h"

namespace ortt {

namespace {

bool isSupportedBase(std::string_view base) {
    return base == "absolute";
}

// Caller-supplied dictionary/rule bytes are external input: cap the file size
// so a malformed or oversized path cannot drive an unbounded read.
constexpr std::size_t kMaxAssetBytes = 16 * 1024 * 1024;
constexpr std::streamoff kMaxAssetStreamoff = static_cast<std::streamoff>(kMaxAssetBytes);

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

// The last path component must resolve to a regular asset file, not a symbolic
// link that could point outside the configured location.  `symlink_status` does
// not follow the link (plain `status` does, which would never report a link).
// A missing path is left to the open call, which reports ASSET_NOT_FOUND.
void rejectSymlink(const std::string &path, const char *field) {
    std::error_code ec;
    const auto status = std::filesystem::symlink_status(std::filesystem::path(path), ec);
    if (ec) return;
    if (std::filesystem::is_symlink(status)) {
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string(field) + " path must not be a symbolic link");
    }
}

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
    // Compare in the streamoff domain before any size_t conversion, so a
    // 32-bit platform cannot wrap an over-large size past the bound.
    if (total > kMaxAssetStreamoff) {
        throw TextError(TextErrorCode::MemoryLimitExceeded,
                        std::string(what) + " exceeds the " + std::to_string(kMaxAssetBytes) +
                            " byte limit");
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
}

std::string sha256File(const ModelPath &mp, const char *what) {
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
}

}  // namespace ortt
