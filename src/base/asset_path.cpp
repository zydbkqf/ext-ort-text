#include "base/asset_path.h"

#include <cctype>
#include <fstream>
#include <string>

#include "text_error.h"

namespace ortt {

namespace {

bool isSupportedBase(std::string_view base) {
    return base == "absolute";
}

// Accept POSIX `/`, Windows drive `C:\` / `C:/`, and UNC `\\server\share` /
// `//server/share`.  Anything relative (including `./` or `../`) is rejected.
bool isAbsolutePath(std::string_view p) {
    if (p.empty()) return false;
    if (p[0] == '/' || p[0] == '\\') return true;
    if (p.size() >= 3 &&
        std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':' &&
        (p[2] == '\\' || p[2] == '/')) {
        return true;
    }
    return false;
}

// Caller-supplied dictionary/rule bytes are external input: cap the file size
// so a malformed or oversized path cannot drive an unbounded read.
constexpr std::size_t kMaxAssetBytes = 16 * 1024 * 1024;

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
    std::ifstream stream(mp.path, std::ios::binary);
    if (!stream.is_open()) {
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": cannot open '" + mp.path + "'");
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff total = stream.tellg();
    if (total < 0) {
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": cannot size '" + mp.path + "'");
    }
    if (static_cast<std::size_t>(total) > kMaxAssetBytes) {
        throw TextError(TextErrorCode::MemoryLimitExceeded,
                        std::string(what) + " exceeds the " + std::to_string(kMaxAssetBytes) +
                            " byte limit");
    }
    stream.seekg(0, std::ios::beg);

    std::string bytes(static_cast<std::size_t>(total), '\0');
    if (total > 0) {
        stream.read(bytes.data(), total);
        if (!stream) {
            throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": failed reading '" + mp.path + "'");
        }
    }
    return bytes;
}

}  // namespace ortt
