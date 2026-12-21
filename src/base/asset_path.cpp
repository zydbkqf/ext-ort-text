#include "base/asset_path.h"

#include <fstream>
#include <sstream>
#include <string>

#include "text_error.h"

namespace ortt {

namespace {

bool isSupportedBase(std::string_view base) {
    return base == "absolute";
}

}  // namespace

ModelPath parseModelPath(zval *zv, const char *field) {
    if (Z_TYPE_P(zv) == IS_STRING) {
        ModelPath mp;
        mp.path.assign(Z_STRVAL_P(zv), Z_STRLEN_P(zv));
        if (mp.path.empty()) {
            throw TextError(TextErrorCode::ConfigInvalid, std::string(field) + " path must not be empty");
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

    zval *baseZ = zend_hash_str_find(ht, "base", sizeof("base") - 1);
    if (baseZ != nullptr && Z_TYPE_P(baseZ) == IS_STRING) {
        mp.base.assign(Z_STRVAL_P(baseZ), Z_STRLEN_P(baseZ));
    }
    if (!isSupportedBase(mp.base)) {
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string(field) + ": base '" + mp.base + "' is not supported outside an app bundle");
    }
    return mp;
}

std::string readAssetBytes(const ModelPath &mp, const char *what) {
    std::ifstream stream(mp.path, std::ios::binary);
    if (!stream.is_open()) {
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": cannot open '" + mp.path + "'");
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    if (stream.bad()) {
        throw TextError(TextErrorCode::AssetNotFound, std::string(what) + ": failed reading '" + mp.path + "'");
    }
    return buffer.str();
}

}  // namespace ortt
