#include "zval_parse.h"

#include <cstdint>

#include "text_error.h"

namespace ortt {

namespace {

bool isPackedArray(zval *zv) {
    return Z_TYPE_P(zv) == IS_ARRAY && HT_IS_PACKED(Z_ARRVAL_P(zv));
}

int64_t requireLong(zval *zv, const char *what) {
    if (Z_TYPE_P(zv) != IS_LONG) {
        throw TextError(TextErrorCode::InvalidInput,
                        std::string(what) + " must contain PHP integers only");
    }
    return Z_LVAL_P(zv);
}

}  // namespace

std::vector<std::vector<int64_t>> parseInt64Matrix(zval *zv, const char *field) {
    if (!isPackedArray(zv)) {
        throw TextError(TextErrorCode::InvalidInput, std::string(field) + " must be a packed array of rows");
    }
    HashTable *rows = Z_ARRVAL_P(zv);
    if (rows->nNumOfElements == 0) {
        throw TextError(TextErrorCode::InvalidInput, std::string(field) + " must not be empty");
    }
    std::vector<std::vector<int64_t>> out;
    out.reserve(rows->nNumOfElements);
    zval *entry;
    ZEND_HASH_FOREACH_VAL(rows, entry) {
        if (!isPackedArray(entry)) {
            throw TextError(TextErrorCode::InvalidInput,
                            std::string(field) + " rows must be packed arrays");
        }
        std::vector<int64_t> row;
        HashTable *cells = Z_ARRVAL_P(entry);
        row.reserve(cells->nNumOfElements);
        zval *cell;
        ZEND_HASH_FOREACH_VAL(cells, cell) {
            row.push_back(requireLong(cell, field));
        }
        ZEND_HASH_FOREACH_END();
        out.push_back(std::move(row));
    }
    ZEND_HASH_FOREACH_END();
    return out;
}

std::vector<std::vector<Utf16Span>> parseOffsetMatrix(zval *zv) {
    if (!isPackedArray(zv)) {
        throw TextError(TextErrorCode::InvalidInput, "offsets must be a packed array of rows");
    }
    HashTable *rows = Z_ARRVAL_P(zv);
    std::vector<std::vector<Utf16Span>> out;
    out.reserve(rows->nNumOfElements);
    zval *entry;
    ZEND_HASH_FOREACH_VAL(rows, entry) {
        if (!isPackedArray(entry)) {
            throw TextError(TextErrorCode::InvalidInput, "offsets rows must be packed arrays");
        }
        std::vector<Utf16Span> row;
        HashTable *cells = Z_ARRVAL_P(entry);
        row.reserve(cells->nNumOfElements);
        zval *pair;
        ZEND_HASH_FOREACH_VAL(cells, pair) {
            if (!isPackedArray(pair) || Z_ARRVAL_P(pair)->nNumOfElements != 2) {
                throw TextError(TextErrorCode::InvalidInput, "offsets entries must be [start, end] pairs");
            }
            zval *start = zend_hash_index_find(Z_ARRVAL_P(pair), 0);
            zval *end = zend_hash_index_find(Z_ARRVAL_P(pair), 1);
            const int64_t s = requireLong(start, "offsets start");
            const int64_t e = requireLong(end, "offsets end");
            if (s < 0 || e < s || s > INT32_MAX || e > INT32_MAX) {
                throw TextError(TextErrorCode::InvalidInput, "offsets must be increasing [start,end) ranges within int32");
            }
            row.push_back(Utf16Span{static_cast<int32_t>(s), static_cast<int32_t>(e)});
        }
        ZEND_HASH_FOREACH_END();
        out.push_back(std::move(row));
    }
    ZEND_HASH_FOREACH_END();
    return out;
}

std::vector<std::string> parseStringList(zval *zv, const char *field) {
    if (Z_TYPE_P(zv) != IS_ARRAY) {
        throw TextError(TextErrorCode::InvalidInput, std::string(field) + " must be a packed array of strings");
    }
    HashTable *rows = Z_ARRVAL_P(zv);
    std::vector<std::string> out;
    out.reserve(rows->nNumOfElements);
    if (rows->nNumOfElements == 0) return out;
    if (!HT_IS_PACKED(rows)) {
        throw TextError(TextErrorCode::InvalidInput, std::string(field) + " must be a packed array of strings");
    }
    zval *entry;
    ZEND_HASH_FOREACH_VAL(rows, entry) {
        if (Z_TYPE_P(entry) != IS_STRING) {
            throw TextError(TextErrorCode::InvalidInput, std::string(field) + " entries must be strings");
        }
        out.emplace_back(Z_STRVAL_P(entry), Z_STRLEN_P(entry));
    }
    ZEND_HASH_FOREACH_END();
    return out;
}

}  // namespace ortt
