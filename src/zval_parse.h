/*
 * Zend-side strict parsing for the *Ids() batch.  Per the contract: packed
 * arrays only; PHP integers only (float / numeric string / bool / null are
 * rejected here, not coerced).  Parsing validates the whole structure before
 * the C++ layer allocates tensor storage.
 */

#ifndef ORTT_ZVAL_PARSE_H
#define ORTT_ZVAL_PARSE_H

#include <cstdint>
#include <string>
#include <vector>

#include "base/utf8_offset.h"
#include "php.h"
#include "zend_hash.h"

namespace ortt {

std::vector<std::vector<int64_t>> parseInt64Matrix(zval *zv, const char *field);

std::vector<std::vector<Utf16Span>> parseOffsetMatrix(zval *zv);

std::vector<std::string> parseStringList(zval *zv, const char *field);

}  // namespace ortt

#endif  // ORTT_ZVAL_PARSE_H
