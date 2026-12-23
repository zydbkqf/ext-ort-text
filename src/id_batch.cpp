#include "id_batch.h"

#include <limits>

namespace ortt {

size_t checkedProduct(size_t a, size_t b, const char *what) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw TextError(TextErrorCode::InvalidInput, std::string(what) + ": size product overflows");
    }
    return a * b;
}

size_t checkedAdd(size_t a, size_t b, const char *what) {
    if (b != 0 && a > std::numeric_limits<size_t>::max() - b) {
        throw TextError(TextErrorCode::InvalidInput, std::string(what) + ": count overflows");
    }
    return a + b;
}

size_t checkedByteCount(size_t elements, size_t elementSize, const char *what) {
    if (elementSize != 0 && elements > std::numeric_limits<size_t>::max() / elementSize) {
        throw TextError(TextErrorCode::InvalidInput, std::string(what) + ": byte size overflows");
    }
    return elements * elementSize;
}

void validateIds(const std::vector<std::vector<int64_t>> &rows, IdBatch &batch) {
    if (rows.empty()) {
        throw TextError(TextErrorCode::InvalidInput, "ids must contain at least one row");
    }
    const size_t seq = rows.front().size();
    if (seq == 0) {
        throw TextError(TextErrorCode::InvalidInput, "ids rows must contain at least one token");
    }
    batch.ids.reserve(rows.size());
    for (const auto &row : rows) {
        if (row.size() != seq) {
            throw TextError(TextErrorCode::InvalidInput, "ids rows must all be the same length");
        }
        std::vector<int32_t> converted;
        converted.reserve(seq);
        for (int64_t v : row) {
            if (v < 0 || v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                throw TextError(TextErrorCode::InvalidInput, "ids must be non-negative int32 values");
            }
            converted.push_back(static_cast<int32_t>(v));
        }
        batch.ids.push_back(std::move(converted));
    }
    batch.batchSize = rows.size();
    batch.seqLength = seq;
    checkedProduct(batch.batchSize, batch.seqLength, "ids");
}

void validateMask(const std::vector<std::vector<int64_t>> &rows, IdBatch &batch, bool supplied) {
    batch.hasMask = supplied;
    if (!supplied) {
        // Default all-ones: the module never infers padding from padTokenId.
        batch.mask.assign(batch.batchSize, std::vector<uint8_t>(batch.seqLength, 1));
        return;
    }
    if (rows.size() != batch.batchSize) {
        throw TextError(TextErrorCode::InvalidInput, "attentionMask row count must match ids");
    }
    batch.mask.reserve(rows.size());
    for (const auto &row : rows) {
        if (row.size() != batch.seqLength) {
            throw TextError(TextErrorCode::InvalidInput, "attentionMask rows must match ids length");
        }
        std::vector<uint8_t> converted;
        converted.reserve(row.size());
        for (int64_t v : row) {
            if (v != 0 && v != 1) {
                throw TextError(TextErrorCode::InvalidInput, "attentionMask entries must be 0 or 1");
            }
            converted.push_back(static_cast<uint8_t>(v));
        }
        batch.mask.push_back(std::move(converted));
    }
}

void validateTypeIds(const std::vector<std::vector<int64_t>> &rows, IdBatch &batch, bool supplied) {
    batch.hasTypeIds = supplied;
    if (!supplied) return;
    if (rows.size() != batch.batchSize) {
        throw TextError(TextErrorCode::InvalidInput, "typeIds row count must match ids");
    }
    batch.typeIds.reserve(rows.size());
    for (const auto &row : rows) {
        if (row.size() != batch.seqLength) {
            throw TextError(TextErrorCode::InvalidInput, "typeIds rows must match ids length");
        }
        std::vector<int32_t> converted;
        converted.reserve(row.size());
        for (int64_t v : row) {
            if (v != 0 && v != 1) {
                throw TextError(TextErrorCode::InvalidInput, "typeIds entries must be 0 or 1");
            }
            converted.push_back(static_cast<int32_t>(v));
        }
        batch.typeIds.push_back(std::move(converted));
    }
}

void validateWordIds(const std::vector<std::vector<int64_t>> &rows, IdBatch &batch, bool supplied) {
    batch.hasWordIds = supplied;
    if (!supplied) return;
    if (rows.size() != batch.batchSize) {
        throw TextError(TextErrorCode::InvalidInput, "wordIds row count must match ids");
    }
    batch.wordIds.reserve(rows.size());
    for (size_t r = 0; r < rows.size(); ++r) {
        const auto &row = rows[r];
        if (row.size() != batch.seqLength) {
            throw TextError(TextErrorCode::InvalidInput, "wordIds rows must match ids length");
        }
        std::vector<int32_t> converted;
        converted.reserve(row.size());
        int32_t lastNonNegative = -1;
        bool seenNonNegative = false;
        for (int64_t v : row) {
            if (v < -1 || v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                throw TextError(TextErrorCode::InvalidInput, "wordIds must be -1 or non-negative int32");
            }
            if (v == -1) {
                converted.push_back(-1);
                continue;
            }
            const auto id = static_cast<int32_t>(v);
            if (!seenNonNegative) {
                if (id != 0) {
                    throw TextError(TextErrorCode::InvalidInput, "wordIds first real word must be numbered 0");
                }
                seenNonNegative = true;
            } else if (id < lastNonNegative) {
                throw TextError(TextErrorCode::InvalidInput, "wordIds must not reappear after a larger word id");
            } else if (id > lastNonNegative + 1) {
                throw TextError(TextErrorCode::InvalidInput, "wordIds must be consecutive without gaps");
            }
            lastNonNegative = id;
            converted.push_back(id);
        }
        batch.wordIds.push_back(std::move(converted));
    }
}

void validateTexts(IdBatch &batch) {
    if (!batch.hasTexts) return;
    if (batch.texts.size() != batch.batchSize) {
        throw TextError(TextErrorCode::InvalidInput, "texts row count must match ids");
    }
}

void validateOffsets(const std::vector<std::vector<Utf16Span>> &offsets, IdBatch &batch, bool supplied) {
    batch.hasOffsets = supplied;
    if (!supplied) return;
    if (offsets.size() != batch.batchSize) {
        throw TextError(TextErrorCode::InvalidInput, "offsets row count must match ids");
    }
    if (!batch.hasTexts) {
        throw TextError(TextErrorCode::InvalidInput, "offsets require texts for the same batch");
    }
    for (size_t r = 0; r < offsets.size(); ++r) {
        const auto &row = offsets[r];
        if (row.size() != batch.seqLength) {
            throw TextError(TextErrorCode::InvalidInput, "offsets rows must match ids length");
        }
        const int64_t u16 = utf16Length(batch.texts[r]);
        if (u16 < 0) {
            throw TextError(TextErrorCode::InvalidUnicodeInput, "texts contain invalid UTF-8");
        }
        for (size_t c = 0; c < row.size(); ++c) {
            const Utf16Span &s = row[c];
            if (s.start < 0 || s.end < s.start) {
                throw TextError(TextErrorCode::InvalidInput, "offsets must be increasing [start,end) ranges");
            }
            if (s.end > u16) {
                throw TextError(TextErrorCode::InvalidInput, "offsets exceed the UTF-16 length of texts");
            }
            const bool noWord = batch.hasWordIds && batch.wordIds[r][c] == -1;
            if (noWord && s.start != s.end) {
                throw TextError(TextErrorCode::InvalidInput, "special/padding tokens must carry an empty span");
            }
        }
    }
    batch.offsets = offsets;
}

}  // namespace ortt
