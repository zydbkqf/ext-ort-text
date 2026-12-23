/*
 * Strict *Ids() batch validation (P0 contract).  The C++ layer owns the
 * rectangular layout and range/order checks; the Zend layer parses zval types
 * strictly (packed array, PHP integer only) before values reach here.
 *
 * ids are int32 [batch, sequence], all rows equal length (caller pads; the
 * module does not).  mask defaults to all-ones when omitted.  wordIds/offsets/
 * texts are only required by NER/POS.
 */

#ifndef ORTT_ID_BATCH_H
#define ORTT_ID_BATCH_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "base/utf8_offset.h"
#include "text_error.h"

namespace ortt {

struct IdBatch {
    std::vector<std::vector<int32_t>> ids;
    std::vector<std::vector<uint8_t>> mask;
    std::vector<std::vector<int32_t>> typeIds;    // empty when not supplied
    std::vector<std::vector<int32_t>> wordIds;   // empty when not supplied
    std::vector<std::vector<Utf16Span>> offsets;  // empty when not supplied
    std::vector<std::string> texts;                // empty when not supplied
    size_t batchSize = 0;
    size_t seqLength = 0;
    bool hasMask = false;
    bool hasTypeIds = false;
    bool hasWordIds = false;
    bool hasOffsets = false;
    bool hasTexts = false;
};

/* checked arithmetic: product of non-negative sizing factors, rejects wrap. */
size_t checkedProduct(size_t a, size_t b, const char *what);
/* checked addition: reject a + b wrap over non-negative counts. */
size_t checkedAdd(size_t a, size_t b, const char *what);
/* checked byte count: elements * elementSize, rejects wrap before allocation. */
size_t checkedByteCount(size_t elements, size_t elementSize, const char *what);

/* ids: non-empty, rectangular, non-negative, within int32 range. */
void validateIds(const std::vector<std::vector<int64_t>> &rows, IdBatch &batch);

/* mask: present only if supplied; every entry is 0 or 1; shape matches ids. */
void validateMask(const std::vector<std::vector<int64_t>> &rows, IdBatch &batch, bool supplied);

/* typeIds: present only if supplied; every entry is 0 or 1; shape matches ids. */
void validateTypeIds(const std::vector<std::vector<int64_t>> &rows, IdBatch &batch, bool supplied);

/* wordIds: -1 or a non-negative per-row number; ids reset per row, non-negative
 * ids are consecutive, no gap, and never reappear after a larger one. */
void validateWordIds(const std::vector<std::vector<int64_t>> &rows, IdBatch &batch, bool supplied);

/* offsets: one [start,end) UTF-16 pair per token; 0 <= start <= end <= UTF-16
 * length of texts[row]; a wordIds=-1 position carries no non-empty span. */
void validateOffsets(const std::vector<std::vector<Utf16Span>> &offsets, IdBatch &batch, bool supplied);

/* texts: when supplied, one string per ids row; row count must match the batch. */
void validateTexts(IdBatch &batch);

}  // namespace ortt

#endif  // ORTT_ID_BATCH_H
