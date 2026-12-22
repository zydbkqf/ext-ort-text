/*
 * Token-classification head decoding: subword-to-word label aggregation and
 * BIO/BIOES entity merging.  Pure C++, mirrors the RN TokenDecoding / the
 * aggregation half of TextTokenEngine::runRows.
 */

#ifndef ORTT_ENGINE_DECODE_H
#define ORTT_ENGINE_DECODE_H

#include <cstdint>
#include <string>
#include <vector>

#include "base/utf8_offset.h"
#include "model/backend_contract.h"

namespace ortt {

struct WordPrediction {
    std::string text;
    int32_t start = 0;
    int32_t end = 0;
    int32_t labelId = 0;
    std::string label;
    float score = 0.0f;
    // True when an unmapped token (special token / padding) separated this word
    // from the previous one; entity decoding must not join the two across it.
    bool breakBefore = false;
};

struct DecodedEntity {
    std::string label;
    std::string text;
    int32_t start = 0;
    int32_t end = 0;
    float score = 0.0f;
};

/*
 * Aggregate one row of token logits `[sequence, classes]` into word-level
 * predictions. `wordIds` marks subwords of one shared word; -1 skips the
 * position. `offsets` / `text` supply the UTF-16 span; `id2label` maps the
 * winning id to its display label (empty when not configured).
 */
std::vector<WordPrediction> aggregateRow(
    const float *logits, size_t sequence, size_t classes,
    const std::vector<int32_t> &wordIds,
    const std::vector<Utf16Span> &offsets, const std::string &text,
    Activation activation, NerAggregation aggregation,
    const std::vector<std::string> &id2label);

/*
 * Punctuator aggregation: the winner over the raw 5 classes is remapped through
 * `labelMap` to the frozen 4-label contract id before the label name is read.
 */
std::vector<WordPrediction> aggregatePunctRow(
    const float *logits, size_t sequence, size_t classes,
    const std::vector<int32_t> &wordIds,
    const std::vector<Utf16Span> &offsets, const std::string &text,
    Activation activation, NerAggregation aggregation,
    const std::vector<std::string> &id2label,
    const std::vector<int32_t> &labelMap);

/* Turn word-level labels into entities (§8.11).  `scheme` selects the tag
 * alphabet: BIOES honors E/S boundaries, BIO folds E into a continuation and
 * S into a new open. Illegal transitions such as `O → I-X` open a new entity
 * instead of being dropped; an unmatched `E-X` emits on its own. */
std::vector<DecodedEntity> decodeEntities(
    const std::vector<WordPrediction> &words, const std::string &input,
    NerScheme scheme);

}  // namespace ortt

#endif  // ORTT_ENGINE_DECODE_H
