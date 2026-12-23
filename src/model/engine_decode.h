/*
 * Token-classification head decoding: subword-to-word label aggregation and
 * BIO/BIOES entity merging.  Pure C++, Zend-free.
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
    // Punctuator mark recovered after this word (empty when no mark). Only the
    // 15-way compound head populates it directly; the five-label path resolves
    // its mark from the contract id at assembly time.
    std::string mark;
    // 15-way compound head: capitalize the first letter of this word.
    bool capitalize = false;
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
 * Punctuator aggregation. When `labelMap` is non-empty the winner over the raw
 * classes is remapped through it to the frozen five-label contract id. When it
 * is empty the 15-way compound head is used: the raw winner passes through, the
 * compound label is parsed into a mark and an optional capitalize action, and no
 * `labelMap` remap applies.
 */
std::vector<WordPrediction> aggregatePunctRow(
    const float *logits, size_t sequence, size_t classes,
    const std::vector<int32_t> &wordIds,
    const std::vector<Utf16Span> &offsets, const std::string &text,
    Activation activation, NerAggregation aggregation,
    const std::vector<std::string> &id2label,
    const std::vector<int32_t> &labelMap);

/* Punctuator assembly edit: a mark inserted after the word (position = word
 * end, UTF-16 units) and an optional capitalize action anchored at the word
 * start (start, UTF-16 units). */
struct PunctAssemblyEdit {
    int32_t start = 0;
    int32_t position = 0;
    std::string mark;
    bool capitalize = false;
};

/*
 * Assemble the restored text from the source and its punctuator edits.
 * Capitalization is applied on the pristine source copy first (anchors are
 * source offsets; starts are handled in descending order so a length-changing
 * case mapping cannot shift an earlier anchor), then marks are inserted after
 * their words; a mark after an earlier word never shifts a later word's
 * capitalize anchor.
 */
std::string assemblePunctuationText(std::string_view source,
                                    const std::vector<PunctAssemblyEdit> &edits);

/* Turn word-level labels into entities.  `scheme` selects the tag
 * alphabet: BIOES honors E/S boundaries, BIO folds E into a continuation and
 * S into a new open. Illegal transitions such as `O → I-X` open a new entity
 * instead of being dropped; an unmatched `E-X` emits on its own. */
std::vector<DecodedEntity> decodeEntities(
    const std::vector<WordPrediction> &words, const std::string &input,
    NerScheme scheme);

}  // namespace ortt

#endif  // ORTT_ENGINE_DECODE_H
