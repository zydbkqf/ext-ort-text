/*
 * Biaffine dependency parser: shared types.  Mirrors the RN
 * DependencyTypes. Offsets are UTF-16 code units against the input text; the
 * decoder produces a single-rooted tree per sentence.
 */

#ifndef ORTT_DEPENDENCY_TYPES_H
#define ORTT_DEPENDENCY_TYPES_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ortt {

/** Fixed subword slots per word, ROOT included (graph `fix_len`). */
constexpr size_t kSubwordsPerWord = 20;
/** `[CLS]` id in the tokenizer the parser checkpoint was exported with. */
constexpr int64_t kRootSlotToken = 1;

/** One dependency node before decoding; offsets are UTF-16 against the input. */
struct DependencyTokenSpan {
    std::string text;
    int32_t start = -1;
    int32_t end = -1;
};

/** A sentence slice plus the word tokens that may become dependency nodes. */
struct DependencySentence {
    int32_t start = -1;
    int32_t end = -1;
    std::vector<DependencyTokenSpan> tokens;
};

enum class DependencyAlignStatus { Ok, InvalidUtf8, OffsetOverflow, InvalidSpan };

struct DependencyAlignResult {
    DependencyAlignStatus status = DependencyAlignStatus::Ok;
    size_t errorByte = 0;
    std::vector<DependencySentence> sentences;
};

struct DependencyToken {
    /** 1-based index inside the sentence. */
    int32_t index = 0;
    std::string text;
    int32_t start = 0;
    int32_t end = 0;
    /** 0 = ROOT; otherwise a 1-based index inside the same sentence. */
    int32_t head = 0;
    std::string deprel;
    /** Null when the model has no UPOS head; never an empty string. */
    std::optional<std::string> upos;
};

struct DependencyTree {
    int32_t start = -1;
    int32_t end = -1;
    std::vector<DependencyToken> tokens;
};

/** `id -> label` tables, read from the model's label resources by the Zend layer. */
struct DependencyLabelSet {
    std::vector<std::string> deprel;
    std::vector<std::string> upos;
};

enum class DependencyDecodeStatus {
    Ok,
    EmptySentence,
    TokenLimitExceeded,
    /** Score vectors do not match `n` tokens. */
    ShapeMismatch,
    /** A label id has no entry in the label set. */
    LabelOutOfRange,
    /** Every allowed head scored NaN or -inf. */
    NoValidHead,
};

struct DependencyDecodeResult {
    DependencyDecodeStatus status = DependencyDecodeStatus::Ok;
    /** Token whose row failed; 0 for sentence-level failures. */
    size_t errorIndex = 0;
    DependencyTree tree;
};

}  // namespace ortt

#endif  // ORTT_DEPENDENCY_TYPES_H
