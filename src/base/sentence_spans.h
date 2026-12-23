/*
 * Validation for caller-supplied sentence spans.  `detectSentences()` takes the
 * segmentation from the caller, so the spans arrive unchecked; the result is
 * published as the exact text slice, so a span that does not describe a real
 * slice of the input is rejected rather than snapped.
 */

#ifndef ORTT_SENTENCE_SPANS_H
#define ORTT_SENTENCE_SPANS_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ortt {

/* One half-open UTF-16 span, same unit as the tokenizer offsets. */
struct SentenceSpanIn {
    int32_t start = 0;
    int32_t end = 0;
};

enum class SpanCheckError {
    Ok,
    Reversed,
    Empty,
    OutOfRange,
    Overlap,
    BoundaryInsideCodePoint,
};

struct SpanCheck {
    SpanCheckError error = SpanCheckError::Ok;
    size_t index = 0;
    int32_t offset = 0;

    std::string detail() const;
};

SpanCheck checkSentenceSpans(const std::vector<SentenceSpanIn> &spans, std::string_view utf8);

}  // namespace ortt

#endif  // ORTT_SENTENCE_SPANS_H
