/*
 * Sentence segmentation for the rule engines.  Splits on sentence-ending
 * punctuation (ASCII and full-width); a built-in English abbreviation list
 * keeps `Dr.` / `Mr.` periods from opening a new sentence.  Spans are UTF-16
 * code units of the original string; inter-sentence whitespace is not part of
 * any span.
 */

#ifndef ORTT_SENTENCE_BREAK_H
#define ORTT_SENTENCE_BREAK_H

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ortt {

enum class SentenceBreakStatus { Ok, InvalidUtf8, OffsetOverflow };

struct SentenceSpan {
    int32_t start = -1;
    int32_t end = -1;
};

struct SentenceBreakResult {
    SentenceBreakStatus status = SentenceBreakStatus::Ok;
    size_t errorByte = 0;
    std::vector<SentenceSpan> spans;
};

SentenceBreakResult splitSentences(std::string_view utf8);

}  // namespace ortt

#endif  // ORTT_SENTENCE_BREAK_H
