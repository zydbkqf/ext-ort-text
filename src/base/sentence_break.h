/*
 * Sentence segmentation for the rule engines.  Splits on sentence-ending
 * punctuation (ASCII and full-width).  The built-in English abbreviation
 * table splits into two kinds: title/connector abbreviations (`Mr.`, `e.g.`,
 * `U.S.`) never close a sentence; discourse abbreviations (`etc.`, `Inc.`,
 * `Ph.D.`) close only when the following word starts with a capital letter.
 * Spans are UTF-16 code units of the original string; inter-sentence whitespace
 * is not part of any span.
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
