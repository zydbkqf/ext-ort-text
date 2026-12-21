/*
 * Rule-based word splitter shared by the rule engines.  P0 covers ASCII
 * letters/digits as one word and CJK ideographs as single-character tokens;
 * full Unicode letter/number/mark categories (utf8proc) are a P1 addition.
 * Spans are UTF-16 code units against the original text.
 */

#ifndef ORTT_WORD_SPLITTER_H
#define ORTT_WORD_SPLITTER_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ortt {

struct WordToken {
    std::string text;
    int32_t start = -1;
    int32_t end = -1;
};

enum class WordSplitStatus { Ok, InvalidUtf8, OffsetOverflow };

struct WordSplitResult {
    WordSplitStatus status = WordSplitStatus::Ok;
    size_t errorByte = 0;
    std::vector<WordToken> tokens;
};

WordSplitResult splitWords(std::string_view utf8);

}  // namespace ortt

#endif  // ORTT_WORD_SPLITTER_H
