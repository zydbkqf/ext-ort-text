/*
 * Rule-based word splitter shared by the rule engines.  Letters, marks and
 * numbers (all Unicode letter, mark and number categories via utf8proc) join
 * a word; CJK ideographs are single-character tokens.  Spans are UTF-16 code
 * units against the original text.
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

/* True when the span contains at least one Unicode letter, mark, number or CJK
 * ideograph; false for a pure punctuation / whitespace span. An invalid UTF-8
 * span is treated as non-word. */
bool containsWordChar(std::string_view utf8);

}  // namespace ortt

#endif  // ORTT_WORD_SPLITTER_H
