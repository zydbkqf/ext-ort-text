#include "base/word_splitter.h"

#include <limits>

#include "base/utf8_offset.h"

namespace ortt {

namespace {

bool isAsciiWord(int32_t cp) {
    return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
           (cp >= '0' && cp <= '9');
}

bool isCjkIdeograph(int32_t cp) {
    return cp >= 0x4E00 && cp <= 0x9FFF;
}

bool isWordCodePoint(int32_t cp) { return isAsciiWord(cp) || isCjkIdeograph(cp); }

bool isApostrophe(int32_t cp) { return cp == 0x0027 || cp == 0x2019; }

}  // namespace

WordSplitResult splitWords(std::string_view utf8) {
    WordSplitResult result;
    std::vector<Utf8CodePoint> points;
    points.reserve(utf8.size());

    size_t byte = 0;
    int32_t utf16 = 0;
    size_t errorByte = 0;
    while (byte < utf8.size()) {
        Utf8CodePoint cp;
        if (!nextUtf8CodePoint(utf8, byte, cp, utf16, &errorByte)) {
            result.status = WordSplitStatus::InvalidUtf8;
            result.errorByte = errorByte;
            return result;
        }
        const int32_t width = cp.utf16End - cp.utf16Start;
        if (utf16 > std::numeric_limits<int32_t>::max() - width) {
            result.status = WordSplitStatus::OffsetOverflow;
            result.errorByte = cp.byteStart;
            return result;
        }
        points.push_back(cp);
        utf16 = cp.utf16End;
    }

    size_t index = 0;
    while (index < points.size()) {
        if (!isWordCodePoint(points[index].value)) {
            ++index;
            continue;
        }
        size_t start = index;
        size_t end = index;
        while (end + 1 < points.size()) {
            const Utf8CodePoint &next = points[end + 1];
            if (isWordCodePoint(next.value)) {
                ++end;
                continue;
            }
            // Apostrophe keeps joining only when both sides are word chars.
            if (isApostrophe(next.value) && end + 2 < points.size() &&
                isWordCodePoint(points[end + 2].value)) {
                end += 2;
                continue;
            }
            break;
        }
        // CJK ideographs are single-character tokens in P0.
        if (isCjkIdeograph(points[start].value)) {
            const Utf8CodePoint &p = points[start];
            result.tokens.push_back(WordToken{
                std::string(utf8.substr(p.byteStart, p.byteEnd - p.byteStart)),
                p.utf16Start, p.utf16End});
            index = start + 1;
            continue;
        }
        const Utf8CodePoint &first = points[start];
        const Utf8CodePoint &last = points[end];
        result.tokens.push_back(WordToken{
            std::string(utf8.substr(first.byteStart, last.byteEnd - first.byteStart)),
            first.utf16Start, last.utf16End});
        index = end + 1;
    }
    return result;
}

}  // namespace ortt
