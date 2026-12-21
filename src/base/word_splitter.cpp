#include "base/word_splitter.h"

#include <limits>

namespace ortt {

namespace {

struct CodePoint {
    int32_t value = 0;
    size_t byteStart = 0;
    size_t byteEnd = 0;
    int32_t utf16Start = 0;
    int32_t utf16End = 0;
};

bool isAsciiWord(int32_t cp) {
    return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
           (cp >= '0' && cp <= '9');
}

bool isCjkIdeograph(int32_t cp) {
    return cp >= 0x4E00 && cp <= 0x9FFF;
}

bool isWordCodePoint(int32_t cp) { return isAsciiWord(cp) || isCjkIdeograph(cp); }

bool isApostrophe(int32_t cp) { return cp == 0x0027 || cp == 0x2019; }

int32_t utf16Width(int32_t cp) { return cp > 0xFFFF ? 2 : 1; }

}  // namespace

WordSplitResult splitWords(std::string_view utf8) {
    WordSplitResult result;
    std::vector<CodePoint> points;
    points.reserve(utf8.size());

    size_t byte = 0;
    int32_t utf16 = 0;
    while (byte < utf8.size()) {
        const unsigned char lead = static_cast<unsigned char>(utf8[byte]);
        int len;
        if (lead < 0x80) len = 1;
        else if (lead < 0xE0) len = 2;
        else if (lead < 0xF0) len = 3;
        else if (lead < 0xF5) len = 4;
        else {
            result.status = WordSplitStatus::InvalidUtf8;
            result.errorByte = byte;
            return result;
        }
        if (byte + static_cast<size_t>(len) > utf8.size()) {
            result.status = WordSplitStatus::InvalidUtf8;
            result.errorByte = byte;
            return result;
        }
        int32_t cp = 0;
        for (int i = 1; i < len; ++i) {
            if ((static_cast<unsigned char>(utf8[byte + i]) & 0xC0) != 0x80) {
                result.status = WordSplitStatus::InvalidUtf8;
                result.errorByte = byte;
                return result;
            }
        }
        if (len == 1) {
            cp = lead;
        } else {
            cp = lead & static_cast<unsigned char>(len == 2 ? 0x1F : len == 3 ? 0x0F : 0x07);
            for (int i = 1; i < len; ++i) {
                cp = (cp << 6) | (static_cast<unsigned char>(utf8[byte + i]) & 0x3F);
            }
        }

        const int32_t width = utf16Width(cp);
        if (utf16 > std::numeric_limits<int32_t>::max() - width) {
            result.status = WordSplitStatus::OffsetOverflow;
            result.errorByte = byte;
            return result;
        }
        points.push_back(CodePoint{cp, byte, byte + static_cast<size_t>(len), utf16, utf16 + width});
        byte += static_cast<size_t>(len);
        utf16 += width;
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
            const CodePoint &next = points[end + 1];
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
            const CodePoint &p = points[start];
            result.tokens.push_back(WordToken{
                std::string(utf8.substr(p.byteStart, p.byteEnd - p.byteStart)),
                p.utf16Start, p.utf16End});
            index = start + 1;
            continue;
        }
        const CodePoint &first = points[start];
        const CodePoint &last = points[end];
        result.tokens.push_back(WordToken{
            std::string(utf8.substr(first.byteStart, last.byteEnd - first.byteStart)),
            first.utf16Start, last.utf16End});
        index = end + 1;
    }
    return result;
}

}  // namespace ortt
