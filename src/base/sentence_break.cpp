#include "base/sentence_break.h"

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

bool isSentenceTerminator(int32_t cp) {
    return cp == '.' || cp == '!' || cp == '?' ||
           cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F;
}

bool isWhitespace(int32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
           cp == '\f' || cp == '\v';
}

}  // namespace

SentenceBreakResult splitSentences(std::string_view utf8) {
    SentenceBreakResult result;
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
            result.status = SentenceBreakStatus::InvalidUtf8;
            result.errorByte = byte;
            return result;
        }
        if (byte + static_cast<size_t>(len) > utf8.size()) {
            result.status = SentenceBreakStatus::InvalidUtf8;
            result.errorByte = byte;
            return result;
        }
        for (int i = 1; i < len; ++i) {
            if ((static_cast<unsigned char>(utf8[byte + i]) & 0xC0) != 0x80) {
                result.status = SentenceBreakStatus::InvalidUtf8;
                result.errorByte = byte;
                return result;
            }
        }
        int32_t cp = 0;
        if (len == 1) {
            cp = lead;
        } else {
            cp = lead & static_cast<unsigned char>(len == 2 ? 0x1F : len == 3 ? 0x0F : 0x07);
            for (int i = 1; i < len; ++i) {
                cp = (cp << 6) | (static_cast<unsigned char>(utf8[byte + i]) & 0x3F);
            }
        }

        const int32_t width = cp > 0xFFFF ? 2 : 1;
        if (utf16 > std::numeric_limits<int32_t>::max() - width) {
            result.status = SentenceBreakStatus::OffsetOverflow;
            result.errorByte = byte;
            return result;
        }
        points.push_back(CodePoint{cp, byte, byte + static_cast<size_t>(len), utf16, utf16 + width});
        byte += static_cast<size_t>(len);
        utf16 += width;
    }

    size_t i = 0;
    while (i < points.size()) {
        while (i < points.size() && isWhitespace(points[i].value)) ++i;
        if (i >= points.size()) break;
        size_t startIdx = i;
        size_t endIdx = i;
        bool closed = false;
        while (i < points.size()) {
            if (isSentenceTerminator(points[i].value)) {
                endIdx = i;
                closed = true;
                ++i;
                break;
            }
            endIdx = i;
            ++i;
        }
        if (!closed && endIdx == startIdx) {
            // A lone trailing token with no terminator still forms a sentence.
        }
        result.spans.push_back(SentenceSpan{points[startIdx].utf16Start, points[endIdx].utf16End});
    }
    return result;
}

}  // namespace ortt
