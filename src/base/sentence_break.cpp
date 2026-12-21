#include "base/sentence_break.h"

#include <limits>

#include "base/utf8_offset.h"

namespace ortt {

namespace {

bool isSentenceTerminator(int32_t cp) {
    return cp == '.' || cp == '!' || cp == '?' ||
           cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F;
}

// P0 whitespace subset: ASCII separators plus the common Unicode spaces.  Full
// Unicode White_Space property handling (utf8proc) is a P1 addition; other
// space separators are treated as ordinary characters.
bool isWhitespace(int32_t cp) {
    switch (cp) {
        case ' ':
        case '\t':
        case '\n':
        case '\r':
        case '\f':
        case '\v':
        case 0x00A0:  // NBSP
        case 0x202F:  // narrow no-break space
        case 0x205F:  // medium mathematical space
        case 0x3000:  // ideographic space
        case 0xFEFF:  // BOM / zero-width no-break space
            return true;
        default:
            return cp >= 0x2000 && cp <= 0x200A;  // en quad .. hair space
    }
}

}  // namespace

SentenceBreakResult splitSentences(std::string_view utf8) {
    SentenceBreakResult result;
    std::vector<Utf8CodePoint> points;
    points.reserve(utf8.size());

    size_t byte = 0;
    int32_t utf16 = 0;
    size_t errorByte = 0;
    while (byte < utf8.size()) {
        Utf8CodePoint cp;
        if (!nextUtf8CodePoint(utf8, byte, cp, utf16, &errorByte)) {
            result.status = SentenceBreakStatus::InvalidUtf8;
            result.errorByte = errorByte;
            return result;
        }
        const int32_t width = cp.utf16End - cp.utf16Start;
        if (utf16 > std::numeric_limits<int32_t>::max() - width) {
            result.status = SentenceBreakStatus::OffsetOverflow;
            result.errorByte = cp.byteStart;
            return result;
        }
        points.push_back(cp);
        utf16 = cp.utf16End;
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
