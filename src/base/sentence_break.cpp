#include "base/sentence_break.h"

#include <limits>
#include <string>
#include <unordered_set>

#include <utf8proc.h>

#include "base/utf8_offset.h"

namespace ortt {

namespace {

bool isSentenceTerminator(int32_t cp) {
    return cp == '.' || cp == '!' || cp == '?' ||
           cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F;
}

bool isLetter(int32_t cp) {
    const utf8proc_category_t cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
    return cat == UTF8PROC_CATEGORY_LU || cat == UTF8PROC_CATEGORY_LL ||
           cat == UTF8PROC_CATEGORY_LT || cat == UTF8PROC_CATEGORY_LM ||
           cat == UTF8PROC_CATEGORY_LO;
}

// Common English abbreviations whose trailing period is not a sentence break.
const std::unordered_set<std::string> kAbbreviations = {
    "dr",  "mr",   "mrs",  "ms",   "prof",  "sr",   "jr",   "st",
    "vs",  "etc",  "e.g", "i.e", "cf",    "fig",  "vol",  "pp",
    "u.s", "u.k",
    "no",  "amt",  "dept", "univ", "rev",   "hon",  "gov",  "lt",
    "gen", "col",  "capt", "sgt", "med",   "est",  "ave",  "blvd",
    "rd",  "co",   "inc",  "ltd", "corp",  "phd",  "ma",   "ba",
    "md",  "esp",  "approx", "al",
};

bool isDigit(int32_t cp) {
    const utf8proc_category_t cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
    return cat == UTF8PROC_CATEGORY_ND;
}

// True when the period at `dot` sits between two digits, i.e. a decimal
// point (`3.14`) rather than a sentence terminator.
bool isDecimalDot(const std::vector<Utf8CodePoint> &points, size_t dot) {
    if (dot == 0 || dot + 1 >= points.size()) return false;
    return isDigit(points[dot - 1].value) && isDigit(points[dot + 1].value);
}

// True when the period at `dot` joins two letters inside a dotted abbreviation
// (`e.g`, `U.S`): a letter directly follows the dot, so it is not a boundary.
bool isInternalDot(const std::vector<Utf8CodePoint> &points, size_t dot) {
    if (dot == 0 || dot + 1 >= points.size()) return false;
    return isLetter(points[dot - 1].value) && isLetter(points[dot + 1].value);
}

// True when the period at `dot` closes a known abbreviation, not a sentence.
// Handles both plain words (`Mr.`, `etc.`) and dotted forms (`e.g.`, `i.e.`,
// `U.S.`), whose trailing period follows an internal dot.
bool isAbbreviationDot(const std::vector<Utf8CodePoint> &points, size_t dot) {
    if (dot == 0) return false;
    size_t last = dot - 1;
    if (!isLetter(points[last].value)) return false;

    size_t first = last;
    while (first > 0) {
        const int32_t prev = points[first - 1].value;
        if (isLetter(prev)) {
            --first;
            continue;
        }
        // An internal dot between two letters stays inside the abbreviation
        // (`e.g`, `U.S`); any other separator ends the token.
        if (prev == '.' && first >= 2 && isLetter(points[first - 2].value)) {
            first -= 2;
            continue;
        }
        break;
    }

    std::string word;
    for (size_t k = first; k <= last; ++k) {
        const int32_t cp = points[k].value;
        if (cp == '.') {
            word.push_back('.');
        } else if (cp < 0x80 && ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'))) {
            word.push_back(static_cast<char>(cp >= 'A' && cp <= 'Z' ? cp - 'A' + 'a' : cp));
        } else {
            return false;
        }
    }
    return kAbbreviations.count(word) != 0;
}

// Closing quotes that trail a terminator; they belong to the current sentence
// tail instead of opening the next one.
bool isClosingQuote(int32_t cp) {
    return cp == '"' || cp == '\'' || cp == 0x2019 || cp == 0x201D ||
           cp == 0x300D || cp == 0x300F || cp == 0x00BB || cp == 0x203A;
}

// Full Unicode White_Space property: ASCII separator controls, NEL (U+0085,
// a Cc control that is not a Zs/ZL/ZP category), and every Zs/ZL/ZP separator
// category from utf8proc.
bool isWhitespace(int32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' ||
        cp == '\v' || cp == 0x0085) {
        return true;
    }
    const utf8proc_category_t cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
    return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL ||
           cat == UTF8PROC_CATEGORY_ZP;
}

}  // namespace

SentenceBreakResult splitSentences(std::string_view utf8) {
    SentenceBreakResult result;
    std::vector<Utf8CodePoint> points;
    points.reserve(utf8.size() / 3 + 1);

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
                // An abbreviation period (`Dr.`, `Mr.`) does not close the
                // sentence; keep scanning the token that follows it.
                if (points[i].value == '.' &&
                    (isInternalDot(points, i) || isAbbreviationDot(points, i) ||
                     isDecimalDot(points, i))) {
                    endIdx = i;
                    ++i;
                    continue;
                }
                closed = true;
                endIdx = i;
                ++i;
                // Absorb the whole trailing run of further terminators and
                // closing quotes into this sentence; they must not open a new
                // bare-punctuation sentence.
                while (i < points.size() &&
                       (isSentenceTerminator(points[i].value) || isClosingQuote(points[i].value))) {
                    endIdx = i;
                    ++i;
                }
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
