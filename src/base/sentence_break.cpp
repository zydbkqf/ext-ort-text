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

enum class AbbrevKind { None, Title, Discourse };

// A. Title / connector abbreviations: the trailing period never ends the
// sentence. The token necessarily carries its complement (person, proper name,
// number, exemplar), so whatever follows belongs to this sentence. U.S./U.K.
// and St. are kept here for v1: their proper-name modifier usage is frequent
// and a false break costs more than merging a trailing standalone mention.
// Keys keep their internal dots (`u.s`, `e.g`, `ph.d`), so a plain word that
// happens to share the stripped letters (`us`, `ma`) does not collide with a
// dotted abbreviation. The dot-less spellings (`eg`, `ie`, `uk`, `phd`,
// `ba`, `md`) are added back only where they do not collide with a common
// plain word; `us` and `ma` stay dotted-only.
const std::unordered_set<std::string> kTitleAbbreviations = {
    "mr",    "mrs",  "ms",    "dr",     "prof", "sr",    "jr",   "st",
    "rev",   "hon",  "gov",   "lt",     "gen",  "col",   "capt", "sgt",
    "messrs", "vs",   "cf",
    "e.g",   "i.e",  "u.s",   "u.k",
    "eg",    "ie",   "uk",
    "no",    "fig",  "vol",   "pp",
};

// B. Discourse abbreviations: the token can finish a sentence. Whether its
// period is a boundary depends on what follows it.
const std::unordered_set<std::string> kDiscourseAbbreviations = {
    "etc",   "al",   "approx", "dept", "univ", "est",  "esp",  "med",
    "amt",   "inc",  "ltd",    "corp", "co",   "ph.d", "m.a",  "b.a",
    "m.d",   "ave",  "blvd",   "rd",
    "phd",   "ba",   "md",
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

// Extract the token ending at `dot - 1` (crossing internal dots in `e.g`,
// `U.S`) as a lowercased ASCII/dotted word. Returns false if the token is not
// a plain ASCII letter/dotted abbreviation.
bool abbrevWord(const std::vector<Utf8CodePoint> &points, size_t dot, std::string &word) {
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

    word.clear();
    for (size_t k = first; k <= last; ++k) {
        const int32_t cp = points[k].value;
        if (cp == '.') { word.push_back('.'); continue; }
        if (cp < 0x80 && ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'))) {
            word.push_back(static_cast<char>(cp >= 'A' && cp <= 'Z' ? cp - 'A' + 'a' : cp));
        } else {
            return false;
        }
    }
    return true;
}

// Classifies the period at `dot` against the two abbreviation tables; None
// when it is not a recognized abbreviation.
AbbrevKind classifyAbbreviationDot(const std::vector<Utf8CodePoint> &points, size_t dot) {
    std::string word;
    if (!abbrevWord(points, dot, word)) return AbbrevKind::None;
    if (kTitleAbbreviations.count(word)) return AbbrevKind::Title;
    if (kDiscourseAbbreviations.count(word)) return AbbrevKind::Discourse;
    return AbbrevKind::None;
}

// Closing quotes that trail a terminator; they belong to the current sentence
// tail instead of opening the next one.
bool isClosingQuote(int32_t cp) {
    return cp == '"' || cp == '\'' || cp == 0x2019 || cp == 0x201D ||
           cp == 0x300D || cp == 0x300F || cp == 0x00BB || cp == 0x203A;
}

bool isClosingParen(int32_t cp) {
    return cp == ')' || cp == ']' || cp == '}' || cp == 0xFF09 ||
           cp == 0xFF3D || cp == 0xFF5D;
}

// Opening quotes/brackets that may frame the sentence after an abbreviation
// period (`etc. "Next..."`, `etc. (Next...)`); skipped when probing the next
// real word.
bool isOpeningQuote(int32_t cp) {
    return cp == '"' || cp == '\'' || cp == 0x201C || cp == 0x2018 ||
           cp == 0x300C || cp == 0x300E || cp == 0x00AB || cp == 0x2039;
}

bool isOpeningParen(int32_t cp) {
    return cp == '(' || cp == '[' || cp == '{' || cp == 0xFF08 ||
           cp == 0xFF3B || cp == 0xFF5B;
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

// After an abbreviation period, skip whitespace and any opening/closing quote
// or bracket framing the next sentence; true when the next real code point
// starts a capitalized word (Lu/Lt), which reads as a fresh sentence rather
// than a continuation. A trailing period with nothing after it returns false,
// so a sentence-ending discourse abbreviation does not split into a bare
// fragment.
bool looksLikeSentenceStart(const std::vector<Utf8CodePoint> &points, size_t dot) {
    size_t j = dot + 1;
    while (j < points.size()) {
        const int32_t cp = points[j].value;
        if (isWhitespace(cp) || isClosingQuote(cp) || isClosingParen(cp) ||
            isOpeningQuote(cp) || isOpeningParen(cp)) {
            ++j;
            continue;
        }
        const utf8proc_category_t cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
        return cat == UTF8PROC_CATEGORY_LU || cat == UTF8PROC_CATEGORY_LT;
    }
    return false;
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
                if (points[i].value == '.') {
                    // Internal/decimal dots never close the sentence.
                    if (isInternalDot(points, i) || isDecimalDot(points, i)) {
                        endIdx = i;
                        ++i;
                        continue;
                    }
                    const AbbrevKind kind = classifyAbbreviationDot(points, i);
                    // Title/connector abbreviations never close the sentence.
                    // A discourse abbreviation closes only when what follows
                    // looks like a fresh capitalized sentence.
                    if (kind == AbbrevKind::Title ||
                        (kind == AbbrevKind::Discourse &&
                         !looksLikeSentenceStart(points, i))) {
                        endIdx = i;
                        ++i;
                        continue;
                    }
                }
                closed = true;
                endIdx = i;
                ++i;
                // Absorb the whole trailing run of further terminators and
                // closing quotes/brackets into this sentence; they must not
                // open a new bare-punctuation sentence.
                while (i < points.size() &&
                       (isSentenceTerminator(points[i].value) || isClosingQuote(points[i].value) ||
                        isClosingParen(points[i].value))) {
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
