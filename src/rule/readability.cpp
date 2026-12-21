#include "rule/readability.h"

#include <algorithm>
#include <cctype>
#include <cmath>

#include "base/utf8_offset.h"
#include "text_error.h"

namespace ortt {

namespace {

bool isAsciiLetter(char c) {
    const auto uch = static_cast<unsigned char>(c);
    return (uch >= 'a' && uch <= 'z') || (uch >= 'A' && uch <= 'Z');
}

bool isAsciiDigit(char c) { return c >= '0' && c <= '9'; }

bool isAsciiVowel(char c) {
    switch (static_cast<char>(std::tolower(static_cast<unsigned char>(c)))) {
        case 'a':
        case 'e':
        case 'i':
        case 'o':
        case 'u':
        case 'y': return true;
        default: return false;
    }
}

std::string asciiLower(std::string_view value) {
    std::string lower;
    lower.reserve(value.size());
    for (char c : value) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return lower;
}

std::string trim(std::string_view value) {
    size_t start = 0;
    size_t end = value.size();
    while (start < end && std::isspace(static_cast<unsigned char>(value[start])) != 0) ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) --end;
    return std::string(value.substr(start, end - start));
}

int64_t codePointCount(std::string_view utf8, bool excludeLineBreaks) {
    int64_t count = 0;
    size_t byte = 0;
    size_t errorByte = 0;
    while (byte < utf8.size()) {
        Utf8CodePoint cp;
        if (!nextUtf8CodePoint(utf8, byte, cp, 0, &errorByte)) break;
        if (excludeLineBreaks && (cp.value == 0x000A || cp.value == 0x000D)) continue;
        ++count;
    }
    return count;
}

/* Alphabetic code points only (ASCII letters).  Punctuation, digits, spaces and
 * other non-letters are excluded; this is the `L` of Coleman–Liau, not the
 * character count. */
int64_t countLetters(std::string_view utf8) {
    int64_t count = 0;
    size_t byte = 0;
    size_t errorByte = 0;
    while (byte < utf8.size()) {
        Utf8CodePoint cp;
        if (!nextUtf8CodePoint(utf8, byte, cp, 0, &errorByte)) break;
        const bool lower = cp.value >= 'a' && cp.value <= 'z';
        const bool upper = cp.value >= 'A' && cp.value <= 'Z';
        if (lower || upper) ++count;
    }
    return count;
}

std::optional<double> ratio(double numerator, double denominator) {
    if (denominator == 0.0 || !std::isfinite(denominator) || !std::isfinite(numerator)) {
        return std::nullopt;
    }
    return numerator / denominator;
}

ReadabilityMetric makeMetric(std::optional<double> value, const char *unit) {
    if (value.has_value() && *value == 0.0) *value = 0.0;  // normalise -0 to +0
    return ReadabilityMetric{value, unit};
}

}  // namespace

SyllableDictStatus SyllableCounter::loadDictionary(std::string_view bytes) {
    if (validateUtf8(bytes) != OffsetMapStatus::Ok) return SyllableDictStatus::InvalidUtf8;

    std::map<std::string, int> parsed;
    size_t pos = 0;
    while (pos <= bytes.size()) {
        const size_t newline = bytes.find('\n', pos);
        const size_t end = newline == std::string_view::npos ? bytes.size() : newline;
        std::string line = trim(bytes.substr(pos, end - pos));
        pos = end + 1;
        if (line.empty() || line[0] == '#') continue;

        const size_t tab = line.find('\t');
        if (tab == std::string::npos) return SyllableDictStatus::InvalidLine;
        const std::string word = trim(std::string_view(line).substr(0, tab));
        const std::string countText = trim(std::string_view(line).substr(tab + 1));
        if (word.empty() || countText.empty()) return SyllableDictStatus::InvalidLine;

        int count = 0;
        for (char c : countText) {
            if (!isAsciiDigit(c)) return SyllableDictStatus::InvalidCount;
            const int digit = c - '0';
            // Check before the multiply so a runaway digit string cannot wrap
            // before the >64 bound is tested.
            if (count > (64 - digit) / 10) return SyllableDictStatus::InvalidCount;
            count = count * 10 + digit;
        }
        if (count <= 0) return SyllableDictStatus::InvalidCount;

        const std::string key = asciiLower(word);
        if (!parsed.emplace(key, count).second) return SyllableDictStatus::DuplicateEntry;
    }
    dictionary_ = std::move(parsed);
    return SyllableDictStatus::Ok;
}

int SyllableCounter::countByRule(std::string_view segment) const {
    int groups = 0;
    bool previousVowel = false;
    bool hasLetter = false;
    for (char c : segment) {
        if (!isAsciiLetter(c)) {
            previousVowel = false;
            continue;
        }
        hasLetter = true;
        const bool vowel = isAsciiVowel(c);
        if (vowel && !previousVowel) ++groups;
        previousVowel = vowel;
    }
    if (!hasLetter) return 0;

    const std::string lower = asciiLower(segment);
    if (lower.size() > 2 && groups > 1 && lower.back() == 'e') --groups;
    if (lower.size() >= 2 && lower.compare(lower.size() - 2, 2, "le") == 0) ++groups;
    return std::max(groups, 1);
}

int SyllableCounter::count(const std::string &token) const {
    const auto exact = dictionary_.find(asciiLower(token));
    if (exact != dictionary_.end()) return exact->second;

    const auto countSegment = [this](std::string_view segment) {
        if (segment.empty()) return 0;
        const auto hit = dictionary_.find(asciiLower(segment));
        if (hit != dictionary_.end()) return hit->second;
        if (isAsciiDigit(segment[0]) &&
            std::all_of(segment.begin(), segment.end(), isAsciiDigit)) {
            return 0;
        }
        return countByRule(segment);
    };

    int total = 0;
    size_t segmentStart = 0;
    size_t byte = 0;
    while (byte < token.size()) {
        const bool asciiApostrophe = token[byte] == '\'';
        const bool typographicApostrophe = token.compare(byte, 3, "\xE2\x80\x99") == 0;
        if (!asciiApostrophe && !typographicApostrophe) {
            ++byte;
            continue;
        }
        total += countSegment(std::string_view(token).substr(segmentStart, byte - segmentStart));
        byte += asciiApostrophe ? 1 : 3;
        segmentStart = byte;
    }
    total += countSegment(std::string_view(token).substr(segmentStart));
    return total;
}

ReadabilityMetrics computeReadability(std::string_view utf8, const std::vector<std::string> &words,
                                      int32_t sentenceCount, const SyllableCounter &syllables) {
    const double C = static_cast<double>(codePointCount(utf8, true));
    const double L = static_cast<double>(countLetters(utf8));
    const double S = static_cast<double>(sentenceCount);

    double W = static_cast<double>(words.size());
    double Y = 0.0;
    int64_t wordCodePoints = 0;
    for (const auto &word : words) {
        wordCodePoints += codePointCount(word, false);
        Y += syllables.count(word);
    }

    ReadabilityMetrics metrics;
    metrics.emplace_back("characterCount", makeMetric(static_cast<double>(C), "characters"));
    metrics.emplace_back("letterCount", makeMetric(static_cast<double>(L), "letters"));
    metrics.emplace_back("wordCount", makeMetric(W, "words"));
    metrics.emplace_back("sentenceCount", makeMetric(S, "sentences"));
    metrics.emplace_back("avgSentenceLength", makeMetric(ratio(W, S), "words"));
    metrics.emplace_back("avgWordLength", makeMetric(ratio(static_cast<double>(wordCodePoints), W), "characters"));
    metrics.emplace_back("syllableCount", makeMetric(Y, "syllables"));

    const bool formulas = W > 0.0 && S > 0.0;
    if (formulas) {
        const double WdivS = W / S;
        const double YdivW = Y / W;
        const double CdivW = C / W;
        const double LdivW = L / W;
        const double SdivW = S / W;
        metrics.emplace_back("fleschReadingEase",
                             makeMetric(206.835 - 1.015 * WdivS - 84.6 * YdivW, "score"));
        metrics.emplace_back("fleschKincaidGrade",
                             makeMetric(0.39 * WdivS + 11.8 * YdivW - 15.59, "grade"));
        metrics.emplace_back("colemanLiauIndex",
                             makeMetric(0.0588 * LdivW * 100.0 - 0.296 * SdivW * 100.0 - 15.8, "grade"));
        metrics.emplace_back("automatedReadabilityIndex",
                             makeMetric(4.71 * CdivW + 0.5 * WdivS - 21.43, "grade"));
    } else {
        metrics.emplace_back("fleschReadingEase", makeMetric(std::nullopt, "score"));
        metrics.emplace_back("fleschKincaidGrade", makeMetric(std::nullopt, "grade"));
        metrics.emplace_back("colemanLiauIndex", makeMetric(std::nullopt, "grade"));
        metrics.emplace_back("automatedReadabilityIndex", makeMetric(std::nullopt, "grade"));
    }

    return metrics;
}

}  // namespace ortt
