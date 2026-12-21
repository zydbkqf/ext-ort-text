/*
 * English readability counts and formulas.  The syllable counter falls back to
 * a frozen vowel-group rule unless an optional `word<TAB>count` table overrides
 * a headword.  Chinese segmentation and auto language detection are later
 * slices; this slice only serves English with rule word splitting.
 */

#ifndef ORTT_READABILITY_H
#define ORTT_READABILITY_H

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ortt {

enum class SyllableDictStatus {
    Ok,
    InvalidUtf8,
    InvalidLine,
    InvalidCount,
    DuplicateEntry,
};

class SyllableCounter {
public:
    SyllableDictStatus loadDictionary(std::string_view bytes);

    /* Counts one word token; pure numbers contribute 0; apostrophe segments are
     * counted separately; a dictionary hit wins over the rule. */
    int count(const std::string &token) const;

private:
    int countByRule(std::string_view segment) const;
    std::map<std::string, int> dictionary_;
};

struct ReadabilityMetric {
    std::optional<double> value;
    std::string unit;
};

using ReadabilityMetrics = std::vector<std::pair<std::string, ReadabilityMetric>>;

/* Applies the frozen formulas over one shared set of counts. Never returns
 * NaN, Inf or -0.  `characterCount` counts every code point except CR/LF
 * (spaces, punctuation and digits included); `letterCount` counts ASCII letters
 * only, which is the Coleman–Liau `L`; `avgWordLength` averages in-word code
 * points. */
ReadabilityMetrics computeReadability(std::string_view utf8, const std::vector<std::string> &words,
                                      int32_t sentenceCount, const SyllableCounter &syllables);

}  // namespace ortt

#endif  // ORTT_READABILITY_H
