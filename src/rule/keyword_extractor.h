/*
 * Keyword extraction on top of the rule splitter.  P0 is single-document:
 * candidates are split words, scored by normalised within-call frequency.  The
 * cross-document TF-IDF graph and the stopword bundles are P1 additions.
 */

#ifndef ORTT_KEYWORD_EXTRACTOR_H
#define ORTT_KEYWORD_EXTRACTOR_H

#include <cstdint>
#include <string>
#include <vector>

namespace ortt {

struct KeywordCandidate {
    std::string keyword;
    float score = 0;
    int32_t start = 0;
    int32_t end = 0;
    int64_t frequency = 0;
};

struct KeywordOptions {
    size_t topK = 10;
};

std::vector<KeywordCandidate> extractKeywords(const std::string &text, const KeywordOptions &options);

}  // namespace ortt

#endif  // ORTT_KEYWORD_EXTRACTOR_H
