/*
 * TextRank over sentence-to-sentence term overlap.  Extractive and
 * dependency-free: no tokenizer, no dictionary.  Scores are normalised so the
 * best sentence is 1.0; the returned order is always document order and ties
 * break by position.  Empty / unsegmentable input returns an empty result.
 */

#ifndef ORTT_TEXT_RANK_ENGINE_H
#define ORTT_TEXT_RANK_ENGINE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ortt {

struct RankedSentence {
    std::string text;
    float score = 0;
    int32_t start = 0;
    int32_t end = 0;
};

struct TextRankOptions {
    size_t maxSentences = 3;
    /* 0 means no length budget; counted in UTF-16 code units. */
    size_t maxLength = 0;
};

struct TextRankResult {
    std::vector<RankedSentence> sentences;
    /* True when the document held more sentences than the graph cap; only the
     * leading cap-sized prefix was ranked. */
    bool truncated = false;
};

TextRankResult rankSentences(const std::string &text, const TextRankOptions &options);

}  // namespace ortt

#endif  // ORTT_TEXT_RANK_ENGINE_H
