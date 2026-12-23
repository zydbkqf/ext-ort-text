/*
 * Sentence segmentation rule engine.  Wraps the base sentence breaker and
 * resolves each span to its UTF-8 slice; inter-sentence whitespace is excluded.
 */

#ifndef ORTT_SENTENCE_SEGMENTER_H
#define ORTT_SENTENCE_SEGMENTER_H

#include <cstdint>
#include <string>
#include <vector>

namespace ortt {

struct Segment {
    std::string text;
    int32_t start = 0;
    int32_t end = 0;
};

std::vector<Segment> segmentText(const std::string &text);

/* Builtin abbreviation-table languages, primary BCP-47 tags only. */
std::vector<std::string> availableBuiltinLanguages();

}  // namespace ortt

#endif  // ORTT_SENTENCE_SEGMENTER_H
