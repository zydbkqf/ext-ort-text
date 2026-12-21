#include "rule/sentence_segmenter.h"

#include "base/sentence_break.h"
#include "base/utf8_offset.h"

namespace ortt {

std::vector<Segment> segmentText(const std::string &text) {
    const SentenceBreakResult split = splitSentences(text);
    if (split.status != SentenceBreakStatus::Ok) return {};

    const Utf16ByteIndex units(text);
    std::vector<Segment> out;
    out.reserve(split.spans.size());
    for (const SentenceSpan &span : split.spans) {
        Segment segment;
        segment.text = std::string(units.slice(span.start, span.end));
        segment.start = span.start;
        segment.end = span.end;
        out.push_back(std::move(segment));
    }
    return out;
}

}  // namespace ortt
