/*
 * Extended grapheme cluster boundaries (UAX #29) over UTF-8, expressed as
 * UTF-16 code-unit offsets.  Language detection counts visible characters
 * for its `minLength` gate.
 */

#ifndef ORTT_GRAPHEME_H
#define ORTT_GRAPHEME_H

#include <cstdint>
#include <string_view>
#include <vector>

namespace ortt {

/* Revision of the boundary rules, reported in detection provenance so a
 * `minLength` result is reproducible. */
inline constexpr const char *kGraphemeRevision = "unicode-18.0.0";

enum class GraphemeStatus {
    Ok,
    InvalidUtf8,
    OffsetOverflow,
};

struct GraphemeBoundaries {
    GraphemeStatus status = GraphemeStatus::Ok;
    size_t errorByte = 0;
    std::vector<int32_t> offsets;
};

GraphemeBoundaries graphemeBoundaries(std::string_view utf8);

/* Number of extended grapheme clusters; -1 when the input is not well-formed
 * UTF-8 (callers validate first). */
int64_t graphemeCount(std::string_view utf8);

}  // namespace ortt

#endif  // ORTT_GRAPHEME_H
