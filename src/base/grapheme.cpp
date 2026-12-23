#include "base/grapheme.h"

#include <algorithm>
#include <limits>

#include <utf8proc.h>

namespace ortt {
namespace {

int32_t utf16Units(utf8proc_int32_t cp) { return cp >= 0x10000 ? 2 : 1; }

GraphemeBoundaries fail(GraphemeStatus status, size_t byte) {
    GraphemeBoundaries out;
    out.status = status;
    out.errorByte = byte;
    return out;
}

}  // namespace

GraphemeBoundaries graphemeBoundaries(std::string_view utf8) {
    GraphemeBoundaries out;
    out.offsets.push_back(0);
    if (utf8.empty()) return out;

    const auto *bytes = reinterpret_cast<const utf8proc_uint8_t *>(utf8.data());
    const auto total = static_cast<utf8proc_ssize_t>(utf8.size());
    int64_t utf16 = 0;
    utf8proc_int32_t prev = -1;
    int32_t state = 0;
    size_t pos = 0;

    while (pos < utf8.size()) {
        utf8proc_int32_t cp = 0;
        const utf8proc_ssize_t step =
            utf8proc_iterate(bytes + pos, total - static_cast<utf8proc_ssize_t>(pos), &cp);
        if (step < 0) return fail(GraphemeStatus::InvalidUtf8, pos);

        if (prev >= 0 && utf8proc_grapheme_break_stateful(prev, cp, &state)) {
            out.offsets.push_back(static_cast<int32_t>(utf16));
            state = 0;
        }
        prev = cp;
        utf16 += utf16Units(cp);
        if (utf16 > std::numeric_limits<int32_t>::max()) {
            return fail(GraphemeStatus::OffsetOverflow, pos);
        }
        pos += static_cast<size_t>(step);
    }

    out.offsets.push_back(static_cast<int32_t>(utf16));
    return out;
}

int64_t graphemeCount(std::string_view utf8) {
    const GraphemeBoundaries boundaries = graphemeBoundaries(utf8);
    if (boundaries.status != GraphemeStatus::Ok) return -1;
    return static_cast<int64_t>(boundaries.offsets.size()) - 1;
}

}  // namespace ortt
