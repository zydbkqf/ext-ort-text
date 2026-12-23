#include "base/utf8_offset.h"

#include <algorithm>
#include <limits>

#include <utf8proc.h>

namespace ortt {

namespace {

int sequenceLength(unsigned char lead) {
    if (lead < 0x80) return 1;
    if (lead < 0xC2) return 0;
    if (lead < 0xE0) return 2;
    if (lead < 0xF0) return 3;
    if (lead < 0xF5) return 4;
    return 0;
}

OffsetMapStatus validateAt(std::string_view utf8, size_t pos, int len, size_t *errorByte) {
    const auto lead = static_cast<unsigned char>(utf8[pos]);
    if (pos + static_cast<size_t>(len) > utf8.size()) {
        *errorByte = pos;
        return OffsetMapStatus::InvalidUtf8;
    }
    for (int i = 1; i < len; ++i) {
        if ((static_cast<unsigned char>(utf8[pos + i]) & 0xC0) != 0x80) {
            *errorByte = pos;
            return OffsetMapStatus::InvalidUtf8;
        }
    }
    if (len == 3) {
        const auto b1 = static_cast<unsigned char>(utf8[pos + 1]);
        if (lead == 0xE0 && b1 < 0xA0) { *errorByte = pos; return OffsetMapStatus::InvalidUtf8; }
        if (lead == 0xED && b1 >= 0xA0) { *errorByte = pos; return OffsetMapStatus::InvalidUtf8; }
    }
    if (len == 4) {
        const auto b1 = static_cast<unsigned char>(utf8[pos + 1]);
        if (lead == 0xF0 && b1 < 0x90) { *errorByte = pos; return OffsetMapStatus::InvalidUtf8; }
        if (lead == 0xF4 && b1 >= 0x90) { *errorByte = pos; return OffsetMapStatus::InvalidUtf8; }
    }
    return OffsetMapStatus::Ok;
}

}  // namespace

OffsetMapStatus validateUtf8(std::string_view utf8, size_t *errorByte) {
    size_t local = 0;
    size_t *out = errorByte ? errorByte : &local;
    for (size_t pos = 0; pos < utf8.size();) {
        const int len = sequenceLength(static_cast<unsigned char>(utf8[pos]));
        if (len == 0) {
            *out = pos;
            return OffsetMapStatus::InvalidUtf8;
        }
        if (validateAt(utf8, pos, len, out) != OffsetMapStatus::Ok) return OffsetMapStatus::InvalidUtf8;
        pos += static_cast<size_t>(len);
    }
    *out = utf8.size();
    return OffsetMapStatus::Ok;
}

bool nextUtf8CodePoint(std::string_view utf8, size_t &pos, Utf8CodePoint &out,
                       int32_t utf16Offset, size_t *errorByte) {
    size_t local = 0;
    size_t *err = errorByte ? errorByte : &local;
    if (pos >= utf8.size()) return false;

    const int len = sequenceLength(static_cast<unsigned char>(utf8[pos]));
    if (len == 0) {
        *err = pos;
        return false;
    }
    if (validateAt(utf8, pos, len, err) != OffsetMapStatus::Ok) return false;

    int32_t cp = 0;
    if (len == 1) {
        cp = static_cast<unsigned char>(utf8[pos]);
    } else {
        cp = static_cast<unsigned char>(utf8[pos]) &
             static_cast<unsigned char>(len == 2 ? 0x1F : len == 3 ? 0x0F : 0x07);
        for (int i = 1; i < len; ++i) {
            cp = (cp << 6) | (static_cast<unsigned char>(utf8[pos + i]) & 0x3F);
        }
    }
    const int32_t width = cp > 0xFFFF ? 2 : 1;
    out.value = cp;
    out.byteStart = pos;
    out.byteEnd = pos + static_cast<size_t>(len);
    out.utf16Start = utf16Offset;
    out.utf16End = utf16Offset + width;
    pos += static_cast<size_t>(len);
    return true;
}

int64_t utf16Length(std::string_view utf8) {
    if (validateUtf8(utf8) != OffsetMapStatus::Ok) return -1;
    int64_t units = 0;
    for (size_t pos = 0; pos < utf8.size();) {
        const int len = sequenceLength(static_cast<unsigned char>(utf8[pos]));
        units += (len == 4) ? 2 : 1;
        pos += static_cast<size_t>(len);
    }
    return units;
}

OffsetMapResult mapUtf8SpansToUtf16(std::string_view utf8,
                                    const std::vector<ByteSpan> &spans,
                                    bool keepSentinel) {
    OffsetMapResult result;
    result.spans.reserve(spans.size());

    size_t badByte = 0;
    result.status = validateUtf8(utf8, &badByte);
    result.errorByte = badByte;
    if (result.status != OffsetMapStatus::Ok) return result;

    std::vector<size_t> bounds;
    bounds.reserve(spans.size() * 2);
    size_t prevStart = 0;
    size_t prevEnd = 0;
    for (const ByteSpan &span : spans) {
        if (span.start > span.end || span.start > utf8.size() || span.end > utf8.size()) {
            result.status = OffsetMapStatus::InvalidSpan;
            result.errorByte = span.start;
            return result;
        }
        if (span.start == span.end) continue;
        if (span.start < prevStart || span.end < prevEnd) {
            result.status = OffsetMapStatus::InvalidSpan;
            result.errorByte = span.start;
            return result;
        }
        prevStart = span.start;
        prevEnd = span.end;
        bounds.push_back(span.start);
        bounds.push_back(span.end);
    }
    std::sort(bounds.begin(), bounds.end());
    bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());

    std::vector<int32_t> unitsAt(bounds.size(), 0);
    size_t pos = 0;
    int64_t units = 0;
    for (size_t bi = 0; bi < bounds.size(); ++bi) {
        const size_t target = bounds[bi];
        while (pos < target) {
            const int len = sequenceLength(static_cast<unsigned char>(utf8[pos]));
            if (pos + static_cast<size_t>(len) > target) {
                result.status = OffsetMapStatus::BoundaryInsideCodePoint;
                result.errorByte = target;
                return result;
            }
            units += (len == 4) ? 2 : 1;
            pos += static_cast<size_t>(len);
        }
        if (units > std::numeric_limits<int32_t>::max()) {
            result.status = OffsetMapStatus::InvalidSpan;
            result.errorByte = target;
            return result;
        }
        unitsAt[bi] = static_cast<int32_t>(units);
    }

    auto unitOf = [&](size_t bytePos) {
        const auto it = std::lower_bound(bounds.begin(), bounds.end(), bytePos);
        const size_t idx = static_cast<size_t>(it - bounds.begin());
        return unitsAt[idx];
    };

    for (const ByteSpan &span : spans) {
        if (span.start == span.end) {
            if (keepSentinel) {
                result.spans.push_back(Utf16Span{-1, -1});
            } else {
                const int32_t at = unitOf(span.start);
                result.spans.push_back(Utf16Span{at, at});
            }
            continue;
        }
        result.spans.push_back(Utf16Span{unitOf(span.start), unitOf(span.end)});
    }
    return result;
}

Utf16ByteIndex::Utf16ByteIndex(std::string_view utf8) : utf8_(utf8) {
    bytes_.reserve(utf8.size() + 1);
    bytes_.push_back(0);
    size_t i = 0;
    while (i < utf8.size()) {
        const int len = sequenceLength(static_cast<unsigned char>(utf8[i]));
        size_t errorByte = 0;
        if (len == 0 || validateAt(utf8, i, len, &errorByte) != OffsetMapStatus::Ok) {
            break;
        }
        i += static_cast<size_t>(len);
        bytes_.push_back(i);
        if (len == 4) bytes_.push_back(i);
    }
}

std::string_view Utf16ByteIndex::slice(int32_t start, int32_t end) const {
    if (start < 0) start = 0;
    const size_t totalUnits = bytes_.size() - 1;
    const size_t begin = std::min<size_t>(static_cast<size_t>(start), totalUnits);
    const size_t finish =
        end <= start ? begin : std::min<size_t>(static_cast<size_t>(end), totalUnits);
    return utf8_.substr(bytes_[begin], bytes_[finish] - bytes_[begin]);
}

size_t Utf16ByteIndex::byteOffset(int32_t unit) const {
    if (unit < 0) unit = 0;
    const size_t totalUnits = bytes_.size() - 1;
    return bytes_[std::min<size_t>(static_cast<size_t>(unit), totalUnits)];
}

std::string utf8SliceUtf16(std::string_view utf8, int32_t start, int32_t end) {
    return std::string(Utf16ByteIndex(utf8).slice(start, end));
}

bool isBlankText(std::string_view utf8) {
    size_t byte = 0;
    while (byte < utf8.size()) {
        utf8proc_int32_t cp = 0;
        const auto read = utf8proc_iterate(
            reinterpret_cast<const utf8proc_uint8_t *>(utf8.data() + byte),
            static_cast<utf8proc_ssize_t>(utf8.size() - byte), &cp);
        if (read <= 0) return false;
        byte += static_cast<size_t>(read);
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
            cp == 0x0085) {  // NEL, a Cc control that is not a Zs/ZL/ZP separator
            continue;
        }
        const auto category = utf8proc_category(cp);
        if (category != UTF8PROC_CATEGORY_ZS && category != UTF8PROC_CATEGORY_ZL &&
            category != UTF8PROC_CATEGORY_ZP) {
            return false;
        }
    }
    return true;
}

}  // namespace ortt
