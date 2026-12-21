/*
 * UTF-8 <-> UTF-16 offset mapping for the text base layer.  The public
 * contract exposes UTF-16 code-unit half-open spans against the original text.
 * No Unicode tables are needed: sequence length alone decides whether a code
 * point occupies one or two UTF-16 units.
 */

#ifndef ORTT_UTF8_OFFSET_H
#define ORTT_UTF8_OFFSET_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ortt {

struct Utf16Span {
    int32_t start = -1;
    int32_t end = -1;
};

enum class OffsetMapStatus { Ok, InvalidUtf8 };

/* Strict UTF-8 validation; returns the failing byte index when invalid. */
OffsetMapStatus validateUtf8(std::string_view utf8, size_t *errorByte = nullptr);

/* UTF-16 length of a valid UTF-8 string; -1 when invalid. */
int64_t utf16Length(std::string_view utf8);

/*
 * UTF-16 unit index -> UTF-8 byte offset, built once per text.  Holds a
 * non-owning view; the caller keeps the text alive.
 */
class Utf16ByteIndex {
public:
    explicit Utf16ByteIndex(std::string_view utf8);

    int32_t unitCount() const { return static_cast<int32_t>(bytes_.size() - 1); }

    std::string_view slice(int32_t start, int32_t end) const;

private:
    std::string_view utf8_;
    std::vector<size_t> bytes_;
};

std::string utf8SliceUtf16(std::string_view utf8, int32_t start, int32_t end);

}  // namespace ortt

#endif  // ORTT_UTF8_OFFSET_H
