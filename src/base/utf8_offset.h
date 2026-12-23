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

/* Half-open byte span against the source UTF-8 text. */
struct ByteSpan {
    size_t start = 0;
    size_t end = 0;
};

enum class OffsetMapStatus { Ok, InvalidUtf8, InvalidSpan, BoundaryInsideCodePoint };

/* Result of mapping UTF-8 byte spans to UTF-16 unit spans. */
struct OffsetMapResult {
    OffsetMapStatus status = OffsetMapStatus::Ok;
    size_t errorByte = 0;
    std::vector<Utf16Span> spans;
};

/*
 * Convert UTF-8 byte spans to UTF-16 unit spans.  When `keepSentinel` is true,
 * an empty span keeps the {-1,-1} sentinel used for special / prefix tokens;
 * otherwise it maps to a zero-width span at the current unit.
 */
OffsetMapResult mapUtf8SpansToUtf16(std::string_view utf8,
                                    const std::vector<ByteSpan> &spans,
                                    bool keepSentinel = true);

/* One decoded code point with its byte span and UTF-16 unit span. */
struct Utf8CodePoint {
    int32_t value = 0;
    size_t byteStart = 0;
    size_t byteEnd = 0;
    int32_t utf16Start = 0;
    int32_t utf16End = 0;
};

/* Strict UTF-8 validation; returns the failing byte index when invalid. */
OffsetMapStatus validateUtf8(std::string_view utf8, size_t *errorByte = nullptr);

/* True when every code point is whitespace: ASCII separator controls, NEL
 * (U+0085), and every Unicode separator (ZS/ZL/ZP) category. */
bool isBlankText(std::string_view utf8);

/*
 * Decode one code point at `pos` under the same strict rules as validateUtf8
 * (overlong encodings, UTF-16 surrogates and out-of-range code points rejected).
 * On success advances `pos` past the code point and fills `out`; returns false
 * on invalid UTF-8 and sets `*errorByte` to the failing byte.
 */
bool nextUtf8CodePoint(std::string_view utf8, size_t &pos, Utf8CodePoint &out,
                       int32_t utf16Offset, size_t *errorByte = nullptr);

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

    /* Byte offset of UTF-16 unit `unit` in the source UTF-8 text. */
    size_t byteOffset(int32_t unit) const;

private:
    std::string_view utf8_;
    std::vector<size_t> bytes_;
};

std::string utf8SliceUtf16(std::string_view utf8, int32_t start, int32_t end);

}  // namespace ortt

#endif  // ORTT_UTF8_OFFSET_H
