/*
 * Lemma lookup key: NFC first, then Unicode simple lowercase per code point.
 * The order is part of the contract: lowercasing before composing and composing
 * first can produce different keys, so the order must not drift. Pure-ASCII
 * input takes a table-free path.
 */

#ifndef ORTT_LEMMA_KEY_H
#define ORTT_LEMMA_KEY_H

#include <string>
#include <string_view>

namespace ortt {

// Unicode version of the simple lowercase mapping and NFC tables this build
// actually contains (utf8proc 2.12.0, Unicode 18.0.0).
inline constexpr std::string_view kLemmaUnicodeVersion = "18.0.0";

enum class LemmaKeyStatus {
    Ok,
    /** Input is not well-formed UTF-8, or is not a Unicode scalar sequence. */
    InvalidUtf8,
};

// Normalizes `input` into `out` (NFC then simple lowercase). `out` is cleared
// first and keeps its capacity.
LemmaKeyStatus normalizeLemmaKey(std::string_view input, std::string& out);

// SHA-256 over every code point's simple lowercase mapping in this table; stored
// as a constant because the walk is expensive and the answer cannot change in a
// process.
inline constexpr const char* kLowercaseMappingDigest =
    "69d07ee5e2b6f7ad1df6960094564cd7d0d5b678064546af292cff214dd2a893";

// Index revision shared by every lexicon keyed through `normalizeLemmaKey`.
// `dataDigest` is the digest of the bytes that were loaded, not of the parsed
// table.
std::string deriveIndexRevision(std::string_view normalizationOrder, std::string_view unicodeVersion,
                                std::string_view lowercaseMappingDigest, std::string_view dataDigest);

// Folds the paradigm table digest and the headword list digest into one hash.
std::string combineIndexDigests(std::string_view tableDigest, std::string_view lexiconDigest);

}  // namespace ortt

#endif  // ORTT_LEMMA_KEY_H
