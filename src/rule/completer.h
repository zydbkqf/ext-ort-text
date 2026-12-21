/*
 * Prefix trie over a frequency dictionary.  The P1 frequency scorer ranks
 * terminal entries by their raw frequency normalised against the dictionary
 * maximum; n-gram and jieba scorers are a later feature.
 */

#ifndef ORTT_COMPLETER_H
#define ORTT_COMPLETER_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ortt {

struct CompletionEntry {
    std::string text;
    double frequency = 0.0;
    /* Position in the source dictionary, kept for a stable tie-break. */
    size_t ordinal = 0;
};

struct CompletionHit {
    std::string text;
    double score = 0.0;
    double frequency = 0.0;
    size_t ordinal = 0;
};

enum class CompleterStatus {
    Ok,
    EmptyDictionary,
    InvalidLine,
};

class TrieCompleter {
public:
    /* Parses the dictionary in place.  Blank lines and `#` comments are skipped;
     * a line whose word is not valid UTF-8, whose frequency is not a finite
     * non-negative decimal, or that breaches a size bound is InvalidLine. */
    CompleterStatus build(std::string_view dictionary);

    std::vector<CompletionHit> complete(std::string_view prefix, size_t limit) const;

    size_t size() const { return entries_.size(); }
    bool empty() const { return entries_.empty(); }

    /* Hard bounds for an external dictionary: the trie is built from caller
     * bytes, so a malformed or oversized file must fail load instead of
     * driving allocation by itself. */
    static constexpr size_t kMaxEntries = 100'000;
    static constexpr size_t kMaxWordCodePoints = 64;
    static constexpr size_t kMaxDictionaryBytes = 16 * 1024 * 1024;

private:
    struct Node {
        std::unordered_map<char32_t, uint32_t> next;
        size_t terminal = kNoEntry;
    };

    static constexpr size_t kNoEntry = static_cast<size_t>(-1);

    void collect(uint32_t root, std::vector<CompletionHit> &hits) const;
    CompletionHit makeHit(size_t entryIndex) const;

    std::vector<Node> nodes_;
    std::vector<CompletionEntry> entries_;
    double maxFrequency_ = 0.0;
};

}  // namespace ortt

#endif  // ORTT_COMPLETER_H
