/*
 * English lemmatizer: irregular/dictionary -> suffix rules -> identity. No POS
 * and no stemming promise: `running -> run` is a target, `runner -> runn` is
 * not. The dictionary is a UTF-8 `word<TAB>lemma` list; irregular forms are
 * ordinary entries.
 */

#ifndef ORTT_LEMMATIZER_H
#define ORTT_LEMMATIZER_H

#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ortt {

enum class LemmaSource { Dict, Rule, Identity };

enum class LemmaDictionaryStatus {
    Ok,
    InvalidUtf8,
    /** Missing tab, empty word or empty lemma, or a non-canonical comment. */
    InvalidLine,
    /** The same word listed twice; later entries would silently win. */
    DuplicateEntry,
};

class LemmaDictionary {
public:
    // Parses the whole file before touching this object: a rejected file leaves
    // the dictionary exactly as it was, entries and digest together.
    LemmaDictionaryStatus load(std::string_view bytes);

    bool loaded() const { return loaded_; }
    bool empty() const { return entries_.empty(); }
    // Lowercase hex of the bytes that were loaded; empty before a successful load.
    const std::string& digest() const { return digest_; }

    // Match by lookup key (NFC then simple lowercase). The stored lemma keeps
    // the dictionary's original spelling verbatim: it is neither NFC-composed
    // nor lowercased, and callers compare lemmas with that in mind.
    const std::string* lookup(std::string_view word) const;
    const std::string* lookup(std::string_view word, std::string& keyScratch) const;

private:
    std::unordered_map<std::string, std::string> entries_;
    std::string digest_;
    bool loaded_ = false;
};

// What a caller must compare before comparing lemmas across two devices.
struct LemmaIndexInfo {
    std::string normalizationOrder = "nfc-then-lower";
    std::string unicodeVersion;
    std::string lowercaseMappingDigest;
    // SHA-256 of the loaded bytes. The file is the artifact, not the entry set.
    std::string dictionaryDigest;
    // First 16 hex characters over the fields above.
    std::string indexRevision;
    // This dictionary is the word list, so a lemmatizer cannot be in the
    // "table, no list" state the inflector can be in.
    bool headwordList = true;
};

struct LemmaToken {
    std::string text;
    std::string lemma;
    int32_t start = -1;  // UTF-16 code units, half-open, in the original string
    int32_t end = -1;
    LemmaSource source = LemmaSource::Identity;
};

enum class LemmaStatus { Ok, InvalidUtf8, OffsetOverflow };

struct LemmaResult {
    LemmaStatus status = LemmaStatus::Ok;
    std::vector<LemmaToken> tokens;
};

LemmaResult lemmatize(const LemmaDictionary& dictionary, std::string_view utf8);

// Index identity for a loaded dictionary; all digests are lowercase hex.
// Returns nullopt for a dictionary that never loaded.
std::optional<LemmaIndexInfo> describeLemmaIndex(const LemmaDictionary& dictionary);

// Suffix restoration on one lower-case ASCII word; empty when no rule fires.
std::string restoreByRule(const std::string& word, const LemmaDictionary& dictionary);

}  // namespace ortt

#endif  // ORTT_LEMMATIZER_H
