#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ortt {

enum class SpellDatasetStatus {
    Ok,
    InvalidUtf8,
    InvalidLine,
    DuplicateEntry,
};

enum class SpellErrorType { Homophone = 0, Shape = 1, Word = 2 };

int spellErrorPriority(SpellErrorType type);
bool spellTypeFromName(std::string_view name, SpellErrorType *out);
const char *spellTypeName(SpellErrorType type);

// `lexicon-zh`: one `word<ws>freq[<ws>tag]` per line, `#` comments, blank lines
// ignored. `<ws>` is a run of spaces or tabs; the optional third field is a
// part-of-speech tag and is ignored. Frequencies are positive integers.
struct SpellLexicon {
    std::unordered_map<std::string, double> frequency;
    double total = 0;

    SpellDatasetStatus load(std::string_view bytes);
};

// `confusion-zh-hans`: `type<TAB>from<TAB>to<TAB>weight`. `type` is
// `homophone` / `shape` / `word`; single-code-point rows are character
// confusions, longer rows are word-level common errors. Weight is finite and
// positive; `maxWeight` is tracked per type because the score normalises inside
// the category.
struct SpellConfusion {
    struct Entry {
        std::string from;
        std::string to;
        SpellErrorType type = SpellErrorType::Homophone;
        double weight = 0;
        size_t width = 0;
    };

    std::unordered_map<std::string, std::vector<Entry>> bySource;
    // Distinct code-point widths of multi-character (width >= 2) entries,
    // sorted and deduplicated; the check loop probes one span per width instead
    // of scanning every source row at each position.
    std::vector<size_t> multiWidths;
    double maxWeight[3] = {1, 1, 1};

    SpellDatasetStatus load(std::string_view bytes);
};

// `pinyin`: one `char<TAB>syllable` per line. A syllable is ASCII letters with
// an optional tone digit. Entries must be single code points; the tone digit is
// stripped for near-homophones.
struct SpellPinyin {
    std::unordered_map<std::string, std::string> byChar;
    std::unordered_map<std::string, std::string> byToneFree;
    std::unordered_map<std::string, std::vector<std::string>> groups;

    SpellDatasetStatus load(std::string_view bytes);

    const std::vector<std::string> *groupOf(const std::string &character) const;
};

struct SpellCandidate {
    std::string text;
    double score = 0;
};

struct CjkSpellSuggestion {
    int32_t start = -1;
    int32_t end = -1;
    std::string original;
    std::vector<SpellCandidate> candidates;
    SpellErrorType errorType = SpellErrorType::Homophone;
    double score = 0;
};

enum class SpellStatus { Ok, InvalidUtf8, EmptyText, OffsetOverflow };

struct SpellResult {
    SpellStatus status = SpellStatus::Ok;
    std::vector<CjkSpellSuggestion> suggestions;
};

struct CjkSpellOptions {
    // Propose the homophone family of a single character the lexicon does not
    // know. Off by default; enable only when the question is "is this glyph
    // right", not for proofreading a paragraph.
    bool unknownCharacterCandidates = false;
};

// Three stages: generate -> filter by lexicon/width -> rank. Ranking here is
// lexicon-only; no n-gram context term is bound.
SpellResult checkCjkSpell(const SpellLexicon &lexicon, const SpellConfusion &confusion,
                          const SpellPinyin *pinyin, std::string_view utf8,
                          size_t maxCandidates, CjkSpellOptions options = {});

}  // namespace ortt
