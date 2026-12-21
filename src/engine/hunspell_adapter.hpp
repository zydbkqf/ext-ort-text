#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ortt {

// Damerau-Levenshtein distance over code points; score is
// `1 - distance / max(len(word), len(candidate))`, clamped to 0. Hunspell's
// own internal ranking is not used.
struct SpellHit {
    std::string word;
    int32_t distance = 0;
    double score = 0.0;
};

// Wraps the system Hunspell shared library (dynamic link, not vendored). The
// .aff/.dic pair is opened through real paths; callers hand over absolute
// paths. When the extension is built without `--with-hunspell`, `create`
// rejects with FEATURE_UNAVAILABLE and the shell degrades to a placeholder.
class HunspellAdapter {
public:
    // Opens the primary `.aff`/`.dic` pair and appends every extra `.dic` to
    // the same aff rules via `add_dic`. Extra dictionaries carry no aff.
    // Throws TextError on a bad pair or when the build has no Hunspell backend.
    static std::unique_ptr<HunspellAdapter> create(const std::string &affPath,
                                                   const std::string &primaryDicPath,
                                                   const std::vector<std::string> &extraDicPaths);

    ~HunspellAdapter();

    // True when the word is in the dictionary.
    bool check(const std::string &word) const;

    // Candidates ranked score desc -> distance asc -> lexicographic, capped at
    // `limit`. Returns nothing when the dictionary has no suggestion.
    std::vector<SpellHit> suggest(const std::string &word, size_t limit) const;

private:
    HunspellAdapter() = default;

    struct Impl;
    std::unique_ptr<Impl> impl_;
    mutable std::mutex mutex_;
};

}  // namespace ortt
