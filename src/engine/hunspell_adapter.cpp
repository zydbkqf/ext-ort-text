#include "engine/hunspell_adapter.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif
#include "text_error.h"

#if defined(HAVE_ORT_TEXT_HUNSPELL)
#include <hunspell.hxx>
#endif

namespace ortt {

#if defined(HAVE_ORT_TEXT_HUNSPELL)

namespace {

std::vector<char32_t> decodeCodePoints(const std::string &text) {
    std::vector<char32_t> points;
    points.reserve(text.size());
    size_t index = 0;
    while (index < text.size()) {
        const unsigned char lead = static_cast<unsigned char>(text[index]);
        size_t length = 1;
        char32_t value = lead;
        if (lead >= 0xF0) {
            length = 4;
            value = lead & 0x07;
        } else if (lead >= 0xE0) {
            length = 3;
            value = lead & 0x0F;
        } else if (lead >= 0xC0) {
            length = 2;
            value = lead & 0x1F;
        }
        if (index + length > text.size()) {
            length = 1;
            value = lead;
        } else {
            for (size_t offset = 1; offset < length; offset++) {
                value = (value << 6) | (static_cast<unsigned char>(text[index + offset]) & 0x3F);
            }
        }
        points.push_back(value);
        index += length;
    }
    return points;
}

// Damerau-Levenshtein over code points, including adjacent transposition.
int32_t editDistance(const std::vector<char32_t> &left,
                     const std::vector<char32_t> &right) {
    const size_t rows = left.size() + 1;
    const size_t columns = right.size() + 1;
    std::vector<int32_t> table(rows * columns, 0);
    for (size_t row = 0; row < rows; row++) {
        table[row * columns] = static_cast<int32_t>(row);
    }
    for (size_t column = 0; column < columns; column++) {
        table[column] = static_cast<int32_t>(column);
    }
    for (size_t row = 1; row < rows; row++) {
        for (size_t column = 1; column < columns; column++) {
            const int32_t cost = left[row - 1] == right[column - 1] ? 0 : 1;
            int32_t best = std::min({table[(row - 1) * columns + column] + 1,
                                     table[row * columns + column - 1] + 1,
                                     table[(row - 1) * columns + column - 1] + cost});
            if (row > 1 && column > 1 && left[row - 1] == right[column - 2] &&
                left[row - 2] == right[column - 1]) {
                best = std::min(best, table[(row - 2) * columns + column - 2] + 1);
            }
            table[row * columns + column] = best;
        }
    }
    return table[(rows - 1) * columns + columns - 1];
}

}  // namespace

struct HunspellAdapter::Impl {
    Impl(const std::string &affPath, const std::string &primaryDicPath,
         const std::vector<std::string> &extraDicPaths)
        : hunspell(affPath.c_str(), primaryDicPath.c_str()) {
        for (const auto &extraDic : extraDicPaths) {
            if (hunspell.add_dic(extraDic.c_str()) != 0) {
                throw std::runtime_error("add_dic failed for " + extraDic);
            }
        }
    }

    Hunspell hunspell;
};

HunspellAdapter::~HunspellAdapter() = default;

std::unique_ptr<HunspellAdapter> HunspellAdapter::create(const std::string &affPath,
                                                          const std::string &primaryDicPath,
                                                          const std::vector<std::string> &extraDicPaths) {
    const auto ensureReadable = [](const std::string &path, const char *what) {
        std::ifstream probe(path, std::ios::binary);
        if (!probe) {
            throw TextError(TextErrorCode::ConfigInvalid,
                            std::string(what) + " file is not readable: " + path);
        }
    };
    ensureReadable(affPath, "aff");
    ensureReadable(primaryDicPath, "dic");
    for (const auto &extraDic : extraDicPaths) {
        ensureReadable(extraDic, "extra dic");
    }

    auto adapter = std::unique_ptr<HunspellAdapter>(new HunspellAdapter());
    try {
        adapter->impl_ = std::make_unique<Impl>(affPath, primaryDicPath, extraDicPaths);
    } catch (const std::exception &error) {
        throw TextError(TextErrorCode::ModelLoadFailed,
                        std::string("hunspell rejected the dictionary: ") + error.what());
    }
    return adapter;
}

bool HunspellAdapter::check(const std::string &word) const {
    std::unique_lock lock(mutex_);
    return impl_->hunspell.spell(word) != 0;
}

std::vector<SpellHit> HunspellAdapter::suggest(const std::string &word, size_t limit) const {
    if (limit == 0) {
        return {};
    }

    std::string query = word;
    std::vector<std::string> candidates;
    {
        std::unique_lock lock(mutex_);
        candidates = impl_->hunspell.suggest(query);
    }

    const std::vector<char32_t> input = decodeCodePoints(word);
    if (input.empty()) {
        return {};
    }

    std::vector<SpellHit> hits;
    hits.reserve(candidates.size());
    std::unordered_set<std::string> seen;
    for (const auto &candidate : candidates) {
        if (candidate.empty() || candidate == word) {
            continue;
        }
        if (!seen.insert(candidate).second) {
            continue;
        }
        bool hasWhitespace = false;
        for (char character : candidate) {
            if (character == ' ' || character == '\t' || character == '\n') {
                hasWhitespace = true;
                break;
            }
        }
        if (hasWhitespace) {
            continue;
        }
        const std::vector<char32_t> target = decodeCodePoints(candidate);
        SpellHit hit;
        hit.word = candidate;
        hit.distance = editDistance(input, target);
        const size_t longest = std::max(input.size(), target.size());
        hit.score = longest == 0 ? 1.0 : std::max(0.0, 1.0 - static_cast<double>(hit.distance) /
                                                          static_cast<double>(longest));
        hits.push_back(std::move(hit));
    }

    std::sort(hits.begin(), hits.end(), [](const SpellHit &left, const SpellHit &right) {
        if (left.score != right.score) {
            return left.score > right.score;
        }
        if (left.distance != right.distance) {
            return left.distance < right.distance;
        }
        return left.word < right.word;
    });
    if (hits.size() > limit) {
        hits.resize(limit);
    }
    return hits;
}

#else  // !HAVE_ORT_TEXT_HUNSPELL

struct HunspellAdapter::Impl {};

HunspellAdapter::~HunspellAdapter() = default;

std::unique_ptr<HunspellAdapter> HunspellAdapter::create(const std::string &,
                                                          const std::string &,
                                                          const std::vector<std::string> &) {
    throw TextError(TextErrorCode::FeatureUnavailable,
                    "this build has no hunspell component; rebuild with --with-hunspell");
}

bool HunspellAdapter::check(const std::string &) const {
    throw TextError(TextErrorCode::FeatureUnavailable, "hunspell is not compiled in");
}

std::vector<SpellHit> HunspellAdapter::suggest(const std::string &, size_t) const {
    throw TextError(TextErrorCode::FeatureUnavailable, "hunspell is not compiled in");
}

#endif  // HAVE_ORT_TEXT_HUNSPELL

}  // namespace ortt
