#include "rule/text_rank_engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include "base/sentence_break.h"
#include "base/utf8_offset.h"
#include "base/word_splitter.h"
#include "rule/graph_rank.h"
#include "text_error.h"

namespace ortt {

namespace {

size_t stepOf(unsigned char b) {
    return b < 0x80 ? 1 : (b < 0xE0 ? 2 : (b < 0xF0 ? 3 : 4));
}

size_t utf16Units(std::string_view utf8) {
    size_t units = 0;
    for (size_t i = 0; i < utf8.size();) {
        const unsigned char b = static_cast<unsigned char>(utf8[i]);
        const size_t step = std::min(stepOf(b), utf8.size() - i);
        units += step == 4 ? 2 : 1;
        i += step;
    }
    return units;
}

std::vector<std::string> termsOf(std::string_view utf8) {
    std::vector<std::string> terms;
    const WordSplitResult split = splitWords(utf8);
    if (split.status != WordSplitStatus::Ok) return terms;
    for (const WordToken &token : split.tokens) {
        const std::string_view raw(token.text);
        bool ascii = true;
        std::string latin;
        latin.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            const unsigned char b = static_cast<unsigned char>(raw[i]);
            if (b >= 0x80) { ascii = false; break; }
            latin.push_back(static_cast<char>(std::tolower(b)));
        }
        if (ascii) {
            terms.push_back(std::move(latin));
            continue;
        }
        // Non-Latin run (CJK, kana, hangul, supplement plane): index each code
        // point separately so overlap matches a single character.
        size_t byte = 0;
        int32_t utf16 = 0;
        while (byte < raw.size()) {
            Utf8CodePoint cp;
            if (!nextUtf8CodePoint(raw, byte, cp, utf16, nullptr)) break;
            terms.emplace_back(raw.substr(cp.byteStart, cp.byteEnd - cp.byteStart));
            utf16 = cp.utf16End;
        }
    }
    return terms;
}

double similarity(const std::unordered_set<std::string> &a,
                  const std::unordered_set<std::string> &b) {    size_t common = 0;
    const auto &[small, large] = a.size() <= b.size()
        ? std::pair{&a, &b} : std::pair{&b, &a};
    for (const auto &term : *small) {
        if (large->count(term) != 0) ++common;
    }
    if (common == 0) return 0.0;
    const double denominator = std::log(1.0 + static_cast<double>(a.size())) +
                               std::log(1.0 + static_cast<double>(b.size()));
    return denominator <= 0.0 ? 0.0 : static_cast<double>(common) / denominator;
}

// Pairwise sentence similarity is O(n^2); cap the graph so an oversized input
// cannot burn CPU or grow the adjacency without bound.
constexpr size_t kMaxGraphSentences = 128;

}  // namespace

TextRankResult rankSentences(const std::string &text, const TextRankOptions &options) {
    TextRankResult result;
    const SentenceBreakResult split = splitSentences(text);
    if (split.status == SentenceBreakStatus::InvalidUtf8) {
        throw TextError(TextErrorCode::InvalidUnicodeInput, "text contains invalid UTF-8");
    }
    if (split.status == SentenceBreakStatus::OffsetOverflow) {
        throw TextError(TextErrorCode::InvalidInput, "text offset overflow");
    }
    if (split.spans.empty()) return result;

    const Utf16ByteIndex units(text);

    result.truncated = split.spans.size() > kMaxGraphSentences;
    const size_t n = std::min(split.spans.size(), kMaxGraphSentences);
    std::vector<std::unordered_set<std::string>> terms;
    terms.reserve(n);
    for (size_t s = 0; s < n; ++s) {
        const SentenceSpan &span = split.spans[s];
        auto raw = termsOf(units.slice(span.start, span.end));
        terms.emplace_back(raw.begin(), raw.end());
    }

    WeightedAdjacency edges(n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            const double weight = similarity(terms[i], terms[j]);
            if (weight <= 0.0) continue;
            edges[i][j] = weight;
            edges[j][i] = weight;
        }
    }

    std::vector<double> rank = rankGraph(n, edges);

    // Explicit exception: every node scores zero -> best stays 1.0, all scores 0;
    // no divide-by-zero.
    double best = 0.0;
    for (double value : rank) best = std::max(best, value);
    if (best <= 0.0) best = 1.0;

    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (rank[a] != rank[b]) return rank[a] > rank[b];
        return a < b;
    });

    const size_t limit = options.maxSentences == 0 ? 0 : std::min(options.maxSentences, n);

    std::vector<RankedSentence> out;
    out.reserve(limit);
    for (size_t k = 0; k < limit; ++k) {
        const size_t index = order[k];
        const SentenceSpan &span = split.spans[index];
        RankedSentence sentence;
        sentence.text = std::string(units.slice(span.start, span.end));
        sentence.score = static_cast<float>(rank[index] / best);
        sentence.start = span.start;
        sentence.end = span.end;
        out.push_back(std::move(sentence));
    }

    std::sort(out.begin(), out.end(), [](const RankedSentence &a, const RankedSentence &b) {
        return a.start < b.start;
    });

    if (options.maxLength == 0) {
        result.sentences = std::move(out);
        return result;
    }

    std::vector<RankedSentence> budgeted;
    size_t used = 0;
    for (auto &sentence : out) {
        const size_t length = sentence.end - sentence.start;
        if (used + length <= options.maxLength) {
            budgeted.push_back(sentence);
            used += length;
            continue;
        }
        const size_t remaining = options.maxLength - used;
        if (remaining == 0) break;
        // Keep only whole code points that fit the remaining budget.  When the
        // first code point needs more UTF-16 units than the budget left (a
        // supplementary character at the boundary), stop rather than emit a
        // span past maxLength; maxLength is a strict upper bound.
        std::string_view trimmed = units.slice(sentence.start, sentence.start + static_cast<int32_t>(remaining));
        const size_t trimmedUnits = utf16Units(trimmed);
        if (trimmed.empty() || trimmedUnits == 0 || trimmedUnits > remaining) break;
        sentence.text = std::string(trimmed);
        sentence.end = sentence.start + static_cast<int32_t>(trimmedUnits);
        budgeted.push_back(std::move(sentence));
        break;
    }
    result.sentences = std::move(budgeted);
    return result;
}

}  // namespace ortt
