#include "rule/keyword_extractor.h"

#include <algorithm>
#include <cctype>
#include <unordered_map>

#include "base/word_splitter.h"
#include "text_error.h"

namespace ortt {

namespace {

std::string normalize(std::string_view term) {
    std::string out;
    out.reserve(term.size());
    for (unsigned char c : term) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

}  // namespace

std::vector<KeywordCandidate> extractKeywords(const std::string &text, const KeywordOptions &options) {
    const WordSplitResult split = splitWords(text);
    if (split.status == WordSplitStatus::InvalidUtf8) {
        throw TextError(TextErrorCode::InvalidUnicodeInput, "text contains invalid UTF-8");
    }
    if (split.status == WordSplitStatus::OffsetOverflow) {
        throw TextError(TextErrorCode::InvalidInput, "text offset overflow");
    }

    struct Aggregate {
        std::string original;
        int32_t start = 0;
        int32_t end = 0;
        int64_t frequency = 0;
        size_t firstPosition = 0;
    };
    std::unordered_map<std::string, Aggregate> grouped;
    grouped.reserve(split.tokens.size());

    int64_t maxFrequency = 0;
    for (size_t i = 0; i < split.tokens.size(); ++i) {
        const WordToken &token = split.tokens[i];
        const std::string key = normalize(token.text);
        auto it = grouped.find(key);
        if (it == grouped.end()) {
            grouped.emplace(key, Aggregate{token.text, token.start, token.end, 1, i});
        } else {
            ++it->second.frequency;
        }
        maxFrequency = std::max(maxFrequency, grouped[key].frequency);
    }

    std::vector<KeywordCandidate> out;
    out.reserve(grouped.size());
    for (const auto &[_, agg] : grouped) {
        KeywordCandidate candidate;
        candidate.keyword = agg.original;
        candidate.start = agg.start;
        candidate.end = agg.end;
        candidate.frequency = agg.frequency;
        candidate.score = maxFrequency > 0
            ? static_cast<float>(static_cast<double>(agg.frequency) / maxFrequency) : 0.0f;
        out.push_back(std::move(candidate));
    }

    std::sort(out.begin(), out.end(), [](const KeywordCandidate &a, const KeywordCandidate &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.start < b.start;
    });

    if (options.topK != 0 && out.size() > options.topK) {
        out.resize(options.topK);
    }
    return out;
}

}  // namespace ortt
