#include "rule/keyword_extractor.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include <utf8proc.h>

#include "base/word_splitter.h"
#include "text_error.h"

namespace ortt {

std::string keywordNormalize(std::string_view term) {
    if (term.empty()) return {};
    utf8proc_uint8_t *dst = nullptr;
    // NFC compose first, then case fold, so precomposed and decomposed forms
    // (e.g. é U+00E9 vs e + U+0301) group to the same key.
    const utf8proc_ssize_t len = utf8proc_map(
        reinterpret_cast<const utf8proc_uint8_t*>(term.data()),
        static_cast<utf8proc_ssize_t>(term.size()), &dst,
        static_cast<utf8proc_option_t>(UTF8PROC_CASEFOLD | UTF8PROC_COMPOSE));
    // The term has already been validated as UTF-8 upstream, so a negative
    // return here means allocation/transformation failure; fall back to the
    // raw term rather than dropping or corrupting it.
    if (len < 0 || dst == nullptr) {
        return std::string(term);
    }
    std::string out(reinterpret_cast<const char *>(dst), static_cast<size_t>(len));
    utf8proc_free(dst);
    return out;
}

namespace {

const std::unordered_set<std::string> kDefaultStopwords = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "on", "in", "at", "to", "of", "for", "with", "by", "from",
    "as", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "could", "should", "can",
    "may", "might", "must", "shall", "i", "you", "he", "she", "it", "we",
    "they", "me", "him", "her", "us", "them", "my", "your", "his", "its",
    "our", "their", "what", "which", "who", "whom", "whose", "not", "no",
    "yes", "so", "such", "own", "same", "too", "very", "just", "about",
    "into", "over", "after", "before", "between", "under", "up", "down",
    "out", "off", "once", "here", "there", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "only", "am", "s", "t"};

bool isStopword(const std::string &key, const KeywordOptions &options) {
    if (options.stopwords.count(key) != 0) return true;
    return options.useDefaultStopwords && kDefaultStopwords.count(key) != 0;
}

struct Term {
    std::string key;
    WordToken token;
};

std::vector<Term> splitContent(const std::string &text, const KeywordOptions &options) {
    const WordSplitResult split = splitWords(text);
    if (split.status == WordSplitStatus::InvalidUtf8) {
        throw TextError(TextErrorCode::InvalidUnicodeInput, "text contains invalid UTF-8");
    }
    if (split.status == WordSplitStatus::OffsetOverflow) {
        throw TextError(TextErrorCode::InvalidInput, "text offset overflow");
    }
    std::vector<Term> terms;
    terms.reserve(split.tokens.size());
    for (const WordToken &token : split.tokens) {
        const std::string key = keywordNormalize(token.text);
        if (options.filterStopwords && isStopword(key, options)) continue;
        terms.push_back(Term{key, token});
    }
    return terms;
}

}  // namespace

KeywordCorpus buildKeywordCorpus(const std::vector<std::string> &documents,
                                 const KeywordOptions &options) {
    KeywordCorpus corpus;
    corpus.documentCount = documents.size();
    for (const std::string &document : documents) {
        const std::vector<Term> terms = splitContent(document, options);
        std::unordered_set<std::string> seen;
        seen.reserve(terms.size());
        for (const Term &term : terms) {
            if (seen.insert(term.key).second) {
                ++corpus.documentFrequency[term.key];
            }
        }
    }
    return corpus;
}

std::vector<KeywordCandidate> extractKeywords(const std::string &text,
                                             const KeywordOptions &options,
                                             const KeywordCorpus *corpus) {
    // topK = 0 disables extraction, matching the batch entry's contract.
    if (options.topK == 0) return {};
    const std::vector<Term> terms = splitContent(text, options);

    struct Aggregate {
        std::string original;
        int32_t start = 0;
        int32_t end = 0;
        int64_t frequency = 0;
    };
    std::unordered_map<std::string, Aggregate> grouped;
    grouped.reserve(terms.size());

    int64_t maxFrequency = 0;
    for (const Term &term : terms) {
        auto it = grouped.find(term.key);
        if (it == grouped.end()) {
            grouped.emplace(term.key, Aggregate{term.token.text, term.token.start,
                                                term.token.end, 1});
        } else {
            ++it->second.frequency;
        }
        maxFrequency = std::max(maxFrequency, grouped[term.key].frequency);
    }

    const bool hasCorpus = corpus != nullptr && !corpus->empty();
    const double total = static_cast<double>(terms.size());
    const double docCount = hasCorpus ? static_cast<double>(corpus->documentCount) : 0.0;

    std::vector<KeywordCandidate> out;
    out.reserve(grouped.size());
    for (const auto &[key, agg] : grouped) {
        KeywordCandidate candidate;
        candidate.keyword = agg.original;
        candidate.start = agg.start;
        candidate.end = agg.end;
        candidate.frequency = agg.frequency;
        candidate.tf = total > 0.0
            ? static_cast<float>(static_cast<double>(agg.frequency) / total) : 0.0f;
        if (hasCorpus) {
            const auto dfIt = corpus->documentFrequency.find(key);
            const double df = dfIt == corpus->documentFrequency.end() ? 0.0
                                                                      : static_cast<double>(dfIt->second);
            candidate.idf = static_cast<float>(std::log((1.0 + docCount) / (1.0 + df)) + 1.0);
            candidate.score = candidate.tf * candidate.idf;
        } else {
            candidate.idf = 1.0f;
            candidate.score = maxFrequency > 0
                ? static_cast<float>(static_cast<double>(agg.frequency) / maxFrequency) : 0.0f;
        }
        out.push_back(std::move(candidate));
    }

    std::sort(out.begin(), out.end(), [](const KeywordCandidate &a, const KeywordCandidate &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.start < b.start;
    });

    if (out.size() > options.topK) {
        out.resize(options.topK);
    }
    return out;
}

std::vector<std::vector<KeywordCandidate>> extractKeywordsBatch(
    const std::vector<std::string> &documents, const KeywordOptions &options) {
    std::vector<std::vector<KeywordCandidate>> out;
    out.reserve(documents.size());
    if (options.topK == 0) {
        for (size_t i = 0; i < documents.size(); ++i) out.push_back({});
        return out;
    }
    const KeywordCorpus corpus = buildKeywordCorpus(documents, options);
    for (const std::string &document : documents) {
        out.push_back(extractKeywords(document, options, &corpus));
    }
    return out;
}

}  // namespace ortt
