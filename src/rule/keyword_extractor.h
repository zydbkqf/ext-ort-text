/*
 * Keyword extraction on top of the rule splitter.  Candidates are split words;
 * a stopword list filters function words, and an optional cross-document corpus
 * supplies IDF weights for TF-IDF scoring.  With no corpus the score falls back
 * to normalised within-call frequency.
 */

#ifndef ORTT_KEYWORD_EXTRACTOR_H
#define ORTT_KEYWORD_EXTRACTOR_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ortt {

/* Case-fold a UTF-8 term for case-insensitive grouping and stopword matching
 * (Unicode case folding via utf8proc); returns the term unchanged if the
 * mapping fails. */
std::string keywordNormalize(std::string_view term);

struct KeywordCandidate {
    std::string keyword;
    /* Normalised within-call frequency when no corpus is supplied; TF*IDF
     * otherwise. */
    float score = 0;
    /* Term frequency: frequency / document term count (post stopword filter). */
    float tf = 0;
    /* Inverse document frequency; 1.0 when there is no corpus. */
    float idf = 0;
    int32_t start = 0;
    int32_t end = 0;
    int64_t frequency = 0;
};

struct KeywordOptions {
    size_t topK = 10;
    bool filterStopwords = true;
    bool useDefaultStopwords = true;
    /* Caller-supplied stopwords, case-folded; merged with the default list
     * when useDefaultStopwords is set. */
    std::unordered_set<std::string> stopwords;
};

/* Per-corpus document frequencies used to weight terms by IDF. */
struct KeywordCorpus {
    size_t documentCount = 0;
    std::unordered_map<std::string, size_t> documentFrequency;

    bool empty() const { return documentCount == 0; }
};

/* Build IDF statistics over a document list.  A document counts a term once
 * regardless of how often it occurs there. */
KeywordCorpus buildKeywordCorpus(const std::vector<std::string> &documents,
                                 const KeywordOptions &options);

std::vector<KeywordCandidate> extractKeywords(const std::string &text,
                                               const KeywordOptions &options,
                                               const KeywordCorpus *corpus = nullptr);

/* Batch TF-IDF: IDF is computed over this call's document list; each document
 * is ranked against the shared corpus. */
std::vector<std::vector<KeywordCandidate>> extractKeywordsBatch(
    const std::vector<std::string> &documents, const KeywordOptions &options);

}  // namespace ortt

#endif  // ORTT_KEYWORD_EXTRACTOR_H
