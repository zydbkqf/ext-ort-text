#include "model/engine_decode.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "engine_numeric.h"
#include "text_error.h"
#include "base/word_splitter.h"

namespace ortt {

namespace {

struct WordRun {
    int32_t wordId = -1;
    size_t first = 0;
    size_t last = 0;
    size_t count = 0;
};

bool isWordPosition(int32_t wordId, const Utf16Span &span) {
    return wordId >= 0 && span.start >= 0 && span.end > span.start;
}

}  // namespace

std::vector<WordPrediction> aggregateRow(
    const float *logits, size_t sequence, size_t classes,
    const std::vector<int32_t> &wordIds,
    const std::vector<Utf16Span> &offsets, const std::string &text,
    Activation activation, NerAggregation aggregation,
    const std::vector<std::string> &id2label) {
    if (classes == 0) {
        throw TextError(TextErrorCode::InferenceFailed, "token logits have an empty class axis");
    }
    std::vector<WordPrediction> words;
    Utf16ByteIndex units(text);

    WordRun run;
    // Internal accumulation stays in double; the activation/argmax work on the
    // row after it is narrowed back to float.
    std::vector<double> aggregate(classes, 0.0);
    bool pendingBreak = false;

    auto flushRun = [&]() {
        if (run.count == 0) return;
        if (aggregation == NerAggregation::Simple && run.count > 1) {
            const double scale = 1.0 / static_cast<double>(run.count);
            for (size_t c = 0; c < classes; ++c) aggregate[c] *= scale;
        }
        std::vector<float> row(classes);
        for (size_t c = 0; c < classes; ++c) row[c] = static_cast<float>(aggregate[c]);
        const std::vector<float> scores = activate(row.data(), classes, activation);
        for (const float value : scores) {
            if (!std::isfinite(value)) {
                throw TextError(TextErrorCode::InferenceFailed,
                                "token logits produced a non-finite score");
            }
        }
        size_t best = 0;
        for (size_t c = 1; c < classes; ++c) {
            // Strict greater-than keeps the smallest class id on an exact tie.
            if (scores[c] > scores[best]) best = c;
        }
        WordPrediction word;
        word.labelId = static_cast<int32_t>(best);
        word.score = scores[best];
        if (best < id2label.size()) word.label = id2label[best];
        word.start = offsets[run.first].start;
        word.end = offsets[run.last].end;
        word.text = std::string(units.slice(word.start, word.end));
        word.breakBefore = pendingBreak;
        words.push_back(std::move(word));
        run = WordRun();
        pendingBreak = false;
    };

    for (size_t position = 0; position < sequence; ++position) {
        const int32_t wordId = wordIds[position];
        const Utf16Span &span = offsets[position];
        if (!isWordPosition(wordId, span)) {
            flushRun();
            pendingBreak = true;
            continue;
        }
        const float *tokenLogits = logits + position * classes;
        if (run.count == 0 || run.wordId != wordId) {
            flushRun();
            run.wordId = wordId;
            run.first = position;
            run.last = position;
            for (size_t c = 0; c < classes; ++c) aggregate[c] = tokenLogits[c];
        } else if (aggregation == NerAggregation::Max) {
            for (size_t c = 0; c < classes; ++c)
                aggregate[c] = std::max(aggregate[c], static_cast<double>(tokenLogits[c]));
        } else if (aggregation == NerAggregation::Simple) {
            for (size_t c = 0; c < classes; ++c) aggregate[c] += tokenLogits[c];
        }
        // First keeps the opening subword's logits untouched; fall through.
        run.last = position;
        ++run.count;
    }
    flushRun();
    return words;
}

std::vector<WordPrediction> aggregatePunctRow(
    const float *logits, size_t sequence, size_t classes,
    const std::vector<int32_t> &wordIds,
    const std::vector<Utf16Span> &offsets, const std::string &text,
    Activation activation, NerAggregation aggregation,
    const std::vector<std::string> &id2label,
    const std::vector<int32_t> &labelMap) {
    if (classes == 0) {
        throw TextError(TextErrorCode::InferenceFailed, "punctuation logits have an empty class axis");
    }
    if (labelMap.size() != classes) {
        throw TextError(TextErrorCode::ModelContractMismatch,
                        "punctuation labelMap size does not match the class axis");
    }
    std::vector<WordPrediction> words;
    Utf16ByteIndex units(text);

    WordRun run;
    std::vector<double> aggregate(classes, 0.0);
    bool pendingBreak = false;

    auto flushRun = [&]() {
        if (run.count == 0) return;
        if (aggregation == NerAggregation::Simple && run.count > 1) {
            const double scale = 1.0 / static_cast<double>(run.count);
            for (size_t c = 0; c < classes; ++c) aggregate[c] *= scale;
        }
        std::vector<float> row(classes);
        for (size_t c = 0; c < classes; ++c) row[c] = static_cast<float>(aggregate[c]);
        const std::vector<float> scores = activate(row.data(), classes, activation);
        for (const float value : scores) {
            if (!std::isfinite(value)) {
                throw TextError(TextErrorCode::InferenceFailed,
                                "punctuation logits produced a non-finite score");
            }
        }
        size_t best = 0;
        for (size_t c = 1; c < classes; ++c) {
            if (scores[c] > scores[best]) best = c;
        }
        const int32_t contractId = labelMap[best];
        WordPrediction word;
        word.labelId = contractId;
        word.score = scores[best];
        if (contractId < static_cast<int32_t>(id2label.size())) word.label = id2label[contractId];
        word.start = offsets[run.first].start;
        word.end = offsets[run.last].end;
        word.text = std::string(units.slice(word.start, word.end));
        word.breakBefore = pendingBreak;
        words.push_back(std::move(word));
        run = WordRun();
        pendingBreak = false;
    };

    for (size_t position = 0; position < sequence; ++position) {
        const int32_t wordId = wordIds[position];
        const Utf16Span &span = offsets[position];
        if (!isWordPosition(wordId, span)) {
            flushRun();
            pendingBreak = true;
            continue;
        }
        // Pure punctuation / whitespace tokens are existing text structure, not
        // words to recover a mark after; skip them so a preserved punctuation
        // is never doubled by a new insertion.
        if (!containsWordChar(units.slice(span.start, span.end))) {
            flushRun();
            pendingBreak = true;
            continue;
        }
        const float *tokenLogits = logits + position * classes;
        if (run.count == 0 || run.wordId != wordId) {
            flushRun();
            run.wordId = wordId;
            run.first = position;
            run.last = position;
            for (size_t c = 0; c < classes; ++c) aggregate[c] = tokenLogits[c];
        } else if (aggregation == NerAggregation::Max) {
            for (size_t c = 0; c < classes; ++c)
                aggregate[c] = std::max(aggregate[c], static_cast<double>(tokenLogits[c]));
        } else if (aggregation == NerAggregation::Simple) {
            for (size_t c = 0; c < classes; ++c) aggregate[c] += tokenLogits[c];
        }
        run.last = position;
        ++run.count;
    }
    flushRun();
    return words;
}

namespace {

enum class TagKind { Outside, Begin, Inside, End, Single };

struct ParsedTag {
    TagKind kind = TagKind::Outside;
    std::string type;
};

ParsedTag parseTag(const std::string &label) {
    ParsedTag parsed;
    if (label.empty() || label == "O" || label == "o") return parsed;
    const size_t dash = label.find('-');
    if (dash == std::string::npos) {
        parsed.kind = TagKind::Begin;
        parsed.type = label;
        return parsed;
    }
    const std::string prefix = label.substr(0, dash);
    parsed.type = label.substr(dash + 1);
    if (prefix == "B") parsed.kind = TagKind::Begin;
    else if (prefix == "I") parsed.kind = TagKind::Inside;
    else if (prefix == "E") parsed.kind = TagKind::End;
    else if (prefix == "S") parsed.kind = TagKind::Single;
    else {
        parsed.kind = TagKind::Begin;
        parsed.type = label;
    }
    if (parsed.type.empty()) parsed.kind = TagKind::Outside;
    return parsed;
}

class EntityBuilder {
public:
    EntityBuilder(std::vector<DecodedEntity> &out, const std::string &input)
        : out_(out), input_(input), index_(input) {}

    void begin(const WordPrediction &word, const std::string &type) {
        flush();
        open_ = true;
        type_ = type;
        push(word);
    }

    void extend(const WordPrediction &word) { push(word); }

    void single(const WordPrediction &word, const std::string &type) {
        flush();
        open_ = true;
        type_ = type;
        push(word);
        flush();
    }

    void flush() {
        if (!open_) return;
        DecodedEntity entity;
        entity.label = type_;
        entity.text = std::string(index_.slice(firstStart_, lastEnd_));
        entity.start = firstStart_;
        entity.end = lastEnd_;
        entity.score = scoreSum_ / static_cast<float>(words_);
        out_.push_back(std::move(entity));
        open_ = false;
        words_ = 0;
        scoreSum_ = 0.0f;
    }

private:
    void push(const WordPrediction &word) {
        if (words_ == 0) firstStart_ = word.start;
        lastEnd_ = word.end;
        ++words_;
        scoreSum_ += word.score;
    }

    std::vector<DecodedEntity> &out_;
    const std::string &input_;
    Utf16ByteIndex index_;
    bool open_ = false;
    std::string type_;
    int32_t firstStart_ = 0;
    int32_t lastEnd_ = 0;
    size_t words_ = 0;
    float scoreSum_ = 0.0f;
};

}  // namespace

std::vector<DecodedEntity> decodeEntities(
    const std::vector<WordPrediction> &words, const std::string &input,
    NerScheme scheme) {
    std::vector<DecodedEntity> out;
    EntityBuilder builder{out, input};
    std::string openType;

    for (const WordPrediction &word : words) {
        // A prior unmapped position closes the open entity before this word;
        // entities never join across a special token or padding slot.
        if (word.breakBefore) {
            builder.flush();
            openType.clear();
        }
        ParsedTag tag = parseTag(word.label);
        // BIO has no E/S boundary markers: fold an E into a continuation and
        // an S into a new open.  BIOES keeps E as the entity tail and S as a
        // one-word entity.
        if (scheme == NerScheme::Bio) {
            if (tag.kind == TagKind::End) tag.kind = TagKind::Inside;
            else if (tag.kind == TagKind::Single) tag.kind = TagKind::Begin;
        }
        switch (tag.kind) {
            case TagKind::Outside:
                builder.flush();
                openType.clear();
                break;
            case TagKind::Begin:
                builder.begin(word, tag.type);
                openType = tag.type;
                break;
            case TagKind::Inside:
                if (!openType.empty() && openType == tag.type) {
                    builder.extend(word);
                } else {
                    builder.begin(word, tag.type);
                    openType = tag.type;
                }
                break;
            case TagKind::End:
                if (!openType.empty() && openType == tag.type) {
                    builder.extend(word);
                    builder.flush();
                } else {
                    builder.single(word, tag.type);
                }
                openType.clear();
                break;
            case TagKind::Single:
                builder.single(word, tag.type);
                openType.clear();
                break;
        }
    }
    builder.flush();
    return out;
}

}  // namespace ortt
