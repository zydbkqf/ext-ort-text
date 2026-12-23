#include "model/engine_decode.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "engine_numeric.h"
#include "text_error.h"
#include "base/word_splitter.h"
#include "base/utf8_offset.h"
#include "utf8proc.h"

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

struct CompoundPunct {
    std::string mark;
    bool capitalize = false;
    bool valid = false;
};

// 15-way compound labels (felflare/bert-restore-punctuation), id 0..14. First
// char is the mark (`O` = none), trailing `O` keeps the case, `U` capitalizes.
struct CompoundEntry {
    const char *label;
    const char *mark;
    bool capitalize;
};

const CompoundEntry kCompoundPunctLabels[] = {
    {"OU", "", true},   {"OO", "", false},  {".O", ".", false},
    {"!O", "!", false}, {",O", ",", false}, {".U", ".", true},
    {"!U", "!", true},  {",U", ",", true},  {":O", ":", false},
    {";O", ";", false}, {":U", ":", true},  {"'O", "'", false},
    {"-O", "-", false}, {"?O", "?", false}, {"?U", "?", true},
};

CompoundPunct parseCompoundPunctLabel(const std::string &label) {
    for (const CompoundEntry &entry : kCompoundPunctLabels) {
        if (label == entry.label) {
            CompoundPunct parsed;
            parsed.mark = entry.mark;
            parsed.capitalize = entry.capitalize;
            parsed.valid = true;
            return parsed;
        }
    }
    return CompoundPunct{};
}

// Upper-case the first code point of the word anchored at UTF-16 unit `start`.
void capitalizeFirstUtf8(std::string &text, int32_t utf16Start) {
    if (utf16Start < 0) return;
    Utf16ByteIndex idx(text);
    if (utf16Start >= idx.unitCount()) return;
    size_t bytePos = idx.byteOffset(utf16Start);
    Utf8CodePoint cp;
    if (!nextUtf8CodePoint(text, bytePos, cp, 0)) return;
    utf8proc_uint8_t encoded[4];
    const utf8proc_ssize_t written = utf8proc_encode_char(
        utf8proc_toupper(static_cast<utf8proc_int32_t>(cp.value)), encoded);
    if (written <= 0) return;
    text.replace(cp.byteStart, cp.byteEnd - cp.byteStart,
                 reinterpret_cast<const char *>(encoded), static_cast<size_t>(written));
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
    if (!labelMap.empty() && labelMap.size() != classes) {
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
        WordPrediction word;
        word.score = scores[best];
        word.start = offsets[run.first].start;
        word.end = offsets[run.last].end;
        word.text = std::string(units.slice(word.start, word.end));
        word.breakBefore = pendingBreak;
        if (labelMap.empty()) {
            // 15-way compound head: raw winner passes through, compound label is
            // parsed into a mark and an optional capitalize action.
            word.labelId = static_cast<int32_t>(best);
            if (best < id2label.size()) word.label = id2label[best];
            const CompoundPunct compound = parseCompoundPunctLabel(word.label);
            if (!compound.valid) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "punctuation compound label is not a recognized 15-way tag");
            }
            word.mark = compound.mark;
            word.capitalize = compound.capitalize;
        } else {
            if (best >= labelMap.size()) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "punctuation labelMap does not cover the predicted class");
            }
            const int32_t contractId = labelMap[best];
            word.labelId = contractId;
            if (contractId >= 0 && contractId < static_cast<int32_t>(id2label.size())) {
                word.label = id2label[contractId];
            }
        }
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

std::string assemblePunctuationText(std::string_view source,
                                    const std::vector<PunctAssemblyEdit> &edits) {
    // Capitalize on the pristine source copy first: anchors are source offsets.
    // A case change may alter the UTF-8 byte length, so starts are processed in
    // descending order to protect earlier anchors that have not been handled
    // yet. Marks are inserted only after capitalization, so an earlier mark
    // never pushes a later word's capitalize anchor off its first letter.
    std::string text(source);
    std::vector<const PunctAssemblyEdit *> capitalized;
    capitalized.reserve(edits.size());
    for (const auto &edit : edits) {
        if (edit.capitalize) capitalized.push_back(&edit);
    }
    std::stable_sort(capitalized.begin(), capitalized.end(),
                     [](const PunctAssemblyEdit *a, const PunctAssemblyEdit *b) {
                         return a->start > b->start;
                     });
    for (const auto *edit : capitalized) {
        capitalizeFirstUtf8(text, edit->start);
    }

    std::vector<PunctAssemblyEdit> ordered = edits;
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const PunctAssemblyEdit &a, const PunctAssemblyEdit &b) {
                         return a.position < b.position;
                     });

    // Insert marks after their words against the assembled text. A mark sits
    // after its own word and never revisits another word's start.
    Utf16ByteIndex units(text);
    std::string assembled;
    assembled.reserve(text.size() + ordered.size());
    int32_t cursor = 0;
    size_t i = 0;
    const int64_t utf16End = utf16Length(text);
    while (i < ordered.size()) {
        const int32_t position = ordered[i].position;
        const std::string_view before = units.slice(cursor, position);
        assembled.append(before.data(), before.size());
        while (i < ordered.size() && ordered[i].position == position) {
            assembled += ordered[i].mark;
            ++i;
        }
        cursor = position;
    }
    const std::string_view tail = units.slice(cursor, static_cast<int32_t>(utf16End));
    assembled.append(tail.data(), tail.size());
    return assembled;
}

}  // namespace ortt
