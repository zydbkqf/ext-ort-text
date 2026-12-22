#include "capability_report.h"

#include <algorithm>
#include <map>
#include <string_view>
#include <utility>
#include <vector>

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

namespace ortt::capability {

namespace {

// Severity order (reference §9.5): failed-permanent > failed-retryable >
// unverified > verified. Encoded as a number so "most severe wins" is one
// comparison instead of a chain of ifs that can disagree with itself.
int severity(Verification value) {
    switch (value) {
        case Verification::Verified:
            return 0;
        case Verification::Unverified:
            return 1;
        case Verification::FailedRetryable:
            return 2;
        case Verification::FailedPermanent:
            return 3;
    }
    return 3;
}

struct Row {
    const char *component;
    const char *language;
    const char *dimension;
    const char *units;        // comma-joined unit ids; empty = no asset unit
    const char *pendingKind;  // empty = a declared, aggregatable dimension
    const char *pendingReason;
    bool memoryOnly;          // pure in-memory rule, no external bytes to verify
    bool hunspellBacked;      // availability follows the Hunspell build flag
    const char *features = "";  // comma-joined UD features for this dimension; empty = none
};

constexpr Row kRows[] = {
    // Tokenizer: Rust tokenizers staticlib, tokenizer.json supplied at load.
    {"tokenizer", "mul", "tokenize", "", "host-supplied",
     "tokenizer.json is supplied by the caller at load; there is no bundled unit to verify before a session is loaded.",
     false, false},
    // Sentence segmenter: in-memory rule, no external asset.
    {"segment", "en", "segment", "", "", "", true, false},
    // CJK segmenter: cppjieba vendored; dictionary pair supplied externally.
    {"segment", "zh", "segment", "dict-jieba", "", "", false, false},
    // Keyword extractor: English rule splitter with the built-in stopword list.
    {"keyword", "en", "extract", "", "", "", true, false},
    // Chinese keyword extraction: word-level boundaries are not promised; CJK
    // ideographs stay single-character candidates only.
    {"keyword", "zh", "extract", "", "not-implemented",
     "Chinese word-level keyword extraction needs a full segmenter; the rule splitter only emits single-character CJK candidates.",
     false, false},
    // Summarizer: in-memory TextRank over sentence overlap.
    {"summarize", "en", "extract", "", "", "", true, false},
    // Completer: English prefix completion over an external dictionary.
    {"completer", "en", "suggest", "completer-dict", "", "", false, false},
    // Readability analyzer: English metrics; Chinese needs jieba segmentation.
    {"readability", "en", "analyze", "syllable-dict", "", "", false, false},
    {"readability", "zh", "analyze", "", "not-implemented",
     "Chinese readability needs jieba segmentation, which is not wired into this analyzer.",
     false, false},
    // Lemmatizer: English dictionary chain only.
    {"lemmatizer", "en", "analyze", "lemma-dict", "", "", false, false},
    {"lemmatizer", "de", "analyze", "", "not-implemented",
     "German lemmatizer dictionary is not shipped and there is no host import path; a rule-only guess must not be reported as a result.",
     false, false},
    {"lemmatizer", "ru", "analyze", "", "not-implemented",
     "Russian lemmatizer dictionary is not shipped and there is no host import path.",
     false, false},
    // Inflector: English paradigm table, supplied externally.
    {"inflector", "en", "analyze", "paradigm-en", "", "", false, false,
     "Degree,Number,Person,Tense,VerbForm"},
    {"inflector", "en", "generate", "paradigm-en", "", "", false, false,
     "Degree,Number,Person,Tense,VerbForm"},
    {"inflector", "en", "paradigm", "paradigm-en", "", "", false, false},
    {"inflector", "es", "paradigm", "", "not-implemented",
     "The Spanish paradigm table is not shipped and has no host import path.",
     false, false},
    {"inflector", "fr", "paradigm", "", "not-implemented",
     "The French paradigm table is not shipped and has no host import path.",
     false, false},
    {"inflector", "de", "analyze", "", "not-implemented",
     "The German dictionary is not shipped; rule-only analysis is not reported as a confirmed reading.",
     false, false},
    {"inflector", "de", "generate", "", "not-implemented",
     "German generation needs a dictionary and a POS-split paradigm table, neither of which is shipped.",
     false, false},
    {"inflector", "de", "paradigm", "", "not-implemented",
     "The German POS-split paradigm is not started.",
     false, false},
    {"inflector", "ru", "analyze", "", "not-implemented",
     "The Russian dictionary is not shipped; rule-only analysis is not reported as confirmed.",
     false, false},
    {"inflector", "ru", "generate", "", "not-implemented",
     "Russian generation relies on aspect and stress alternation, whose source is undecided.",
     false, false},
    {"inflector", "ru", "paradigm", "", "not-implemented",
     "The Russian six-case paradigm source and license are undecided; no table is shipped.",
     false, false},
    // Spell checker: Hunspell-backed English pair (optional build).
    {"spell", "en", "check", "dict-spell-en", "", "", false, true},
    {"spell", "en", "suggest", "dict-spell-en", "", "", false, true},
    // CJK spell checker: external confusion/pinyin tables.
    {"spell", "zh", "check", "dict-zh-confusion", "", "", false, false},
    {"spell", "zh", "suggest", "dict-zh-confusion,dict-zh-pinyin", "", "", false, false},
    // Language detector: fastText vendored; supervised model supplied externally.
    {"lid", "mul", "detect", "", "host-supplied",
     "The fastText supervised model (.ftz/.bin) is supplied by the caller at load; there is no bundled unit to verify before a model is loaded.",
     false, false},
};

constexpr std::size_t kRowCount = sizeof(kRows) / sizeof(kRows[0]);

std::vector<std::string_view> splitUnits(std::string_view list) {
    std::vector<std::string_view> units;
    if (list.empty()) return units;
    std::size_t start = 0;
    while (start <= list.size()) {
        const std::size_t comma = list.find(',', start);
        const std::size_t end = comma == std::string_view::npos ? list.size() : comma;
        if (end > start) units.push_back(list.substr(start, end - start));
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return units;
}

std::vector<std::string> &featureList(LanguageState &language, std::string_view dimension) {
    if (dimension == "analyze") return language.analyzeFeatures;
    if (dimension == "generate") return language.generateFeatures;
    return language.paradigmFeatures;
}

// Merge one dependency unit into the language's asset list. A unit serving
// several dimensions keeps one record; its `serves` list is the union. The
// merged availability/verification follows the same "most severe wins" rule as
// a dimension. A unit with an empty id (the no-unit placeholder) is omitted.
void mergeUnit(LanguageState &language, UnitState state) {
    if (state.unit.empty()) return;
    for (UnitState &existing : language.assets) {
        if (existing.unit != state.unit) continue;
        for (const std::string &serves : state.serves) {
            if (std::find(existing.serves.begin(), existing.serves.end(), serves) ==
                existing.serves.end()) {
                existing.serves.push_back(serves);
            }
        }
        if (state.availability == Availability::Disabled) existing.availability = Availability::Disabled;
        if (severity(state.verification) > severity(existing.verification)) {
            existing.verification = state.verification;
            existing.failure = state.failure;
        }
        return;
    }
    language.assets.push_back(std::move(state));
}

Availability buildAvailability(const Row &row) {
    if (row.hunspellBacked) {
#if defined(HAVE_ORT_TEXT_HUNSPELL)
        return Availability::Enabled;
#else
        return Availability::Disabled;
#endif
    }
    return Availability::Enabled;
}

}  // namespace

const char *availabilityName(Availability value) {
    return value == Availability::Enabled ? "enabled" : "disabled";
}

const char *verificationName(Verification value) {
    switch (value) {
        case Verification::Unverified:
            return "unverified";
        case Verification::Verified:
            return "verified";
        case Verification::FailedPermanent:
            return "failed-permanent";
        case Verification::FailedRetryable:
            return "failed-retryable";
    }
    return "unverified";
}

const char *verificationSeverityName(Verification value) { return verificationName(value); }

DimensionState aggregateDimension(const std::string &dimension,
                                 const std::vector<UnitState> &units) {
    DimensionState result;
    result.dimension = dimension;
    result.verification = Verification::Verified;
    for (const UnitState &unit : units) {
        if (unit.availability == Availability::Disabled) result.availability = Availability::Disabled;
        if (severity(unit.verification) > severity(result.verification)) {
            result.verification = unit.verification;
            result.failure = unit.failure;
        }
    }
    return result;
}

bool LanguageState::full() const {
    for (const DimensionState &dimension : dimensions) {
        if (dimension.availability != Availability::Enabled) return false;
        if (dimension.verification != Verification::Verified) return false;
    }
    return pending.empty();
}

bool ComponentState::full() const {
    if (languages.empty()) return false;
    return std::all_of(languages.begin(), languages.end(),
                       [](const LanguageState &language) { return language.full(); });
}

std::vector<std::string> availableComponents() {
    // Compile-time backend list. completion and textrank are in-memory code and
    // always present; tokenizers/jieba/fasttext are vendored and compiled in;
    // hunspell follows its optional build flag. `runtime` marks the core ABI v1
    // entry that backs the model tasks.
    std::vector<std::string> components{"runtime", "completion", "textrank",
                                        "tokenizers", "jieba", "fasttext"};
#if defined(HAVE_ORT_TEXT_HUNSPELL)
    components.push_back("hunspell");
#endif
    return components;
}

std::vector<ComponentState> describeCapabilities() {
    std::map<std::pair<std::string, std::string>, LanguageState> builders;
    std::vector<std::pair<std::string, std::string>> order;

    for (std::size_t index = 0; index < kRowCount; ++index) {
        const Row &row = kRows[index];
        auto key = std::make_pair(std::string(row.component), std::string(row.language));
        auto inserted = builders.find(key);
        if (inserted == builders.end()) {
            LanguageState fresh;
            fresh.language = row.language;
            inserted = builders.emplace(key, std::move(fresh)).first;
            order.push_back(key);
        }
        LanguageState &language = inserted->second;

        if (row.pendingKind[0] != '\0') {
            language.pending.push_back(
                PendingDimension{row.dimension, row.pendingKind, row.pendingReason});
            continue;
        }

        const Availability availability = buildAvailability(row);
        std::vector<UnitState> dependencies;
        for (std::string_view unit : splitUnits(row.units)) {
            UnitState state;
            state.unit = std::string(unit);
            state.availability = availability;
            // A pure in-memory rule has no external bytes to confirm; an external
            // unit stays unverified until the caller loads and checks its asset.
            state.verification = row.memoryOnly ? Verification::Verified : Verification::Unverified;
            state.serves.push_back(row.dimension);
            dependencies.push_back(std::move(state));
        }
        // A dimension with no unit still records its availability (pure rule).
        if (dependencies.empty() && !row.memoryOnly) {
            UnitState state;
            state.availability = availability;
            state.verification = Verification::Unverified;
            dependencies.push_back(std::move(state));
        }
        language.dimensions.push_back(aggregateDimension(row.dimension, dependencies));
        for (UnitState &dep : dependencies) mergeUnit(language, std::move(dep));

        if (row.features[0] != '\0') {
            std::vector<std::string> &target = featureList(language, row.dimension);
            for (std::string_view feature : splitUnits(row.features)) {
                if (std::find(target.begin(), target.end(), std::string(feature)) == target.end()) {
                    target.push_back(std::string(feature));
                }
            }
        }
    }

    std::vector<ComponentState> components;
    for (const auto &entry : order) {
        const std::string &componentName = entry.first;
        auto component = std::find_if(components.begin(), components.end(),
                                      [&](const ComponentState &value) { return value.component == componentName; });
        if (component == components.end()) {
            components.push_back(ComponentState{componentName, std::nullopt, {}});
            component = std::prev(components.end());
        }
        auto builder = builders.find(entry);
        if (builder == builders.end()) continue;
        component->languages.push_back(std::move(builder->second));
    }
    return components;
}

}  // namespace ortt::capability
