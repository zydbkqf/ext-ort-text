/*
 * Native engine unit/stress harness for the text pure-C++ heads.  It never
 * touches Zend, the core ABI or ORT: it exercises the numeric pooling /
 * activation, the subword aggregation and BIO merge, the rerank scoring and the
 * NLI softmax directly against synthetic tensors.  Build and run through
 * tests/run-engine-tests.sh (also wired under ASan/UBSan by the sanitizer job).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "model/engine_numeric.h"
#include "model/engine_decode.h"
#include "model/engine_score.h"
#include "model/engine_match.h"
#include "model/pair_budget.h"
#include "text_error.h"
#include "rule/text_rank_engine.h"
#include "rule/keyword_extractor.h"
#include "rule/sentence_segmenter.h"
#include "base/word_splitter.h"
#include "base/sentence_break.h"
#include "base/lemma_key.h"
#include "base/sha256.h"
#include "base/path_absolute.h"
#include "base/grapheme.h"
#include "base/sentence_spans.h"
#include "capability_report.h"
#include "dependency/dependency_aligner.h"
#include "dependency/dependency_decoder.h"
#include "rewrite/rewrite_decode.h"
#include "rewrite/rewrite_guard.h"
#include "rewrite/rewrite_profile.h"
#include "model/model_runner.h"
#include "tokenizer/tokenizer_adapter.hpp"
#include "utf8proc.h"

// Controllable tokenizer ABI stub state (defined in tokenizer_abi_stub.cpp).
extern int g_abi_stub_v2_fail_first;
extern int g_abi_stub_v2_calls;
extern int g_abi_stub_v2_restore_calls;
extern size_t g_abi_stub_v2_max_length;
extern int32_t g_abi_stub_v2_strategy;
extern int g_abi_stub_set_calls;
extern int g_abi_stub_v2_installed;
extern int g_abi_stub_return_empty;

// The runner's zval entry points are never called here, so a null placeholder
// only satisfies the link; tests inject a fake SessionExecutor instead. The
// tokenizer adapter is linked against the ABI stub in tokenizer_abi_stub.cpp.
std::unique_ptr<ortt::SessionExecutor> ortt::makeBridgeExecutor(zval *) {
    return nullptr;
}

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char *name) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s\n", name);
    } else {
        std::printf("ok   %s\n", name);
    }
}

bool approx(double a, double b, double eps = 1e-5) {
    return std::fabs(a - b) <= eps;
}

struct StubSeq2SeqRunner : public ortt::Seq2SeqRunner {
    ortt::Seq2SeqResult result;
    ortt::Seq2SeqResult run(const ortt::Seq2SeqRequest &) override { return result; }
};

struct StubTokenizerSink : public ortt::TokenizerSink {
    ortt::TokenizerError decodeRc = ortt::TokenizerError::None;
    std::string decodedText;
    ortt::TokenizerError encode(std::string_view, bool,
                                ortt::TokenizedSequence &out) const override {
        out.ids = {1};
        out.wordIds = {0};
        out.specialMask = {0};
        return ortt::TokenizerError::None;
    }
    ortt::TokenizerError decode(const std::vector<int32_t> &, bool,
                                std::string &out) const override {
        if (decodeRc != ortt::TokenizerError::None) return decodeRc;
        out = decodedText;
        return ortt::TokenizerError::None;
    }
};

struct FakeSessionExecutor : public ortt::SessionExecutor {
    struct RecordedInput {
        std::vector<uint8_t> bytes;
        std::vector<int64_t> shape;
        int32_t dtype = 0;
    };
    std::vector<RecordedInput> inputs;
    std::vector<ortt::CoreOutput> outputs;
    std::vector<std::string> outputNames;

    ortt::CoreRunResult run(const std::vector<ortt::RunInputDesc> &descs) override {
        inputs.clear();
        for (const auto &d : descs) {
            RecordedInput rec;
            rec.shape = d.shape;
            rec.dtype = d.dtype;
            rec.bytes.assign(static_cast<const uint8_t *>(d.data),
                             static_cast<const uint8_t *>(d.data) + d.dataSize);
            inputs.push_back(std::move(rec));
        }
        ortt::CoreRunResult res;
        res.available = true;
        res.runOk = true;
        res.outputs = outputs;
        res.outputNames = outputNames;
        return res;
    }
};

}  // namespace

int main() {
    using namespace ortt;

    /* ---- Absolute path classification ---------------------------------- */
    {
#if defined(_WIN32)
        check(isAbsolutePath("C:\\foo"), "windows drive backslash is absolute");
        check(isAbsolutePath("C:/foo"), "windows drive forward slash is absolute");
        check(isAbsolutePath("\\\\server\\share"), "windows UNC backslash is absolute");
        check(isAbsolutePath("//server/share"), "windows UNC forward slash is absolute");
        check(!isAbsolutePath("\\foo"), "single leading backslash is not absolute");
        check(!isAbsolutePath("C:foo"), "drive-relative path is not absolute");
#else
        check(isAbsolutePath("/abs/path"), "POSIX root path is absolute");
        check(!isAbsolutePath("\\foo"), "leading backslash is not a POSIX absolute path");
        check(!isAbsolutePath("C:foo"), "drive-relative path is not absolute");
        check(!isAbsolutePath("C:\\foo"), "windows drive path is not a POSIX absolute path");
        check(!isAbsolutePath("\\\\server\\share"), "windows UNC is not a POSIX absolute path");
        check(!isAbsolutePath("./rel"), "dot-slash path is relative");
        check(!isAbsolutePath("../rel"), "dot-dot-slash path is relative");
#endif
        check(!isAbsolutePath(""), "empty path is not absolute");

        // UNC must carry a non-empty server and share; incomplete forms reject.
        check(isValidUncPath("\\\\server\\share"), "UNC backslash server+share is valid");
        check(isValidUncPath("//server/share"), "UNC forward slash server+share is valid");
        check(!isValidUncPath("\\\\"), "bare double separator is not a UNC path");
        check(!isValidUncPath("//"), "bare double slash is not a UNC path");
        check(!isValidUncPath("\\\\server"), "UNC without share is rejected");
        check(!isValidUncPath("\\\\server\\"), "UNC with empty share is rejected");
        check(!isValidUncPath("\\\\\\\\"), "UNC with empty server is rejected");
    }

    /* ---- Activation ---------------------------------------------------- */
    {
        const float raw[] = {1.0f, -2.0f, 0.0f};
        auto none = activate(raw, 3, Activation::None);
        check(none[0] == 1.0f && none[1] == -2.0f && none[2] == 0.0f,
              "activation None is the identity");

        auto soft = activate(raw, 3, Activation::Softmax);
        double sum = 0.0;
        for (float v : soft) sum += v;
        check(approx(sum, 1.0) && approx(soft[0], 0.705, 1e-3),
              "softmax normalises to 1 and keeps the peak");

        auto sig = activate(raw, 3, Activation::Sigmoid);
        check(approx(sig[2], 0.5) && sig[0] > sig[2] && sig[1] < sig[2],
              "sigmoid centres at 0.5 and orders by logit");
    }

    /* ---- Pooling -------------------------------------------------------- */
    {
        // 1 row, 2 tokens, 2 dims.
        const float hidden[] = {1.0f, 3.0f, 3.0f, 3.0f};
        const uint8_t maskAll[] = {1, 1};
        const uint8_t maskFirst[] = {1, 0};

        auto mean = poolSequences(hidden, 1, 2, 2, maskAll, Pooling::Mean);
        check(approx(mean[0], 2.0) && approx(mean[1], 3.0), "mean pools masked tokens");

        auto meanMasked = poolSequences(hidden, 1, 2, 2, maskFirst, Pooling::Mean);
        check(approx(meanMasked[0], 1.0) && approx(meanMasked[1], 3.0),
              "mean skips padding positions");

        auto max = poolSequences(hidden, 1, 2, 2, maskAll, Pooling::Max);
        check(approx(max[0], 3.0) && approx(max[1], 3.0), "max pools elementwise");

        auto cls = poolSequences(hidden, 1, 2, 2, maskAll, Pooling::Cls);
        check(approx(cls[0], 1.0) && approx(cls[1], 3.0), "CLS takes the first token");

        const uint8_t maskNone[] = {0, 0};
        auto meanEmpty = poolSequences(hidden, 1, 2, 2, maskNone, Pooling::Mean);
        check(meanEmpty[0] == 0.0f && meanEmpty[1] == 0.0f,
              "a fully masked mean row degrades to zeros");
    }

    /* ---- L2 normalisation / cosine -------------------------------------- */
    {
        std::vector<float> v = {3.0f, 4.0f};
        normalizeL2(v.data(), v.size());
        double norm = 0.0;
        for (float x : v) norm += x * x;
        check(approx(norm, 1.0) && approx(v[0], 0.6) && approx(v[1], 0.8),
              "L2 normalise a finite vector");

        std::vector<float> zero = {0.0f, 0.0f};
        normalizeL2(zero.data(), zero.size());
        check(zero[0] == 0.0f && zero[1] == 0.0f, "a zero vector stays zeros");

        const float a[] = {1.0f, 0.0f};
        const float b[] = {1.0f, 0.0f};
        const float c[] = {-1.0f, 0.0f};
        const float d[] = {0.0f, 1.0f};
        const float z[] = {0.0f, 0.0f};
        check(approx(cosineSimilarity(a, b, 2), 1.0), "cosine same direction = 1");
        check(approx(cosineSimilarity(a, c, 2), -1.0), "cosine opposite = -1");
        check(approx(cosineSimilarity(a, d, 2), 0.0), "cosine orthogonal = 0");
        check(approx(cosineSimilarity(z, a, 2), 0.0), "cosine with a zero vector = 0");
    }

    /* ---- Subword aggregation -------------------------------------------- */
    {
        // text "ab" (two UTF-16 units); two subwords share word 0, token 2 is
        // a special -1 position.
        const std::string text = "ab";
        const std::vector<int32_t> wordIds = {0, 0, -1};
        const std::vector<Utf16Span> offsets = {{0, 1}, {1, 2}, {0, 0}};
        const std::vector<std::string> labels = {"PER", "O"};
        // Token 0 leans class 0; token 1 leans class 1 but less strongly.
        const float logits[] = {2.0f, 0.0f, 0.5f, 2.0f, 0.0f, 0.0f};

        auto words = aggregateRow(logits, 3, 2, wordIds, offsets, text,
                                 Activation::None, NerAggregation::Simple, labels);
        check(words.size() == 1, "aggregate skips the -1 special position");
        if (words.size() == 1) {
            check(words[0].text == "ab" && words[0].start == 0 && words[0].end == 2,
                  "aggregated word span covers the shared subwords");
            check(words[0].labelId == 0 && words[0].label == "PER",
                  "simple averaging keeps the winning class");
        }

        auto first = aggregateRow(logits, 3, 2, wordIds, offsets, text,
                                  Activation::None, NerAggregation::First, labels);
        check(first.size() == 1 && first[0].labelId == 0,
              "first aggregation keeps the opening subword");

        // Exact class tie keeps the smallest class id deterministically.
        const float tie[] = {1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        auto tied = aggregateRow(tie, 3, 2, wordIds, offsets, text,
                                 Activation::None, NerAggregation::Simple, labels);
        check(tied.size() == 1 && tied[0].labelId == 0,
              "aggregate argmax breaks an exact tie by the smallest class id");

        // A non-finite token logit is rejected instead of letting the argmax
        // pick an index by comparison with NaN.
        bool rejected = false;
        try {
            const float bad[] = {0.0f / 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            aggregateRow(bad, 3, 2, wordIds, offsets, text,
                         Activation::None, NerAggregation::Simple, labels);
        } catch (const ortt::TextError &e) {
            rejected = e.code() == ortt::TextErrorCode::InferenceFailed;
        }
        check(rejected, "aggregate rejects a non-finite score");
    }

    /* ---- Punctuation aggregation + raw-to-contract remap ------------------ */
    {
        const std::string text = "ab";
        const std::vector<int32_t> wordIds = {0, 0, -1};
        const std::vector<Utf16Span> offsets = {{0, 1}, {1, 2}, {0, 0}};
        const std::vector<std::string> labels = {"none", "comma", "period", "question", "exclamation"};
        // Raw 5 classes: 0 QUESTIONMARK -> question(3), 1 EXCL -> exclamation(4),
        // 2 COMMA -> comma(1), 3 O -> none(0), 4 PERIOD -> period(2).
        const std::vector<int32_t> labelMap = {3, 4, 1, 0, 2};

        // Raw class 4 (PERIOD) wins -> contract period(2).
        const float period[] = {
            0, 0, 0, 0, 2.0f,
            0, 0, 0, 0, 1.0f,
            0, 0, 0, 0, 0};
        auto wPeriod = aggregatePunctRow(period, 3, 5, wordIds, offsets, text,
                                        Activation::None, NerAggregation::Simple, labels, labelMap);
        check(wPeriod.size() == 1 && wPeriod[0].labelId == 2 && wPeriod[0].label == "period",
              "punct remaps raw PERIOD to contract period");

        // Raw class 0 (QUESTIONMARK) wins -> contract question(3).
        const float question[] = {
            2.0f, 0, 0, 0, 0,
            1.0f, 0, 0, 0, 0,
            0, 0, 0, 0, 0};
        auto wQuestion = aggregatePunctRow(question, 3, 5, wordIds, offsets, text,
                                          Activation::None, NerAggregation::Simple, labels, labelMap);
        check(wQuestion.size() == 1 && wQuestion[0].labelId == 3 && wQuestion[0].label == "question",
              "punct remaps raw QUESTIONMARK to contract question");

        // Raw class 1 (EXLAMATIONMARK) wins -> contract exclamation(4), restoring '!'.
        const float excl[] = {
            0, 2.0f, 0, 0, 0,
            0, 1.0f, 0, 0, 0,
            0, 0, 0, 0, 0};
        auto wExcl = aggregatePunctRow(excl, 3, 5, wordIds, offsets, text,
                                      Activation::None, NerAggregation::Simple, labels, labelMap);
        check(wExcl.size() == 1 && wExcl[0].labelId == 4 && wExcl[0].label == "exclamation",
              "punct remaps raw EXLAMATIONMARK to contract exclamation");

        // Raw class 3 (O) wins -> contract none(0).
        const float o[] = {
            0, 0, 0, 2.0f, 0,
            0, 0, 0, 1.0f, 0,
            0, 0, 0, 0, 0};
        auto wNone = aggregatePunctRow(o, 3, 5, wordIds, offsets, text,
                                      Activation::None, NerAggregation::Simple, labels, labelMap);
        check(wNone.size() == 1 && wNone[0].labelId == 0 && wNone[0].label == "none",
              "punct remaps raw O to contract none");

        bool rejected = false;
        try {
            const float bad[] = {0.0f / 0.0f, 0, 0, 0, 0,  0, 0, 0, 0, 0,  0, 0, 0, 0, 0};
            aggregatePunctRow(bad, 3, 5, wordIds, offsets, text,
                              Activation::None, NerAggregation::Simple, labels, labelMap);
        } catch (const ortt::TextError &e) {
            rejected = e.code() == ortt::TextErrorCode::InferenceFailed;
        }
        check(rejected, "punct aggregate rejects a non-finite score");

        // labelMap must match the class axis; a size mismatch is a contract
        // error, not an out-of-bounds map lookup.
        bool mapRejected = false;
        try {
            const std::vector<int32_t> shortMap = {3, 0, 1, 0};
            aggregatePunctRow(period, 3, 5, wordIds, offsets, text,
                              Activation::None, NerAggregation::Simple, labels, shortMap);
        } catch (const ortt::TextError &e) {
            mapRejected = e.code() == ortt::TextErrorCode::ModelContractMismatch;
        }
        check(mapRejected, "punct rejects labelMap size mismatch");

        // A pure-punctuation token (valid word id but no word character) is
        // existing text structure: it must not surface a recoverable mark.
        {
            const std::string punctText = "a.";
            const std::vector<int32_t> pWordIds = {0, 1};
            const std::vector<Utf16Span> pOffsets = {{0, 1}, {1, 2}};
            const float pLogits[] = {
                0, 0, 0, 0, 2.0f,  // "a"
                0, 0, 0, 0, 2.0f}; // "."
            auto w = aggregatePunctRow(pLogits, 2, 5, pWordIds, pOffsets, punctText,
                                      Activation::None, NerAggregation::Simple, labels, labelMap);
            check(w.size() == 1 && w[0].text == "a" && w[0].start == 0 && w[0].end == 1,
                  "punct skips a pure-punctuation token");
        }

        // First keeps the opening subword; Max takes the strongest per-class vote.
        {
            const std::vector<int32_t> twoWordIds = {0, 0, -1};
            const std::vector<Utf16Span> twoOffsets = {{0, 1}, {1, 2}, {0, 0}};
            // token0 leans class 0, token1 leans class 4.
            const float firstMax[] = {
                2.0f, 0, 0, 0, 0.0f,
                0.1f, 0, 0, 0, 3.0f,
                0, 0, 0, 0, 0};
            auto first = aggregatePunctRow(firstMax, 3, 5, twoWordIds, twoOffsets, text,
                                          Activation::None, NerAggregation::First, labels, labelMap);
            check(first.size() == 1 && first[0].labelId == 3,
                  "punct first aggregation keeps the opening subword");
            auto max = aggregatePunctRow(firstMax, 3, 5, twoWordIds, twoOffsets, text,
                                        Activation::None, NerAggregation::Max, labels, labelMap);
            check(max.size() == 1 && max[0].labelId == 2,
                  "punct max aggregation takes the strongest per-class vote");
        }

        // A supplementary-plane ideograph occupies two UTF-16 units; the span
        // must keep the code-unit offsets, not byte or code-point length.
        {
            const std::string supp = "𠀀";
            const std::vector<int32_t> sWordIds = {0};
            const std::vector<Utf16Span> sOffsets = {{0, 2}};
            const float sLogits[] = {0, 0, 0, 0, 2.0f};
            auto w = aggregatePunctRow(sLogits, 1, 5, sWordIds, sOffsets, supp,
                                       Activation::None, NerAggregation::Simple, labels, labelMap);
            check(w.size() == 1 && w[0].start == 0 && w[0].end == 2 && w[0].text == supp,
                  "punct keeps supplementary-plane UTF-16 span");
        }
    }

    /* ---- 15-way compound head: pass-through label, mark + capitalize ------ */
    {
        const std::string text = "ab";
        const std::vector<int32_t> wordIds = {0, 0, -1};
        const std::vector<Utf16Span> offsets = {{0, 1}, {1, 2}, {0, 0}};
        const std::vector<std::string> compoundLabels = {
            "OU", "OO", ".O", "!O", ",O", ".U", "!U", ",U",
            ":O", ";O", ":U", "'O", "-O", "?O", "?U"};
        const std::vector<int32_t> noMap;  // empty = compound head, no remap

        auto compoundLogits = [](int winner) {
            std::vector<float> v(45, 0.0f);
            v[0 * 15 + winner] = 2.0f;
            v[1 * 15 + winner] = 1.0f;
            return v;
        };

        // .U (id 5): period plus capitalize the first letter.
        auto wPeriodUpper = aggregatePunctRow(compoundLogits(5).data(), 3, 15, wordIds,
                                              offsets, text, Activation::None,
                                              NerAggregation::Simple, compoundLabels, noMap);
        check(wPeriodUpper.size() == 1 && wPeriodUpper[0].labelId == 5 &&
                  wPeriodUpper[0].label == ".U" && wPeriodUpper[0].mark == "." &&
                  wPeriodUpper[0].capitalize,
              "15-way parses .U into period + capitalize");

        // !O (id 3): exclamation mark, keep the case.
        auto wExcl = aggregatePunctRow(compoundLogits(3).data(), 3, 15, wordIds,
                                       offsets, text, Activation::None,
                                       NerAggregation::Simple, compoundLabels, noMap);
        check(wExcl.size() == 1 && wExcl[0].labelId == 3 && wExcl[0].label == "!O" &&
                  wExcl[0].mark == "!" && !wExcl[0].capitalize,
              "15-way parses !O into exclamation without capitalize");

        // OO (id 1): no mark and no capitalize action.
        auto wNone = aggregatePunctRow(compoundLogits(1).data(), 3, 15, wordIds,
                                       offsets, text, Activation::None,
                                       NerAggregation::Simple, compoundLabels, noMap);
        check(wNone.size() == 1 && wNone[0].labelId == 1 && wNone[0].label == "OO" &&
                  wNone[0].mark.empty() && !wNone[0].capitalize,
              "15-way parses OO as a no-op");

        // OU (id 0): capitalize alone, no mark; the raw id 0 must not be treated
        // as the five-label "none" skip.
        auto wUpperOnly = aggregatePunctRow(compoundLogits(0).data(), 3, 15, wordIds,
                                           offsets, text, Activation::None,
                                           NerAggregation::Simple, compoundLabels, noMap);
        check(wUpperOnly.size() == 1 && wUpperOnly[0].labelId == 0 &&
                  wUpperOnly[0].label == "OU" && wUpperOnly[0].mark.empty() &&
                  wUpperOnly[0].capitalize,
              "15-way keeps id 0 OU as a capitalize-only action");

        // An unknown compound tag is a contract mismatch, not a silent no-op.
        bool compoundRejected = false;
        try {
            const std::vector<std::string> badLabels = {"XX"};
            std::vector<float> badLogits(15, 0.0f);
            badLogits[0] = 2.0f;
            aggregatePunctRow(badLogits.data(), 1, 1, wordIds, offsets, text,
                              Activation::None, NerAggregation::Simple, badLabels, noMap);
        } catch (const ortt::TextError &e) {
            compoundRejected = e.code() == ortt::TextErrorCode::ModelContractMismatch;
        }
        check(compoundRejected, "15-way rejects an unrecognized compound tag");
    }

    /* ---- Punctuator assembly: a mark must not shift a later capitalize anchor */
    {
        // "ab cd": the first word inserts '.' after it; the second word
        // capitalizes its first letter. The mark sits after the first word and
        // must not push the second word's start onto the space.
        std::vector<ortt::PunctAssemblyEdit> edits;
        edits.push_back({0, 2, ".", false});
        edits.push_back({3, 5, "", true});
        const std::string assembled = ortt::assemblePunctuationText("ab cd", edits);
        check(assembled == "ab. Cd",
              "punct assembly keeps a later capitalize anchor after a mark");

        // Both words capitalize; the first also carries a mark.
        std::vector<ortt::PunctAssemblyEdit> both;
        both.push_back({0, 2, ".", true});
        both.push_back({3, 5, "", true});
        const std::string bothOut = ortt::assemblePunctuationText("ab cd", both);
        check(bothOut == "Ab. Cd", "punct assembly capitalizes both words across a mark");

        // A non-BMP character (surrogate pair) sits inside the first word; the
        // UTF-16 anchors must still land correctly across the pair.
        std::vector<ortt::PunctAssemblyEdit> astr;
        astr.push_back({0, 3, ".", false});
        astr.push_back({4, 7, "", true});
        const std::string astrOut = ortt::assemblePunctuationText("a😀 bcd", astr);
        check(astrOut == "a😀. Bcd",
              "punct assembly keeps offsets across a non-BMP surrogate pair");

        // The leading non-BMP code point has no uppercase mapping; it must be
        // preserved byte-for-byte instead of being damaged by the case pass.
        std::vector<ortt::PunctAssemblyEdit> bmp;
        bmp.push_back({0, 4, ".", true});
        bmp.push_back({5, 7, "", true});
        const std::string bmpOut = ortt::assemblePunctuationText("😀bc de", bmp);
        check(bmpOut == "😀bc. De",
              "non-BMP leading code point survives capitalize without byte damage");
    }

    /* ---- ProbeTruncationGuard restore/retry against the ABI stub ---- */
    {
        auto resetStub = []() {
            g_abi_stub_v2_fail_first = 0;
            g_abi_stub_v2_calls = 0;
            g_abi_stub_v2_restore_calls = 0;
            g_abi_stub_v2_max_length = 0;
            g_abi_stub_v2_strategy = -1;
            g_abi_stub_set_calls = 0;
            g_abi_stub_v2_installed = 0;
            g_abi_stub_return_empty = 0;
        };
        auto makeAdapter = [](bool withTruncation) {
            ortt::TokenizerError err = ortt::TokenizerError::None;
            auto adapter = ortt::TokenizerAdapter::fromJson("{}", &err);
            check(err == ortt::TokenizerError::None, "stub adapter builds");
            if (withTruncation) {
                adapter->setTruncation(16, ortt::PairTruncationStrategy::OnlySecond);
            }
            return adapter;
        };

        // 1. First restore succeeds: the prior truncation is re-installed.
        resetStub();
        {
            auto a = makeAdapter(true);
            {
                ortt::TokenizerAdapter::ProbeTruncationGuard guard(*a);
                check(guard.ok(), "guard engages on a configured truncation");
                check(guard.restore(), "guard restore succeeds on first attempt");
            }
            check(a->hasTruncation(), "truncation re-enabled after successful restore");
            check(g_abi_stub_v2_strategy == 1, "restore installs the saved strategy");
        }

        // 2. First restore fails: the caller sees failure and local truncation
        //    is left off rather than reported as restored.
        resetStub();
        g_abi_stub_v2_fail_first = 2;
        {
            auto a = makeAdapter(true);
            {
                ortt::TokenizerAdapter::ProbeTruncationGuard guard(*a);
                check(!guard.restore(), "guard restore reports the first failure");
            }
            check(!a->hasTruncation(), "local truncation stays off after failed restore");
        }

        // 3. First restore fails, destructor retry succeeds: prior config is back.
        resetStub();
        g_abi_stub_v2_fail_first = 1;
        {
            auto a = makeAdapter(true);
            {
                ortt::TokenizerAdapter::ProbeTruncationGuard guard(*a);
                check(!guard.restore(), "explicit restore loses on the first attempt");
            }
            check(a->hasTruncation(), "destructor retry restores truncation");
            check(a->activeStrategy() == ortt::PairTruncationStrategy::OnlySecond,
                  "destructor retry restores the saved strategy");
            check(g_abi_stub_v2_restore_calls == 2, "destructor retries the restore once");
            check(g_abi_stub_v2_max_length == 16, "retry restores the saved max length");
        }

        // 4. Persistent failure: both attempts fail and truncation stays off.
        resetStub();
        g_abi_stub_v2_fail_first = 2;
        {
            auto a = makeAdapter(true);
            {
                ortt::TokenizerAdapter::ProbeTruncationGuard guard(*a);
                check(!guard.restore(), "first restore fails on persistent loss");
            }
            check(!a->hasTruncation(), "truncation stays off after two restore failures");
            check(g_abi_stub_v2_restore_calls == 2, "restore attempted twice on persistent failure");
        }

        // 5. No configured truncation: the guard is a no-op and makes no ABI call.
        resetStub();
        {
            auto a = makeAdapter(false);
            ortt::TokenizerAdapter::ProbeTruncationGuard guard(*a);
            check(guard.ok(), "guard is a no-op without configured truncation");
            check(guard.restore(), "no-op guard restore reports success");
            check(g_abi_stub_set_calls == 0 && g_abi_stub_v2_calls == 0,
                  "no truncation ABI call without configured truncation");
        }

        // 6. A zero-length encode result carries null array pointers; the adapter
        //    must not form a [null, null + 0) range on any array.
        resetStub();
        g_abi_stub_return_empty = 1;
        {
            auto a = makeAdapter(false);

            ortt::TokenizedSequence seq;
            auto err = a->encode("", false, seq);
            check(err == ortt::TokenizerError::None, "empty single-sequence encode succeeds");
            check(seq.ids.empty() && seq.wordIds.empty() && seq.specialMask.empty() &&
                      seq.offsets.empty() && seq.tokens.empty(),
                  "empty sequence leaves every array clear");

            ortt::TokenizedPair pair;
            auto perr = a->encodePair("", "", false, pair);
            check(perr == ortt::TokenizerError::EncodeFailed, "empty pair is rejected by layout");
            check(pair.ids.empty() && pair.tokens.empty(), "rejected pair leaves arrays clear");
        }
        g_abi_stub_return_empty = 0;
    }

    /* ---- BIO / BIOES entity merge ---------------------------------------- */
    {
        const std::string input = "abcdefg";  // 7 UTF-16 units
        std::vector<WordPrediction> words;
        WordPrediction w1; w1.label = "B-PER"; w1.start = 0; w1.end = 2; w1.score = 0.9f;
        WordPrediction w2; w2.label = "I-PER"; w2.start = 2; w2.end = 4; w2.score = 0.8f;
        WordPrediction w3; w3.label = "O"; w3.start = 4; w3.end = 5; w3.score = 0.7f;
        WordPrediction w4; w4.label = "S-LOC"; w4.start = 6; w4.end = 7; w4.score = 0.6f;
        words.push_back(w1); words.push_back(w2); words.push_back(w3); words.push_back(w4);

        auto entities = decodeEntities(words, input, NerScheme::Bio);
        check(entities.size() == 2, "BIO merges one PER entity and one S-LOC entity");
        if (entities.size() == 2) {
            check(entities[0].label == "PER" && entities[0].text == "abcd" &&
                      entities[0].start == 0 && entities[0].end == 4,
                  "merged entity spans the whole run");
            check(entities[1].label == "LOC" && entities[1].text == "g",
                  "single-tag S-LOC emits its own entity");
        }
    }

    /* ---- Fault-tolerant BIO/BIOES transitions ---------------------------- */
    {
        // A dangling I-X with no compatible B/I predecessor opens a new entity.
        std::vector<WordPrediction> dangling;
        WordPrediction di; di.label = "I-PER"; di.start = 0; di.end = 2; di.score = 0.8f;
        dangling.push_back(di);
        auto de = decodeEntities(dangling, "ab", NerScheme::Bio);
        check(de.size() == 1 && de[0].label == "PER" && de[0].text == "ab",
              "dangling I-X opens a new entity in BIO");

        // I-Y following B-X with X != Y closes the prior entity and opens a new one.
        std::vector<WordPrediction> clash;
        WordPrediction cp; cp.label = "B-PER"; cp.start = 0; cp.end = 2; cp.score = 0.9f;
        WordPrediction ci; ci.label = "I-ORG"; ci.start = 2; ci.end = 4; ci.score = 0.7f;
        clash.push_back(cp); clash.push_back(ci);
        auto ce = decodeEntities(clash, "abcd", NerScheme::Bio);
        check(ce.size() == 2 && ce[0].label == "PER" && ce[0].text == "ab" &&
                  ce[1].label == "ORG" && ce[1].text == "cd",
              "type-conflicting I-Y closes the prior entity and opens a new one");

        // An unclosed B/I BIOES run closes at the sequence tail.
        std::vector<WordPrediction> open;
        WordPrediction ob; ob.label = "B-PER"; ob.start = 0; ob.end = 2; ob.score = 0.9f;
        WordPrediction oi; oi.label = "I-PER"; oi.start = 2; oi.end = 4; oi.score = 0.8f;
        open.push_back(ob); open.push_back(oi);
        auto oe = decodeEntities(open, "abcd", NerScheme::Bioes);
        check(oe.size() == 1 && oe[0].label == "PER" && oe[0].text == "abcd",
              "unclosed BIOES B/I run closes at sequence end");
    }

    /* ---- Boundary across an unmapped slot ------------------------------- */
    {
        // Token 1 is an unmapped special position; the two words on either side
        // must not be merged into one entity across it.
        const std::string text = "abc";
        const std::vector<int32_t> wordIds = {0, -1, 1};
        const std::vector<Utf16Span> offsets = {{0, 1}, {0, 0}, {1, 2}};
        const std::vector<std::string> labels = {"PER", "O"};
        const float logits[] = {2.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f};
        auto words = aggregateRow(logits, 3, 2, wordIds, offsets, text,
                                  Activation::None, NerAggregation::Simple, labels);
        check(words.size() == 2 && words[0].breakBefore == false && words[1].breakBefore == true,
              "aggregate marks the word after an unmapped slot as broken");
        auto boundary = decodeEntities(words, text, NerScheme::Bio);
        check(boundary.size() == 2 && boundary[0].text == "a" && boundary[1].text == "b",
              "entities do not join across an unmapped token");
    }

    /* ---- Rerank score transform ----------------------------------------- */
    {
        const float one[] = {0.75f};
        const float zero[] = {0.0f};
        check(approx(combineScore(one, 1, ScoreMode::Logit, 0), 0.75),
              "logit mode returns the single score as-is");
        check(approx(combineScore(zero, 1, ScoreMode::Sigmoid, 0), 0.5),
              "sigmoid(0) = 0.5");

        const float two[] = {1.0f, 1.0f};
        check(approx(combineScore(two, 2, ScoreMode::Softmax1, 1), 0.5),
              "softmax1 splits a two-column tie");

        check(!std::isfinite(combineScore(two, 2, ScoreMode::Logit, 0)),
              "logit rejects a two-column output");
        check(!std::isfinite(combineScore(one, 1, ScoreMode::Softmax1, 1)),
              "softmax1 rejects a one-column output");

        std::vector<RankedScore> ranked = {{0, 0.3}, {1, 0.9}, {2, 0.9}};
        sortAndTruncate(ranked, SIZE_MAX);
        check(ranked.size() == 3 && ranked[0].index == 1 && ranked[1].index == 2 &&
                  ranked[2].index == 0,
              "descending order breaks ties by original index");
        sortAndTruncate(ranked, 2);
        check(ranked.size() == 2 && ranked[1].index == 2, "topK truncates the prefix");

        std::vector<RankedScore> empty = {{0, 0.3}, {1, 0.9}};
        sortAndTruncate(empty, 0);
        check(empty.empty(), "topK 0 truncates to an empty set");
    }

    /* ---- NLI softmax ----------------------------------------------------- */
    {
        const float neutral[] = {0.0f, 0.0f, 0.0f};
        std::string err;
        auto nli = summarizeNliRow(neutral, 3, 0, 1, 2, &err);
        check(nli.has_value() && approx(nli->entailment, 1.0 / 3) &&
                  approx(nli->neutral, 1.0 / 3) && approx(nli->contradiction, 1.0 / 3),
              "NLI softmax distributes a tie evenly");

        const float two[] = {1.0f, 2.0f};
        check(!summarizeNliRow(two, 2, 0, 1, 2, &err).has_value(),
              "NLI rejects a non-three-column row");
        check(!summarizeNliRow(neutral, 3, 0, 0, 2, &err).has_value(),
              "NLI rejects duplicate column indices");

        // Non-default column order: labels are located by index, not position.
        const float shuffled[] = {1.0f, 2.0f, 3.0f};
        auto sn = summarizeNliRow(shuffled, 3, 2, 0, 1, &err);
        check(sn.has_value() && approx(sn->entailment, 0.665, 1e-3) &&
                  approx(sn->neutral, 0.090, 1e-3) && approx(sn->contradiction, 0.245, 1e-3),
              "NLI maps labels by index instead of a fixed column order");
    }

    /* ---- Semantic matcher decision -------------------------------------- */
    {
        MatchThresholds builtin;  // contradiction 0.90 / equivalent 0.75 / partial 0.40

        std::string terr;
        MatchThresholds bad;
        bad.partial = 0.8; bad.equivalent = 0.4;
        check(!validateMatchThresholds(bad, &terr), "partial above equivalent is rejected");
        bad.partial = 0.3; bad.equivalent = 0.4; bad.contradiction = 1.5;
        check(!validateMatchThresholds(bad, &terr), "out-of-range contradiction is rejected");

        // pair 0: entailment min(0.8,0.7)=0.7, contradiction max(0.1,0.2)=0.2
        // pair 1: entailment min(0.9,0.85)=0.85, contradiction 0.05 -> winner, equivalent.
        std::vector<PairJudgement> pairs = {
            {0.8, 0.7, 0.1, 0.2},
            {0.9, 0.85, 0.05, 0.05},
        };
        auto decision = decideMatch(pairs, builtin, MatchDirection::Both);
        check(decision.label == "equivalent" && decision.bestIndex == 1 &&
                  approx(decision.score, 0.85),
              "decide picks the highest entailment reference as equivalent");
        check(decision.perReference.size() == 2 &&
                  approx(decision.perReference[0].entailment, 0.7) &&
                  approx(decision.perReference[0].contradiction, 0.2),
              "per-reference aggregates min entailment / max contradiction");

        // Conflict gate: high entailment but contradiction above the gate.
        std::vector<PairJudgement> conflict = {{0.95, 0.9, 0.95, 0.9}};
        auto cd = decideMatch(conflict, builtin, MatchDirection::Both);
        check(cd.label == "contradiction" && cd.bestIndex == 0,
              "contradiction gate binds before the entailment bands");

        // Tie keeps the lowest index.
        std::vector<PairJudgement> tied = {{0.6, 0.6, 0.1, 0.1}, {0.6, 0.6, 0.1, 0.1}};
        auto td = decideMatch(tied, builtin, MatchDirection::Both);
        check(td.bestIndex == 0 && td.label == "partial",
              "entailment tie keeps the earlier reference; partial band applies");

        auto empty = decideMatch({}, builtin, MatchDirection::Both);
        check(empty.label == "unrelated" && empty.bestIndex == -1 && empty.score == 0.0,
              "an empty pair list yields unrelated with no best reference");

        // Asymmetric pair: forward entails strongly, backward entails weakly.
        // Forward keeps the forward score; Both takes the weaker backward score.
        std::vector<PairJudgement> asym = {{0.8, 0.4, 0.1, 0.1}};
        auto fd = decideMatch(asym, builtin, MatchDirection::Forward);
        check(fd.label == "equivalent" && approx(fd.score, 0.8),
              "forward reads only the forward entailment");
        auto bd = decideMatch(asym, builtin, MatchDirection::Both);
        check(bd.label == "partial" && approx(bd.score, 0.4),
              "both takes the weaker backward entailment");

        auto keep = allocatePair(PairTruncationPolicy::TruncateAnswer, 3, 4, 10);
        check(keep && keep->reference == 3 && keep->answer == 4 &&
                  !keep->referenceTruncated && !keep->answerTruncated,
              "pair budget keeps both sides within the window");

        auto ansBudget = allocatePair(PairTruncationPolicy::TruncateAnswer, 3, 8, 10);
        check(ansBudget && ansBudget->reference == 3 && ansBudget->answer == 7 &&
                  !ansBudget->referenceTruncated && ansBudget->answerTruncated,
              "truncate-answer cuts the answer only and protects the reference");

        check(!allocatePair(PairTruncationPolicy::TruncateAnswer, 10, 2, 10),
              "truncate-answer refuses when the reference leaves no room for the answer");

        auto longRef = allocatePair(PairTruncationPolicy::TruncateLongest, 8, 3, 10);
        check(longRef && longRef->reference == 7 && longRef->answer == 3 &&
                  longRef->referenceTruncated && !longRef->answerTruncated,
              "truncate-longest cuts the longer reference side");
        auto longAns = allocatePair(PairTruncationPolicy::TruncateLongest, 3, 8, 10);
        check(longAns && longAns->reference == 3 && longAns->answer == 7 &&
                  !longAns->referenceTruncated && longAns->answerTruncated,
              "truncate-longest cuts the longer answer side");

        check(allocatePair(PairTruncationPolicy::Error, 3, 4, 10).has_value(),
              "error policy keeps a within-budget pair");
        check(!allocatePair(PairTruncationPolicy::Error, 6, 6, 10),
              "error policy refuses an overflowing pair");

        bool policyOk = false;
        auto parsed = policyFromString("truncate-longest", &policyOk);
        check(policyOk && parsed == PairTruncationPolicy::TruncateLongest &&
                  std::string(toString(parsed)) == "truncate-longest",
              "policy parses and renders its spec text");
        bool policyBad = false;
        policyFromString("nope", &policyBad);
        check(!policyBad, "an unknown policy string is rejected");

        std::vector<PairJudgement> trunc = {{0.6, 0.6, 0.1, 0.1, true, false}};
        auto tdTrunc = decideMatch(trunc, builtin, MatchDirection::Both);
        check(tdTrunc.answerTruncated && !tdTrunc.referenceTruncated &&
                  tdTrunc.perReference[0].answerTruncated && !tdTrunc.perReference[0].referenceTruncated,
              "truncation flags pass through to the verdict and top-level summary");
    }

    /* ---- Rule engines: segmentation, splitting, TextRank degradation ------ */
    {
        auto segs = segmentText("Hello world. This is a test. 再见！");
        check(segs.size() == 3, "segmenter splits ASCII and full-width sentences");
        if (segs.size() == 3) {
            check(segs[0].text.find("Hello world") != std::string::npos,
                  "first span keeps its words; only inter-sentence whitespace is dropped");
            check(segs[1].start > segs[0].end, "later span starts after the previous ends");
            check(segs[2].text.find("再见") != std::string::npos,
                  "full-width sentence keeps its CJK text");
        }

        check(ortt::spanOffsetInRange(0) &&
                  ortt::spanOffsetInRange(static_cast<int64_t>(INT32_MAX)),
              "zero and INT32_MAX offsets fit the 32-bit span field");
        check(!ortt::spanOffsetInRange(static_cast<int64_t>(INT32_MAX) + 1),
              "INT32_MAX+1 offset is rejected before narrowing");
        check(!ortt::spanOffsetInRange(-1), "negative offset is rejected");
        check(!ortt::spanOffsetInRange(std::numeric_limits<int64_t>::min()),
              "large negative offset is rejected");

        auto split = splitWords("don't 猫 狗, cat123");
        check(split.status == WordSplitStatus::Ok, "splitter accepts mixed input");
        check(split.tokens.size() == 4, "ASCII word, two CJK chars and an alnum token");
        if (split.tokens.size() == 4) {
            check(split.tokens[0].text == "don't", "apostrophe joins letters on both sides");
            check(split.tokens[1].text == "猫" && split.tokens[2].text == "狗",
                  "CJK ideographs are single-character tokens");
        }

        // Non-ASCII letters, combining marks and digits join a word via the
        // full Unicode category set, not the ASCII/P0 hand-written subset.
        auto uni = splitWords("café naïve привет αβγ a\xCC\x81 123");
        check(uni.status == WordSplitStatus::Ok, "splitter accepts Unicode letters");
        check(uni.tokens.size() == 6, "six Unicode words stay intact");
        if (uni.tokens.size() == 6) {
            check(uni.tokens[0].text == "café", "precomposed é keeps a Latin word");
            check(uni.tokens[1].text == "naïve", "ï keeps a Latin word");
            check(uni.tokens[2].text == "привет", "Cyrillic letters keep one word");
            check(uni.tokens[3].text == "αβγ", "Greek letters keep one word");
            check(uni.tokens[4].text == "a\xCC\x81",
                  "decomposed letter and combining mark join one token");
            check(uni.tokens[5].text == "123", "digits stay one token");
        }

        // Supplemental-plane CJK Ext B ideographs stay single-character tokens
        // and each spans two UTF-16 code units (U+20000, U+20001).
        auto cjkExt = splitWords("\xF0\xA0\x80\x80\xF0\xA0\x80\x81");
        check(cjkExt.status == WordSplitStatus::Ok, "splitter accepts supplemental CJK");
        check(cjkExt.tokens.size() == 2, "two Ext B ideographs are two tokens");
        if (cjkExt.tokens.size() == 2) {
            check(cjkExt.tokens[0].start == 0 && cjkExt.tokens[0].end == 2,
                  "supplemental ideograph spans two UTF-16 units");
            check(cjkExt.tokens[1].start == 2 && cjkExt.tokens[1].end == 4,
                  "second supplemental ideograph follows the first");
        }

        // Latin runs and CJK ideographs split at the CJK boundary; offsets are
        // contiguous and non-overlapping.
        auto mixed = splitWords("abc猫狗def");
        check(mixed.status == WordSplitStatus::Ok, "splitter accepts Latin/CJK mix");
        check(mixed.tokens.size() == 4, "Latin head, two CJK chars, Latin tail");
        if (mixed.tokens.size() == 4) {
            check(mixed.tokens[0].text == "abc" && mixed.tokens[0].start == 0 &&
                      mixed.tokens[0].end == 3,
                  "Latin head stays one token");
            check(mixed.tokens[1].text == "猫" && mixed.tokens[1].start == 3 &&
                      mixed.tokens[1].end == 4,
                  "first CJK char sits after the Latin head");
            check(mixed.tokens[2].text == "狗" && mixed.tokens[2].start == 4 &&
                      mixed.tokens[2].end == 5,
                  "second CJK char follows the first");
            check(mixed.tokens[3].text == "def" && mixed.tokens[3].start == 5 &&
                      mixed.tokens[3].end == 8,
                  "Latin tail stays one token");
        }

        // CJK Ext I (U+2EBF0) and Ext J (U+323B0, Unicode 18) are assigned
        // under the bundled Unicode 18 data: each is one two-UTF-16-unit token.
        auto extI = splitWords("\xF0\xAB\xAF\xB0");
        check(extI.status == WordSplitStatus::Ok, "splitter accepts Ext I ideograph");
        check(extI.tokens.size() == 1 && extI.tokens[0].start == 0 &&
                  extI.tokens[0].end == 2,
              "Ext I ideograph is one two-unit token");
        auto extJ = splitWords("\xF0\xB2\x8E\xB0");
        check(extJ.status == WordSplitStatus::Ok, "splitter accepts Ext J ideograph");
        check(extJ.tokens.size() == 1 && extJ.tokens[0].start == 0 &&
                  extJ.tokens[0].end == 2,
              "Ext J ideograph is one two-unit token");
        // An unassigned block hole (Cn, U+3347F inside the Ext J range) must
        // not become a word token.
        auto hole = splitWords("\xF0\xB3\x91\xBF");
        check(hole.status == WordSplitStatus::Ok, "splitter rejects unassigned hole");
        check(hole.tokens.empty(), "unassigned CJK code point is not a word token");

        // Strict UTF-8: overlong encoding, UTF-16 surrogate and out-of-range
        // code point are all rejected, not silently decoded.
        const std::string overlong = "\xC0\x80";
        const std::string surrogate = "\xED\xA0\x80";
        const std::string outOfRange = "\xF4\x90\x80\x80";
        check(splitWords(overlong).status == WordSplitStatus::InvalidUtf8,
              "splitter rejects an overlong encoding");
        check(splitWords(surrogate).status == WordSplitStatus::InvalidUtf8,
              "splitter rejects a UTF-16 surrogate");
        check(splitSentences(overlong).status == SentenceBreakStatus::InvalidUtf8,
              "breaker rejects an overlong encoding");
        check(splitSentences(outOfRange).status == SentenceBreakStatus::InvalidUtf8,
              "breaker rejects an out-of-range code point");

        // A run of terminators (ellipsis, !?) stays inside one sentence instead
        // of producing bare-punctuation fragments.
        auto dots = splitSentences("Wait... really.");
        check(dots.status == SentenceBreakStatus::Ok && dots.spans.size() == 2,
              "breaker merges an ellipsis run into one sentence");
        check(dots.spans.size() == 2 && dots.spans[0].end == 7 && dots.spans[1].start == 8,
              "breaker ellipsis span boundaries");
        auto excl = splitSentences("Hello!?");
        check(excl.status == SentenceBreakStatus::Ok && excl.spans.size() == 1,
              "breaker keeps a combined !? in one sentence");
        auto two = splitSentences("Hi. Bye.");
        check(two.status == SentenceBreakStatus::Ok && two.spans.size() == 2,
              "breaker still splits two plain sentences");
        auto title = splitSentences("Mr. Smith arrived.");
        check(title.status == SentenceBreakStatus::Ok && title.spans.size() == 1,
              "breaker keeps a personal-title abbreviation in one sentence");
        auto dotted = splitSentences("e.g. this works.");
        check(dotted.status == SentenceBreakStatus::Ok && dotted.spans.size() == 1,
              "breaker keeps a dotted abbreviation in one sentence");
        auto us = splitSentences("U.S. economy grew.");
        check(us.status == SentenceBreakStatus::Ok && us.spans.size() == 1,
              "breaker keeps a country dotted abbreviation in one sentence");
        // A plain pronoun ending a sentence must not collide with the dotted
        // `u.s` abbreviation; the period after `us` is a real boundary.
        auto plainUs = splitSentences("He saw us. Then left.");
        check(plainUs.status == SentenceBreakStatus::Ok && plainUs.spans.size() == 2,
              "plain pronoun `us` at sentence end still splits");
        auto plainUs2 = splitSentences("They phoned us. We answered.");
        check(plainUs2.status == SentenceBreakStatus::Ok && plainUs2.spans.size() == 2,
              "plain pronoun `us` before a capitalized next sentence splits");

        // Discourse abbreviations: split only when what follows looks like a
        // fresh capitalized sentence; a lowercase continuation or a trailing
        // abbreviation keeps the sentence intact.
        auto etcCap = splitSentences("etc. And more.");
        check(etcCap.status == SentenceBreakStatus::Ok && etcCap.spans.size() == 2,
              "discourse abbreviation splits before a capitalized next sentence");
        auto etcLower = splitSentences("Apples, etc. and more.");
        check(etcLower.status == SentenceBreakStatus::Ok && etcLower.spans.size() == 1,
              "discourse abbreviation stays on a lowercase continuation");
        auto etcTail = splitSentences("We bought apples, etc.");
        check(etcTail.status == SentenceBreakStatus::Ok && etcTail.spans.size() == 1,
              "a trailing discourse abbreviation does not split a fragment");
        auto incLower = splitSentences("Acme Inc. announced it.");
        check(incLower.status == SentenceBreakStatus::Ok && incLower.spans.size() == 1,
              "Inc. stays on a lowercase continuation");
        auto incCap = splitSentences("Acme Inc. Next came.");
        check(incCap.status == SentenceBreakStatus::Ok && incCap.spans.size() == 2,
              "Inc. splits before a capitalized next sentence");
        auto phdLower = splitSentences("This Ph.D. program runs.");
        check(phdLower.status == SentenceBreakStatus::Ok && phdLower.spans.size() == 1,
              "Ph.D. stays on a lowercase continuation");
        auto phdCap = splitSentences("She earned a Ph.D. She left.");
        check(phdCap.status == SentenceBreakStatus::Ok && phdCap.spans.size() == 2,
              "Ph.D. splits before a capitalized next sentence");
        // Dot-less spellings (PhD, BA, MD, UK, eg, ie) must also match the
        // abbreviation tables; a lowercase continuation keeps one sentence.
        auto phdPlainLower = splitSentences("She has a PhD. then left.");
        check(phdPlainLower.status == SentenceBreakStatus::Ok && phdPlainLower.spans.size() == 1,
              "dot-less PhD. stays on a lowercase continuation");
        auto phdPlainCap = splitSentences("She has a PhD. Then left.");
        check(phdPlainCap.status == SentenceBreakStatus::Ok && phdPlainCap.spans.size() == 2,
              "dot-less PhD. splits before a capitalized next sentence");
        auto baPlainLower = splitSentences("She holds a BA. in arts.");
        check(baPlainLower.status == SentenceBreakStatus::Ok && baPlainLower.spans.size() == 1,
              "dot-less BA. stays on a lowercase continuation");
        auto mdPlainLower = splitSentences("He is an MD. at the clinic.");
        check(mdPlainLower.status == SentenceBreakStatus::Ok && mdPlainLower.spans.size() == 1,
              "dot-less MD. stays on a lowercase continuation");
        auto ukPlainLower = splitSentences("The UK. economy grew last year.");
        check(ukPlainLower.status == SentenceBreakStatus::Ok && ukPlainLower.spans.size() == 1,
              "dot-less UK. stays on a lowercase continuation");
        auto etcQuote = splitSentences("We bought apples, etc. \"Next, we bought pears.\"");
        check(etcQuote.status == SentenceBreakStatus::Ok && etcQuote.spans.size() == 2,
              "discourse abbreviation splits before a quoted capitalized sentence");
        check(etcQuote.spans[0].end == 22 && etcQuote.spans[1].start == 23 &&
                  etcQuote.spans[1].end == 47,
              "quoted sentence keeps the opening quote at its start and the closing quote at its end");
        auto etcParen = splitSentences("We bought apples, etc. (Next, we bought pears.)");
        check(etcParen.status == SentenceBreakStatus::Ok && etcParen.spans.size() == 2,
              "discourse abbreviation splits before a parenthesized capitalized sentence");
        check(etcParen.spans[0].end == 22 && etcParen.spans[1].start == 23 &&
                  etcParen.spans[1].end == 47,
              "parenthesized sentence keeps the opening paren at its start and the closing paren at its end");
        auto quoted = splitSentences("He said, \"Stop!\" Then left.");
        check(quoted.status == SentenceBreakStatus::Ok && quoted.spans.size() == 2,
              "closing quote stays in the first sentence, next still splits");
        auto guillemet = splitSentences("Bonjour!» Ensuite.");
        check(guillemet.status == SentenceBreakStatus::Ok && guillemet.spans.size() == 2,
              "trailing guillemet stays in the first sentence");

        // Common Unicode spaces are inter-sentence whitespace, dropped from spans.
        auto ws = segmentText("Hello.　World.");
        check(ws.size() == 2, "ideographic space splits as inter-sentence whitespace");
        if (ws.size() == 2) {
            check(ws[1].text.find("World") != std::string::npos,
                  "second span drops the ideographic space");
        }

        KeywordOptions kopt;
        kopt.topK = 3;
        auto kws = extractKeywords("the cat sat on the mat the cat ran", kopt);
        check(kws.size() == 3, "keyword topK truncates the candidate list");
        if (!kws.empty()) {
            check(kws[0].score == 1.0f, "top keyword reaches the normalised 1.0");
        }

        TextRankOptions ropt;
        ropt.maxSentences = 10;

        // No shared term: no edge. Isolated nodes keep the teleport baseline,
        // equal ranks stay tied and ties break by document position.
        auto iso = rankSentences("Alpha walks. Beta runs. Gamma jumps.", ropt).sentences;
        check(iso.size() == 3, "unrelated sentences all remain as nodes");
        if (iso.size() == 3) {
            check(iso[0].score > 0.0f && iso[1].score > 0.0f && iso[2].score > 0.0f,
                  "isolated nodes keep the teleport baseline, not zero");
            check(approx(iso[0].score, iso[1].score) && approx(iso[1].score, iso[2].score),
                  "equal isolated ranks stay tied");
            check(iso[0].start < iso[1].start && iso[1].start < iso[2].start,
                  "tie breaks by document position");
        }

        // Repeated sentences are preserved, never de-duplicated.
        auto dup = rankSentences("The cat sits. The cat sits.", ropt).sentences;
        check(dup.size() == 2, "repeated sentences are kept, not de-duplicated");
        if (dup.size() == 2) {
            check(dup[0].text == dup[1].text, "duplicate sentence text is preserved");
        }

        check(rankSentences("", ropt).sentences.empty(), "empty input returns an empty sentence list");
        auto punct = rankSentences("!!! ???", ropt).sentences;
        check(!punct.empty(), "term-less sentences do not crash the ranker");

        // maxLength is a strict upper bound: a supplementary character at the
        // boundary needs two UTF-16 units, so a one-unit budget drops it whole
        // instead of emitting a two-unit span.
        TextRankOptions oneUnit;
        oneUnit.maxSentences = 10;
        oneUnit.maxLength = 1;
        auto supp = rankSentences("\xF0\x9F\x98\x80.", oneUnit).sentences;  // U+1F600
        check(supp.empty(), "maxLength drops a supplementary char that does not fit");
        auto ascii = rankSentences("Ab.", oneUnit).sentences;
        check(ascii.size() == 1 && ascii[0].end - ascii[0].start == 1,
              "maxLength keeps a whole ASCII char inside the budget");

        // Above the graph cap, only the leading 128 sentences are ranked and the
        // result exposes the truncation instead of silently dropping the tail.
        TextRankOptions many;
        many.maxSentences = 1000;
        std::string doc;
        for (int i = 0; i < 130; ++i) doc += "Word. ";
        auto over = rankSentences(doc, many);
        check(over.truncated, "over-cap document reports truncated");
        check(over.sentences.size() == 128, "only the leading 128 sentences are ranked");
    }

    {
        // Lemma lookup key: NFC then simple lowercase.  The composed and
        // decomposed spellings of one letter must fold to the same key, and
        // normalizing twice must not move the result.
        std::string a, b, twice;
        check(normalizeLemmaKey("Study", a) == LemmaKeyStatus::Ok && a == "study",
              "ASCII fast path lowercases");
        const std::string composed = "É";            // U+00C9
        const std::string decomposed = "E\xCC\x81";  // E + U+0301
        check(normalizeLemmaKey(composed, a) == LemmaKeyStatus::Ok, "composed normalizes");
        check(normalizeLemmaKey(decomposed, b) == LemmaKeyStatus::Ok, "decomposed normalizes");
        check(a == b, "NFC makes composed and decomposed keys equal");
        check(normalizeLemmaKey(a, twice) == LemmaKeyStatus::Ok && twice == a,
              "normalization is idempotent");

        // Simple mapping, not full case folding: İ does not gain a combining
        // dot, and ß never expands to ss.
        std::string dotless, sharp;
        check(normalizeLemmaKey("İ", dotless) == LemmaKeyStatus::Ok && dotless == "i",
              "İ simple-lowercases to i without a combining dot");
        check(normalizeLemmaKey("ẞ", sharp) == LemmaKeyStatus::Ok && sharp == "ß",
              "ẞ simple-lowercases to ß, never expands to ss");

        // The mapping digest must recompute from the linked table, not repeat a
        // version label: every scalar contributes its 4-byte BE code point and
        // its 4-byte BE simple-lowercase target.
        Sha256 hasher;
        char cp[4], mp[4];
        auto put = [](char *buf, uint32_t v) {
            buf[0] = static_cast<char>((v >> 24) & 0xFF);
            buf[1] = static_cast<char>((v >> 16) & 0xFF);
            buf[2] = static_cast<char>((v >> 8) & 0xFF);
            buf[3] = static_cast<char>(v & 0xFF);
        };
        for (uint32_t c = 0; c <= 0x10FFFF; ++c) {
            if (c >= 0xD800 && c <= 0xDFFF) continue;
            put(cp, c);
            put(mp, static_cast<uint32_t>(utf8proc_tolower(static_cast<utf8proc_int32_t>(c))));
            hasher.update(std::string_view(cp, 4));
            hasher.update(std::string_view(mp, 4));
        }
        check(hasher.hexDigest() == kLowercaseMappingDigest,
              "mapping digest matches the linked table");
    }

    {
        using namespace ortt::capability;
        auto mk = [](Availability av, Verification v) {
            UnitState u;
            u.availability = av;
            u.verification = v;
            return u;
        };

        // Any disabled unit disables the dimension; all-enabled stays enabled.
        check(aggregateDimension("d", {mk(Availability::Enabled, Verification::Verified),
                                       mk(Availability::Disabled, Verification::Verified)})
                      .availability == Availability::Disabled,
              "dimension disabled when any unit is disabled");
        check(aggregateDimension("d", {mk(Availability::Enabled, Verification::Verified),
                                       mk(Availability::Enabled, Verification::Verified)})
                      .availability == Availability::Enabled,
              "dimension enabled when all units are enabled");

        // Verification takes the most severe unit state.
        check(aggregateDimension("d", {mk(Availability::Enabled, Verification::Verified),
                                       mk(Availability::Enabled, Verification::Unverified)})
                      .verification == Verification::Unverified,
              "severity: unverified beats verified");
        check(aggregateDimension("d", {mk(Availability::Enabled, Verification::Unverified),
                                       mk(Availability::Enabled, Verification::FailedRetryable)})
                      .verification == Verification::FailedRetryable,
              "severity: failed-retryable beats unverified");
        check(aggregateDimension("d", {mk(Availability::Enabled, Verification::FailedRetryable),
                                       mk(Availability::Enabled, Verification::FailedPermanent)})
                      .verification == Verification::FailedPermanent,
              "severity: failed-permanent beats failed-retryable");

        const std::vector<std::string> components = availableComponents();
        check(!components.empty(), "availableComponents is non-empty");
        for (const char *needle : {"tokenizers", "jieba", "fasttext"}) {
            check(std::find(components.begin(), components.end(), needle) != components.end(),
                  "availableComponents lists vendored backend");
        }

        const std::vector<ComponentState> report = describeCapabilities();
        auto findComponent = [&](const std::string &name) -> const ComponentState * {
            for (const ComponentState &c : report) {
                if (c.component == name) return &c;
            }
            return nullptr;
        };
        check(findComponent("rewrite") == nullptr, "unimplemented rewriter is not reported");
        for (const char *name : {"tokenizer", "segment", "keyword", "summarize", "completer",
                                 "readability", "lemmatizer", "inflector", "spell", "lid"}) {
            check(findComponent(name) != nullptr, "capability report lists component");
        }
        for (const ComponentState &c : report) {
            check(!c.indexRevision.has_value(), "indexRevision is null for PHP external assets");
        }

        const ComponentState *summarize = findComponent("summarize");
        check(summarize != nullptr && summarize->full(), "in-memory summarizer reports full");
        check(summarize != nullptr && summarize->languages.size() == 1,
              "summarizer declares exactly one language");
        if (summarize != nullptr && summarize->languages.size() == 1) {
            check(summarize->languages[0].language == "en", "summarizer declares English only");
            const LanguageState &en = summarize->languages[0];
            check(en.pending.empty(), "summarizer has no pending dimension");
            check(!en.dimensions.empty() &&
                      std::all_of(en.dimensions.begin(), en.dimensions.end(),
                                  [](const DimensionState &d) { return d.verification == Verification::Verified; }),
                  "pure in-memory rule dimensions are verified");
            check(en.assets.empty(), "pure rule has no asset unit");
        }

        const ComponentState *keyword = findComponent("keyword");
        check(keyword != nullptr, "keyword component present");
        const LanguageState *zh = nullptr;
        if (keyword != nullptr) {
            for (const LanguageState &l : keyword->languages) {
                if (l.language == "zh") zh = &l;
            }
        }
        check(zh != nullptr && zh->pending.empty() == false,
              "Chinese keyword extraction is recorded as pending");
        if (zh != nullptr) {
            check(zh->dimensions.empty(), "pending Chinese keyword yields no dimension");
            if (!zh->pending.empty()) {
                check(zh->pending[0].kind == "not-implemented", "pending kind is not-implemented");
            }
        }

        const ComponentState *inflector = findComponent("inflector");
        check(inflector != nullptr, "inflector component present");
        const LanguageState *enInf = nullptr;
        if (inflector != nullptr) {
            for (const LanguageState &l : inflector->languages) {
                if (l.language == "en") enInf = &l;
            }
        }
        check(enInf != nullptr, "inflector declares English");
        if (enInf != nullptr) {
            const std::vector<std::string> expectedFeatures{"Degree", "Number", "Person", "Tense", "VerbForm"};
            check(enInf->analyzeFeatures == expectedFeatures, "inflector/en analyze features match the expected English set");
            check(enInf->generateFeatures == expectedFeatures, "inflector/en generate features match the expected English set");
            check(enInf->paradigmFeatures.empty(), "inflector/en paradigm carries no feature list");
        }

        // Single-unit dimension: completer/en serves one dimension from one unit.
        const ComponentState *completer = findComponent("completer");
        check(completer != nullptr, "completer component present");
        const LanguageState *enComp = nullptr;
        if (completer != nullptr) {
            for (const LanguageState &l : completer->languages) {
                if (l.language == "en") enComp = &l;
            }
        }
        check(enComp != nullptr && enComp->assets.size() == 1, "completer/en has one asset unit");
        if (enComp != nullptr && enComp->assets.size() >= 1) {
            check(enComp->assets[0].unit == "completer-dict", "completer/en unit id");
            check(enComp->assets[0].serves == std::vector<std::string>{"suggest"},
                  "completer/en unit serves suggest");
        }

        // Multi-unit dimension and cross-dimension merge: spell/zh check depends on
        // confusion, suggest depends on confusion + pinyin. The confusion unit is
        // recorded once, serving both check and suggest.
        const ComponentState *spell = findComponent("spell");
        check(spell != nullptr, "spell component present");
        const LanguageState *zhSpell = nullptr;
        if (spell != nullptr) {
            for (const LanguageState &l : spell->languages) {
                if (l.language == "zh") zhSpell = &l;
            }
        }
        check(zhSpell != nullptr && zhSpell->assets.size() == 2, "spell/zh has two asset units");
        auto findUnit = [](const LanguageState &l, const std::string &id) -> const UnitState * {
            for (const UnitState &u : l.assets) {
                if (u.unit == id) return &u;
            }
            return nullptr;
        };
        if (zhSpell != nullptr) {
            const UnitState *confusion = findUnit(*zhSpell, "dict-zh-confusion");
            const UnitState *pinyin = findUnit(*zhSpell, "dict-zh-pinyin");
            check(confusion != nullptr && pinyin != nullptr, "spell/zh lists confusion and pinyin");
            if (confusion != nullptr) {
                check(confusion->serves == std::vector<std::string>{"check", "suggest"},
                      "confusion unit merged across check and suggest");
            }
            if (pinyin != nullptr) {
                check(pinyin->serves == std::vector<std::string>{"suggest"}, "pinyin unit serves suggest");
            }
        }
    }

    /* ---- Dependency parser decoder -------------------------------------- */
    {
        const float NEG = -std::numeric_limits<float>::infinity();

        DependencyLabelSet labels;
        labels.deprel = {"root", "dep"};
        labels.upos = {"NOUN", "DET"};

        DependencySentence sent;
        sent.start = 0;
        sent.end = 13;
        const char *words[] = {"The", "cat", "sat"};
        const int32_t offs[][2] = {{0, 3}, {4, 7}, {8, 11}};
        for (int i = 0; i < 3; ++i) {
            DependencyTokenSpan t;
            t.text = words[i];
            t.start = offs[i][0];
            t.end = offs[i][1];
            sent.tokens.push_back(t);
        }

        // Arc rows score heads [root, self, h2, h3]; the self column is masked.
        std::vector<float> arc = {
            10.f, NEG, NEG, NEG,
            NEG, 10.f, NEG, NEG,
            NEG, 10.f, NEG, NEG,
        };
        std::vector<int32_t> relIds = {0, 1, 1};
        std::vector<int32_t> upos = {1, 0, 1};
        auto res = decodeDependencySentence(sent, arc, relIds, &upos, labels, 512);
        check(res.status == DependencyDecodeStatus::Ok, "parser: simple tree decodes ok");
        if (res.status == DependencyDecodeStatus::Ok) {
            const auto &tk = res.tree.tokens;
            check(tk.size() == 3, "parser: three tokens");
            check(tk[0].head == 0 && tk[1].head == 1 && tk[2].head == 1,
                  "parser: heads root/1/1");
            check(tk[0].deprel == "root" && tk[1].deprel == "dep" && tk[2].deprel == "dep",
                  "parser: deprel mapped from relIds");
            check(tk[0].upos && *tk[0].upos == "DET" && tk[1].upos && *tk[1].upos == "NOUN",
                  "parser: upos mapped");
            check(tk[0].index == 1 && tk[1].index == 2 && tk[2].index == 3,
                  "parser: 1-based index");
            check(tk[1].text == "cat" && tk[1].start == 4 && tk[1].end == 7,
                  "parser: span preserved");
        }

        // Per-head relation distribution: argmax is taken at the selected head.
        DependencyLabelSet relLabels;
        relLabels.deprel = {"a", "b", "c"};
        DependencySentence two;
        two.start = 0;
        two.end = 8;
        for (const char *w : {"x", "y"}) {
            DependencyTokenSpan t;
            t.text = w;
            two.tokens.push_back(t);
        }
        std::vector<float> arc2 = {10.f, NEG, NEG, NEG, 10.f, NEG};
        // row 2, head 1: class 2 ("c") wins.
        std::vector<float> relScores(2 * 3 * 3, 0.0f);
        const size_t R = 3;
        float *rowHead = &relScores[(1 * 3 + 1) * R];
        rowHead[0] = 0.1f;
        rowHead[1] = 0.2f;
        rowHead[2] = 0.9f;
        auto res2 = decodeDependencySentence(two, arc2, {}, nullptr, relLabels, 512, &relScores);
        check(res2.status == DependencyDecodeStatus::Ok, "parser: rel-score tree decodes ok");
        if (res2.status == DependencyDecodeStatus::Ok) {
            check(res2.tree.tokens[1].deprel == "c", "parser: rel argmax at selected head");
            check(!res2.tree.tokens[1].upos.has_value(), "parser: null upos when absent");
        }

        // Label id out of range is rejected before any head work.
        DependencySentence one;
        one.tokens.push_back({"x", 0, 1});
        std::vector<float> arc1 = {10.f, NEG};
        std::vector<int32_t> badRel = {5};
        auto res3 = decodeDependencySentence(one, arc1, badRel, nullptr, labels, 512);
        check(res3.status == DependencyDecodeStatus::LabelOutOfRange, "parser: rel id out of range");

        // Arc vector length disagrees with n.
        std::vector<float> arcBad = {1.f, 2.f};
        auto res4 = decodeDependencySentence(one, arcBad, {}, nullptr, labels, 512);
        check(res4.status == DependencyDecodeStatus::ShapeMismatch, "parser: arc shape mismatch");

        // A greedy cycle (token2 <-> token3 under a real root) is repaired into a
        // single-rooted tree.
        DependencySentence cyc;
        cyc.start = 0;
        cyc.end = 6;
        for (const char *w : {"a", "b", "c"}) {
            DependencyTokenSpan t;
            t.text = w;
            cyc.tokens.push_back(t);
        }
        // row0 -> root; row1 -> token3; row2 -> token1, leaving 2 <-> 3 in a loop.
        std::vector<float> arcCyc = {
            10.f, NEG, NEG, NEG,
            NEG, NEG, NEG, 10.f,
            NEG, 10.f, NEG, NEG,
        };
        std::vector<int32_t> cycRel = {0, 0, 0};
        auto res5 = decodeDependencySentence(cyc, arcCyc, cycRel, nullptr, labels, 512);
        check(res5.status == DependencyDecodeStatus::Ok, "parser: cycle repaired to a tree");
        if (res5.status == DependencyDecodeStatus::Ok) {
            std::vector<int32_t> heads;
            for (const auto &t : res5.tree.tokens) heads.push_back(t.head);
            size_t roots = 0;
            for (const int32_t h : heads) if (h == 0) ++roots;
            check(roots == 1, "parser: repair keeps exactly one root");
            check(isSingleRootedTree(heads), "parser: repaired graph is a single-rooted tree");
        }

        // Two tokens both pick ROOT: the higher-scoring root survives, the other
        // hangs off it instead of reopening a second root.
        DependencySentence twoRoot;
        for (const char *w : {"a", "b"}) {
            DependencyTokenSpan t;
            t.text = w;
            twoRoot.tokens.push_back(t);
        }
        // row0: root=10, self=mask, token2=8; row1: root=5, token1=2, self=mask.
        std::vector<float> arcTwoRoot = {10.f, NEG, 8.f, 5.f, 2.f, NEG};
        auto res6 = decodeDependencySentence(twoRoot, arcTwoRoot, {0, 1}, nullptr, labels, 512);
        check(res6.status == DependencyDecodeStatus::Ok, "parser: two roots normalized to one");
        if (res6.status == DependencyDecodeStatus::Ok) {
            std::vector<int32_t> heads;
            for (const auto &t : res6.tree.tokens) heads.push_back(t.head);
            check(heads[0] == 0 && heads[1] == 1, "parser: kept root, other hangs off it");
            check(isSingleRootedTree(heads), "parser: normalized graph is a tree");
        }

        // No token picks ROOT: the best ROOT candidate is forced as the single root.
        DependencySentence noRoot;
        for (const char *w : {"a", "b"}) {
            DependencyTokenSpan t;
            t.text = w;
            noRoot.tokens.push_back(t);
        }
        std::vector<float> arcNoRoot = {6.f, NEG, 8.f, 3.f, 8.f, NEG};
        auto res7 = decodeDependencySentence(noRoot, arcNoRoot, {0, 1}, nullptr, labels, 512);
        check(res7.status == DependencyDecodeStatus::Ok, "parser: missing root restored");
        if (res7.status == DependencyDecodeStatus::Ok) {
            std::vector<int32_t> heads;
            for (const auto &t : res7.tree.tokens) heads.push_back(t.head);
            check(heads[0] == 0 && heads[1] == 1, "parser: restored root, child hangs off");
            check(isSingleRootedTree(heads), "parser: restored graph is a tree");
        }

        // A non-finite relation distribution is rejected before any head work.
        DependencySentence nanSent;
        nanSent.tokens.push_back({"x", 0, 1});
        std::vector<float> arcOne = {10.f, NEG};
        std::vector<float> relNaN(1 * 2 * 2, 0.0f);
        relNaN[0] = std::numeric_limits<float>::quiet_NaN();
        auto res8 = decodeDependencySentence(nanSent, arcOne, {}, nullptr, labels, 512, &relNaN);
        check(res8.status == DependencyDecodeStatus::ShapeMismatch,
              "parser: non-finite rel scores rejected");

        // Every arc candidate is unusable: no legal head can be assembled.
        std::vector<float> arcNone = {NEG, NEG};
        auto res9 = decodeDependencySentence(nanSent, arcNone, {0}, nullptr, labels, 512);
        check(res9.status == DependencyDecodeStatus::NoValidHead, "parser: no usable head");

        // Non-ROOT heads are usable, but the ROOT column is unusable for every
        // token: the decoder must reject rather than force the first token to ROOT.
        DependencySentence noRootAvailable;
        for (const char *w : {"a", "b"}) {
            DependencyTokenSpan t;
            t.text = w;
            noRootAvailable.tokens.push_back(t);
        }
        // row0: ROOT NEG, self NEG, head b 8; row1: ROOT NEG, head a 8, self NEG.
        std::vector<float> arcNoRootAvailable = {NEG, NEG, 8.f, NEG, 8.f, NEG};
        auto res10 = decodeDependencySentence(noRootAvailable, arcNoRootAvailable,
                                             {0, 1}, nullptr, labels, 512);
        check(res10.status == DependencyDecodeStatus::NoValidHead,
              "parser: unusable ROOT column rejects instead of forcing a root");

        // Aligner: whitespace/pure-punctuation tokens are dropped, spans kept.
        auto spans = splitSentences("Hello world!");
        check(spans.status == SentenceBreakStatus::Ok, "aligner: sentence split ok");
        auto al = alignDependencyTokens("Hello world!", spans.spans);
        check(al.status == DependencyAlignStatus::Ok, "aligner: aligns ok");
        check(al.sentences.size() == 1, "aligner: one sentence");
        if (!al.sentences.empty()) {
            const auto &s = al.sentences[0];
            check(s.tokens.size() == 2, "aligner: punctuation dropped, two words");
            check(s.tokens.size() == 2 && s.tokens[0].text == "Hello" &&
                      s.tokens[1].text == "world",
                  "aligner: word texts");
        }
    }

    {
        using namespace ortt;
        GreedySettings s;
        s.ids.decoderStart = 0;
        s.ids.eos = 4;
        s.ids.pad = 0;
        s.vocabSize = 5;
        s.maxNewTokens = 5;

        // eos early stop: step0 winner 2, step1 winner eos(4).
        {
            std::vector<std::vector<float>> rows = {
                {0.f, 0.f, 1.f, 0.f, 0.f},
                {0.f, 0.f, 0.f, 0.f, 2.f},
            };
            size_t step = 0;
            auto out = greedyDecode(s, [&](const std::vector<int32_t> &) { return rows[step++]; });
            check(out.ids.size() == 1 && out.ids[0] == 2 && out.finish == Seq2SeqFinish::Eos,
                  "rewrite: eos stops the decode");
        }

        // Budget cut: winner 2 every step, the sentence may be incomplete.
        {
            auto out = greedyDecode(s, [&](const std::vector<int32_t> &) {
                return std::vector<float>{0.f, 0.f, 1.f, 0.f, 0.f};
            });
            check(out.ids.size() == 5 && out.finish == Seq2SeqFinish::MaxNewTokens,
                  "rewrite: budget cut reports max-new-tokens");
        }

        // Non-finite logit rejected (NaN would silently emit token 0 forever).
        {
            bool rejected = false;
            try {
                greedyDecode(s, [&](const std::vector<int32_t> &) {
                    return std::vector<float>{0.f, NAN, 0.f, 0.f, 0.f};
                });
            } catch (const TextError &e) {
                rejected = e.code() == TextErrorCode::ModelContractMismatch;
            }
            check(rejected, "rewrite: non-finite logit rejected");
        }

        // Logit width must match the declared vocabulary.
        {
            bool rejected = false;
            try {
                greedyDecode(s, [&](const std::vector<int32_t> &) {
                    return std::vector<float>{0.f, 1.f, 0.f};  // 3 != 5
                });
            } catch (const TextError &e) {
                rejected = e.code() == TextErrorCode::ModelContractMismatch;
            }
            check(rejected, "rewrite: logit width mismatch rejected");
        }

        // Tie goes to the lowest id: ids 1 and 2 tie, winner 1.
        {
            auto out = greedyDecode(s, [&](const std::vector<int32_t> &) {
                return std::vector<float>{0.f, 1.f, 1.f, 0.f, 0.f};
            });
            check(!out.ids.empty() && out.ids[0] == 1, "rewrite: tie breaks to lowest id");
        }

        // maxNewTokens 0 is an invalid config.
        {
            bool rejected = false;
            GreedySettings bad = s;
            bad.maxNewTokens = 0;
            try {
                greedyDecode(bad, [&](const std::vector<int32_t> &) {
                    return std::vector<float>{0.f, 0.f, 0.f, 0.f, 0.f};
                });
            } catch (const TextError &e) {
                rejected = e.code() == TextErrorCode::ConfigInvalid;
            }
            check(rejected, "rewrite: maxNewTokens 0 rejected");
        }

        // Fallback assembly: a budget cut or an untokenizable decode returns the
        // source verbatim; a normal eos decode sets neither flag.
        {
            auto cut = applyRewriteFallback("hello world", Seq2SeqFinish::MaxNewTokens, true);
            check(cut.source == "hello world" && cut.truncated && !cut.decodeFailed,
                  "rewrite: budget cut falls back to the source");

            auto bad = applyRewriteFallback("hello world", Seq2SeqFinish::Eos, false);
            check(bad.source == "hello world" && !bad.truncated && bad.decodeFailed,
                  "rewrite: decode failure falls back to the source");

            auto ok = applyRewriteFallback("hello world", Seq2SeqFinish::Eos, true);
            check(!ok.truncated && !ok.decodeFailed && ok.source.empty(),
                  "rewrite: eos decode has no fallback and no source copy");
        }

        // Output guard.
        {
            auto g1 = guardRewriteOutput("She goes to school.", "She goes to school...");
            check(g1.guard == RewriteOutputGuard::TrailingEllipsis && g1.text == "She goes to school.",
                  "rewrite guard: strips stray ellipsis and restores period");

            auto g2 = guardRewriteOutput("Wait...", "Wait...");
            check(g2.guard == RewriteOutputGuard::None && g2.text == "Wait...",
                  "rewrite guard: source ellipsis left untouched");

            auto g3 = guardRewriteOutput("Hello.", "...");
            check(g3.guard == RewriteOutputGuard::TrailingEllipsis && g3.text == "Hello.",
                  "rewrite guard: bare ellipsis falls back to source");

            auto g4 = guardRewriteOutput("I has a apple.", "I have an apple.");
            check(g4.guard == RewriteOutputGuard::None && g4.text == "I have an apple.",
                  "rewrite guard: clean decode passes through");
        }

        // Rewrite profile end-to-end through the injectable runner/sink.
        {
            RewriteConfig config;
            config.appendSourceEos = true;
            config.sourceEosId = 4;

            // Decode failure: ids the tokenizer cannot turn back into text, so
            // the source is returned and decodeFailed is set; truncated stays clear.
            {
                StubSeq2SeqRunner runner;
                runner.result.ids = {5};
                runner.result.finish = Seq2SeqFinish::Eos;
                StubTokenizerSink sink;
                sink.decodeRc = TokenizerError::DecodeFailed;

                auto r = rewriteSentence(runner, sink, config, "I has a apple.");
                check(r.text == "I has a apple." && r.decodeFailed && !r.truncated &&
                          r.guard == RewriteOutputGuard::None,
                      "rewrite: decode failure returns source and flags decodeFailed");
            }

            // Clean decode: generated text passes the guard, neither fallback flag set.
            {
                StubSeq2SeqRunner runner;
                runner.result.ids = {2};
                runner.result.finish = Seq2SeqFinish::Eos;
                StubTokenizerSink sink;
                sink.decodedText = "I have an apple.";

                auto r = rewriteSentence(runner, sink, config, "I has a apple.");
                check(r.text == "I have an apple." && !r.decodeFailed && !r.truncated &&
                          r.guard == RewriteOutputGuard::None,
                      "rewrite: clean decode passes through with no fallback flag");
            }

            // Budget cut: the source returns without any decode pass, truncated set.
            {
                StubSeq2SeqRunner runner;
                runner.result.ids = {2, 3};
                runner.result.finish = Seq2SeqFinish::MaxNewTokens;
                StubTokenizerSink sink;
                sink.decodeRc = TokenizerError::DecodeFailed;

                auto r = rewriteSentence(runner, sink, config, "I has a apple.");
                check(r.text == "I has a apple." && r.truncated && !r.decodeFailed &&
                          r.guard == RewriteOutputGuard::None,
                      "rewrite: budget cut returns source without decoding");
            }

            // Blank/empty text is rejected before any encode or run.
            {
                StubSeq2SeqRunner runner;
                StubTokenizerSink sink;
                bool rejected = false;
                try {
                    rewriteSentence(runner, sink, config, "   \t\n");
                } catch (const TextError &e) {
                    rejected = e.code() == TextErrorCode::EmptyText;
                }
                check(rejected, "rewrite: blank text rejected before encode");
            }
        }
    }

    /* ---- Classifier through a fake session: slot binding and values ------ */
    {
        BackendContract contract;
        contract.task = TaskKind::Classifier;
        contract.headOutput = "logits";
        contract.activation = Activation::Softmax;
        contract.id2label = {"neg", "pos"};
        contract.inputCount = 2;
        contract.inputIdsIndex = 0;
        contract.maskIndex = 1;
        contract.attentionMask = "attention_mask";
        contract.inputIdsDtype = PHP_ORT_TENSOR_INT64;
        contract.maskDtype = PHP_ORT_TENSOR_INT64;
        contract.maxBatchSize = 1;

        IdBatch batch;
        batch.batchSize = 1;
        batch.seqLength = 3;
        batch.hasMask = true;
        batch.ids = {{101, 202, 103}};
        batch.mask = {{1, 1, 1}};

        CoreOutput logits;
        logits.valid = true;
        logits.dtype = PHP_ORT_TENSOR_FLOAT;
        logits.shape = {1, 2};
        const float logitVals[2] = {2.0f, 0.5f};
        logits.bytes.assign(reinterpret_cast<const uint8_t *>(logitVals),
                             reinterpret_cast<const uint8_t *>(logitVals) + sizeof(logitVals));

        FakeSessionExecutor fake;
        fake.outputs = {logits};
        fake.outputNames = {"logits"};

        auto rows = runClassifier(fake, contract, batch, 0, true);

        // Input slots: ids and mask land at their resolved indexes with the
        // batch rectangle and the packed integer values intact.
        check(fake.inputs.size() == 2, "classifier: two input descriptors sent");
        const auto &idsDesc = fake.inputs[0];
        check(idsDesc.shape == std::vector<int64_t>{1, 3} &&
                  idsDesc.dtype == PHP_ORT_TENSOR_INT64 && idsDesc.bytes.size() == 24,
              "classifier: ids slot keeps shape and int64 dtype");
        const auto *ids64 = reinterpret_cast<const int64_t *>(idsDesc.bytes.data());
        check(ids64[0] == 101 && ids64[1] == 202 && ids64[2] == 103,
              "classifier: ids slot carries the packed token values");
        const auto &maskDesc = fake.inputs[1];
        check(maskDesc.shape == std::vector<int64_t>{1, 3} &&
                  maskDesc.dtype == PHP_ORT_TENSOR_INT64,
              "classifier: mask slot keeps shape and dtype");
        const auto *mask64 = reinterpret_cast<const int64_t *>(maskDesc.bytes.data());
        check(mask64[0] == 1 && mask64[1] == 1 && mask64[2] == 1,
              "classifier: mask slot carries the packed mask values");

        // Output slot: the head named `logits` is read back; softmax of
        // [2.0, 0.5] ranks class 0 first and preserves the stubbed values.
        check(rows.size() == 1 && rows[0].labels.size() == 2,
              "classifier: one row with two class scores");
        check(rows[0].labels[0].id == 0 && rows[0].labels[0].label == "neg",
              "classifier: winning class resolves by output slot");
        check(approx(rows[0].labels[0].score, 0.8176f, 1e-3f) &&
                  approx(rows[0].labels[1].score, 0.1824f, 1e-3f),
              "classifier: scores match the stubbed logits after softmax");

        // An output under a different name must not be mistaken for the head.
        FakeSessionExecutor misnamed;
        misnamed.outputs = {logits};
        misnamed.outputNames = {"hidden_states"};
        bool rejected = false;
        try {
            runClassifier(misnamed, contract, batch, 0, true);
        } catch (const TextError &e) {
            rejected = e.code() == TextErrorCode::InferenceFailed;
        }
        check(rejected, "classifier: mismatched output slot name rejected");
    }

    /* ---- Grapheme clusters -------------------------------------------- */
    {
        check(graphemeCount("") == 0, "grapheme: empty text has zero clusters");
        check(graphemeCount("abc") == 3, "grapheme: ASCII letters count individually");
        check(graphemeCount("é") == 1, "grapheme: precomposed accented letter is one cluster");
        check(graphemeCount("é") == 1, "grapheme: base plus combining mark is one cluster");
        check(graphemeCount("👨‍👩‍👧") == 1, "grapheme: ZWJ family sequence is one cluster");
        check(graphemeCount("中文字") == 3, "grapheme: CJK ideographs count individually");
        check(graphemeCount("🇺🇸") == 1, "grapheme: a paired regional indicator flag is one cluster");
        check(graphemeCount("🇺🇸🇪🇺") == 2, "grapheme: two regional indicator flags stay separate");
        check(graphemeCount("क्ष") == 1, "grapheme: virama-linked Indic conjunct is one cluster");
        check(graphemeCount("\xff\xfe") == -1, "grapheme: invalid UTF-8 reports -1");
    }

    /* ---- Sentence span validation -------------------------------------- */
    {
        const std::string plain = "Hello, world";
        auto ok = checkSentenceSpans({{0, 5}}, plain);
        check(ok.error == SpanCheckError::Ok, "spans: legal half-open span is valid");

        auto reversed = checkSentenceSpans({{5, 0}}, plain);
        check(reversed.error == SpanCheckError::Reversed, "spans: end before start rejected");

        auto empty = checkSentenceSpans({{3, 3}}, plain);
        check(empty.error == SpanCheckError::Empty, "spans: zero-width span rejected");

        auto outOfRange = checkSentenceSpans({{0, 13}}, plain);
        check(outOfRange.error == SpanCheckError::OutOfRange, "spans: end past text rejected");

        auto overlap = checkSentenceSpans({{0, 5}, {3, 8}}, plain);
        check(overlap.error == SpanCheckError::Overlap, "spans: overlapping spans rejected");

        const std::string emoji = "Hi 😀 there";
        // The emoji occupies UTF-16 units 3 and 4; ending at 4 splits it.
        auto inside = checkSentenceSpans({{2, 4}}, emoji);
        check(inside.error == SpanCheckError::BoundaryInsideCodePoint,
              "spans: split inside a surrogate pair rejected");

        auto emojiOk = checkSentenceSpans({{0, 10}}, emoji);
        check(emojiOk.error == SpanCheckError::Ok, "spans: whole emoji text spans cleanly");
    }

    std::printf("\nengine checks: %d, failures: %d\n", g_checks, g_failures);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
