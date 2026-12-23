#include "rewrite/rewrite_decode.h"

#include <algorithm>
#include <cmath>

#include "text_error.h"

namespace ortt {

const char *seq2SeqFinishName(Seq2SeqFinish finish) {
    return finish == Seq2SeqFinish::Eos ? "eos" : "max-new-tokens";
}

namespace {

[[noreturn]] void contractError(const std::string &detail) {
    throw TextError(TextErrorCode::ModelContractMismatch, detail);
}

// Lowest id wins a tie: argmax over the raw floats is EP-dependent.
int32_t argmaxLowest(const std::vector<float> &logits) {
    if (logits.empty()) contractError("the decoder returned an empty logits row");
    size_t best = 0;
    for (size_t index = 1; index < logits.size(); ++index) {
        if (logits[index] > logits[best]) best = index;
    }
    return static_cast<int32_t>(best);
}

void rejectNonFinite(const std::vector<float> &logits, size_t step) {
    for (float value : logits) {
        // NaN makes argmax meaningless (every comparison is false, so the first
        // element wins) and would silently emit token 0 forever.
        if (!std::isfinite(value)) {
            contractError("the decoder returned a non-finite logit at step " + std::to_string(step));
        }
    }
}

void checkVocabulary(const std::vector<float> &logits, const GreedySettings &settings, size_t step) {
    if (settings.vocabSize == 0) {
        contractError("the decode settings declare no vocabulary size");
        return;
    }
    if (logits.size() != settings.vocabSize) {
        contractError("the decoder returned " + std::to_string(logits.size()) + " logits at step " +
                      std::to_string(step) + ", the catalog declares " + std::to_string(settings.vocabSize));
    }
}

}  // namespace

GreedyOutcome greedyDecode(const GreedySettings &settings, const LogitsFn &nextLogits) {
    if (settings.maxNewTokens == 0) {
        throw TextError(TextErrorCode::ConfigInvalid, "maxNewTokens must be at least 1");
    }
    if (!nextLogits) throw TextError(TextErrorCode::ConfigInvalid, "the decoder step is not callable");

    GreedyOutcome outcome;
    outcome.ids.reserve(settings.maxNewTokens);
    std::vector<int32_t> fed{settings.ids.decoderStart};

    for (size_t step = 0; step < settings.maxNewTokens; ++step) {
        const std::vector<float> logits = nextLogits(fed);
        rejectNonFinite(logits, step);
        checkVocabulary(logits, settings, step);
        const int32_t next = argmaxLowest(logits);

        if (next == settings.ids.eos) {
            outcome.finish = Seq2SeqFinish::Eos;
            return outcome;
        }
        outcome.ids.push_back(next);
        fed.push_back(next);
    }

    // The budget ran out on the last step, so the last generated token is part
    // of the answer but the sentence may be incomplete.  The caller (the GEC
    // profile) decides what to do with that; the decoder reports it instead of
    // hiding it.
    outcome.finish = Seq2SeqFinish::MaxNewTokens;
    return outcome;
}

RewriteFallback applyRewriteFallback(std::string_view source, Seq2SeqFinish finish,
                                     bool decodeOk) {
    RewriteFallback fallback;
    if (finish == Seq2SeqFinish::MaxNewTokens) {
        fallback.truncated = true;
        fallback.source.assign(source);
        return fallback;
    }
    if (!decodeOk) {
        fallback.decodeFailed = true;
        fallback.source.assign(source);
    }
    return fallback;
}

}  // namespace ortt
