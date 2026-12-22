/*
 * Sentence-level rewriting through the seq2seq engine.  One public step, no
 * generation parameters: the caller passes a sentence, not a prompt, and there
 * is nothing to sample, temperature or top-k.  The tokenizer is the artifact's
 * own and must not carry a truncation limit: a truncated prompt would rewrite
 * the beginning of a sentence while the rest stays wrong, reported as a full
 * success.  The engine's maxSourceTokens is the cap, and it throws INPUT_TOO_LONG.
 */

#ifndef ORTT_REWRITE_PROFILE_H
#define ORTT_REWRITE_PROFILE_H

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "rewrite/rewrite_engine.h"
#include "rewrite/rewrite_guard.h"
#include "tokenizer/tokenizer_adapter.hpp"

namespace ortt {

struct RewriteConfig {
    // Prepended to the sentence before encoding.  Empty means no prefix.
    std::string promptPrefix;
    // T5/mT5 expect the source to end with the eos id; leaving it off shifts the
    // decoder's first step without any visible error.
    bool appendSourceEos = true;
    int32_t sourceEosId = 0;
};

struct RewriteResult {
    // The rewritten sentence, or the original when truncated / decodeFailed.
    std::string text;
    // The decoder ran out of budget, so the original sentence is returned.
    bool truncated = false;
    // The decoder produced ids the tokenizer could not turn back into text.
    // The original sentence is returned rather than the untokenizable remainder:
    // a half-decoded string shown as a correction is worse than no correction.
    bool decodeFailed = false;
    // What the guard did to a decode that finished; None on every fallback,
    // because there the text is the original sentence and nothing was guarded.
    RewriteOutputGuard guard = RewriteOutputGuard::None;
};

RewriteResult rewriteSentence(Seq2SeqEngine &engine, const TokenizerAdapter &tokenizer,
                             const RewriteConfig &config, std::string_view text);

}  // namespace ortt

#endif  // ORTT_REWRITE_PROFILE_H
