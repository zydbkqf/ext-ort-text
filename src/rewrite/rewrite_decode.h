/*
 * Greedy decode loop for an encoder-decoder Rewriter.  Pure C++: the per-step
 * logits are supplied through a callback, so this is testable without a core
 * Session or ORT.  Ties go to the lowest id (the raw argmax winner is EP-
 * dependent, and the token-level golden must not depend on the execution
 * provider).  `pad` is treated as an ordinary token: a decoder that emits it
 * mid-sequence produced a wrong sentence, and dropping it would turn a visible
 * defect into a slightly shorter one.  Only `eos` ends the loop.
 */

#ifndef ORTT_REWRITE_DECODE_H
#define ORTT_REWRITE_DECODE_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace ortt {

enum class Seq2SeqFinish { Eos, MaxNewTokens };

const char *seq2SeqFinishName(Seq2SeqFinish finish);

// The three ids the decoder loop is built around.  They come from the model
// catalog, never from the tokenizer's defaults: mT5 uses `pad` (0) as its
// decoder start, so "start from bos" is wrong for exactly the model we ship,
// and silently wrong - it produces text.
struct Seq2SeqIds {
    int32_t decoderStart = 0;
    int32_t eos = 0;
    int32_t pad = 0;
};

struct GreedySettings {
    Seq2SeqIds ids;
    size_t maxNewTokens = 1;
    // Declared vocabulary size, used to reject a graph that returns a different
    // one.  0 means "believe the first step", which the catalog never allows.
    size_t vocabSize = 0;
};

struct GreedyOutcome {
    // Generated ids, `decoderStart` and the final `eos` excluded.
    std::vector<int32_t> ids;
    Seq2SeqFinish finish = Seq2SeqFinish::MaxNewTokens;
};

/*
 * One decoder step: given the ids fed so far (including `decoderStart`),
 * return the logits for the next position.  Throwing from here aborts the
 * decode and the exception is propagated unchanged, which is how cancellation
 * and a memory cap leave the loop without becoming a finish reason.
 */
using LogitsFn = std::function<std::vector<float>(const std::vector<int32_t> &decoderInputIds)>;

GreedyOutcome greedyDecode(const GreedySettings &settings, const LogitsFn &nextLogits);

// How a finished decode falls back to the source. A budget cut or an
// untokenizable decode returns the original sentence verbatim; a normal eos
// decode leaves both flags clear so the caller guards the generated text.
struct RewriteFallback {
    std::string source;
    bool truncated = false;
    bool decodeFailed = false;
};

RewriteFallback applyRewriteFallback(std::string_view source, Seq2SeqFinish finish,
                                     bool decodeOk);

}  // namespace ortt

#endif  // ORTT_REWRITE_DECODE_H
