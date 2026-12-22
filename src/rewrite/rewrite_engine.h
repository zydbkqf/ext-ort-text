/*
 * Encoder-decoder seq2seq engine for the Rewriter.  Two graphs, one loop: the
 * encoder output is the only thing that makes the decoder meaningful, so the
 * pair is kept in one object instead of exposing two separately injectable
 * sessions.  The engine never builds a Session: both are supplied by the
 * caller through the core bridge, and strong references are held for the
 * engine's lifetime.
 *
 * A decode that fails to finish (cancellation, memory cap) throws without
 * returning ids: a caller that receives "half a sentence" must not read it as
 * "the model had nothing to change", which is the one wrong conclusion to
 * permit.
 */

#ifndef ORTT_REWRITE_ENGINE_H
#define ORTT_REWRITE_ENGINE_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core_bridge.h"
#include "rewrite/rewrite_decode.h"

namespace ortt {

struct Seq2SeqLimits {
    Seq2SeqIds ids;
    // Declared vocabulary of the artifact; checked against the graph's output.
    size_t vocabSize = 0;
    // Encoder input cap in tokens; 0 means the graph's own limit.
    size_t maxSourceTokens = 0;
    size_t maxNewTokens = 1;
    // Peak bytes this run may allocate; 0 disables the check.
    size_t memoryBudgetBytes = 0;
};

struct Seq2SeqRequest {
    std::vector<int32_t> sourceIds;
    // Polled before the encoder and before every decoder step.  A null callable
    // means no cancellation source (the PHP synchronous entry has none).
    std::function<bool()> cancelled;
};

struct Seq2SeqResult {
    std::vector<int32_t> ids;
    Seq2SeqFinish finish = Seq2SeqFinish::MaxNewTokens;
};

class Seq2SeqEngine {
public:
    Seq2SeqEngine(zval *encoderSession, zval *decoderSession, Seq2SeqLimits limits);
    Seq2SeqEngine(const Seq2SeqEngine &) = delete;
    Seq2SeqEngine &operator=(const Seq2SeqEngine &) = delete;
    ~Seq2SeqEngine();

    Seq2SeqResult run(const Seq2SeqRequest &request);

private:
    zval encoderSession_ = {};
    zval decoderSession_ = {};
    bool hasEncoder_ = false;
    bool hasDecoder_ = false;
    Seq2SeqLimits limits_;

    std::string encoderIdsName_;
    std::string encoderMaskName_;
    std::string decoderIdsName_;
    std::string decoderHiddenName_;
};

}  // namespace ortt

#endif  // ORTT_REWRITE_ENGINE_H
