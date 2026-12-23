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
#include <string>

#include "core_bridge.h"
#include "rewrite/rewrite_runner.h"

namespace ortt {

struct Seq2SeqLimits {
    Seq2SeqIds ids;
    // Declared vocabulary of the artifact; checked against the graph's output.
    size_t vocabSize = 0;
    // Encoder input cap in tokens; 0 means the graph's own limit.
    size_t maxSourceTokens = 0;
    size_t maxNewTokens = 1;
    // Estimated activation bytes this run may allocate; 0 disables the check.
    size_t memoryBudgetBytes = 0;
    // Output slots the two graphs are bound by name, not by output order.
    std::string encoderHiddenName = "encoder_hidden_states";
    std::string decoderLogitsName = "logits";
};

class Seq2SeqEngine : public Seq2SeqRunner {
public:
    Seq2SeqEngine(zval *encoderSession, zval *decoderSession, Seq2SeqLimits limits);
    Seq2SeqEngine(const Seq2SeqEngine &) = delete;
    Seq2SeqEngine &operator=(const Seq2SeqEngine &) = delete;
    ~Seq2SeqEngine() override;

    Seq2SeqResult run(const Seq2SeqRequest &request) override;

private:
    zval encoderSession_ = {};
    zval decoderSession_ = {};
    bool hasEncoder_ = false;
    bool hasDecoder_ = false;
    Seq2SeqLimits limits_;

    // Input slots resolved against the session metadata at load time, indexed by
    // model order; the run descriptors are laid out in this order, not in the
    // order the engine lists them. -1 until the lookup succeeds.
    int encoderIdsIndex_ = -1;
    int encoderMaskIndex_ = -1;
    int decoderIdsIndex_ = -1;
    int decoderHiddenIndex_ = -1;
    size_t encoderInputCount_ = 0;
    size_t decoderInputCount_ = 0;
};

}  // namespace ortt

#endif  // ORTT_REWRITE_ENGINE_H
