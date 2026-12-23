/*
 * Decoder/encoder pair the rewrite profile runs against.  The profile depends
 * on this interface rather than the concrete core-backed engine so the decode
 * and fallback paths can be exercised with a test double that returns a fixed
 * result, without a Session or ORT.
 */

#ifndef ORTT_REWRITE_RUNNER_H
#define ORTT_REWRITE_RUNNER_H

#include <cstdint>
#include <functional>
#include <vector>

#include "rewrite/rewrite_decode.h"

namespace ortt {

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

class Seq2SeqRunner {
public:
    virtual ~Seq2SeqRunner() = default;
    virtual Seq2SeqResult run(const Seq2SeqRequest &request) = 0;
};

}  // namespace ortt

#endif  // ORTT_REWRITE_RUNNER_H
