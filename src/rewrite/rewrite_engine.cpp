#include "rewrite/rewrite_engine.h"

#include <utility>

#include "id_batch.h"
#include "text_error.h"

namespace ortt {

namespace {

[[noreturn]] void runFailed(const std::string &detail) {
    throw TextError(TextErrorCode::InferenceFailed, detail);
}

[[noreturn]] void contractBroken(const std::string &detail) {
    throw TextError(TextErrorCode::ModelContractMismatch, detail);
}

// Resolve the single input slot named `name`. A duplicated name is an invalid
// export: the first match must not be silently preferred over the second.
int resolveInputSlot(const std::vector<CoreInputInfo> &infos, const std::string &name,
                     const char *what) {
    int found = -1;
    for (size_t i = 0; i < infos.size(); ++i) {
        if (infos[i].name != name) continue;
        if (found >= 0) {
            contractBroken(std::string(what) + " declares a duplicate input '" + name + "'");
        }
        found = static_cast<int>(i);
    }
    if (found < 0) {
        contractBroken(std::string(what) + " must declare input '" + name + "'");
    }
    return found;
}

std::vector<CoreInputInfo> readInputs(zval *session, const char *what) {
    std::string error;
    const size_t count = sessionInputCount(session, error);
    if (count == 0) {
        contractBroken(std::string(what) + " session input metadata unavailable: " +
                       (error.empty() ? "model declares no inputs" : error));
    }
    std::vector<CoreInputInfo> infos;
    infos.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        CoreInputInfo info = sessionInputInfo(session, i);
        if (!info.valid) {
            contractBroken(std::string(what) + " session input metadata unavailable: " + info.error);
        }
        infos.push_back(std::move(info));
    }
    return infos;
}

void requireInt64(const CoreInputInfo &info, const char *what) {
    if (info.dtype != PHP_ORT_TENSOR_INT64) {
        contractBroken(std::string(what) + " input '" + info.name + "' must be int64 token ids");
    }
}

void requireRank(const CoreInputInfo &info, const char *what, size_t rank) {
    if (info.shape.size() != rank) {
        contractBroken(std::string(what) + " input '" + info.name + "' must be rank " +
                       std::to_string(rank));
    }
}

const CoreOutput &pickOutputByName(const CoreRunResult &result, const std::string &name,
                                   const char *what) {
    const int index = findOutputIndex(result, name);
    if (index < 0) {
        contractBroken(std::string(what) + " output '" + name + "' is absent");
    }
    return result.outputs[static_cast<size_t>(index)];
}

// Load-time check that a graph declares the named output with the expected dtype
// and rank; output order is not treated as a stable contract.
void requireOutputSlot(zval *session, const std::string &name, const char *what,
                       int32_t dtype, size_t rank) {
    std::string error;
    const size_t count = sessionOutputCount(session, error);
    if (count == 0) {
        contractBroken(std::string(what) + " session output metadata unavailable: " +
                       (error.empty() ? "model declares no outputs" : error));
    }
    int matched = -1;
    for (size_t i = 0; i < count; ++i) {
        const CoreOutputInfo info = sessionOutputInfo(session, i);
        if (!info.valid) {
            contractBroken(std::string(what) + " session output metadata unavailable: " + info.error);
        }
        if (info.name != name) continue;
        if (matched >= 0) {
            contractBroken(std::string(what) + " declares a duplicate output '" + name + "'");
        }
        matched = static_cast<int>(i);
        if (info.dtype != dtype) {
            contractBroken(std::string(what) + " output '" + name + "' has the wrong dtype");
        }
        if (info.shape.size() != rank) {
            contractBroken(std::string(what) + " output '" + name + "' must be rank " +
                           std::to_string(rank));
        }
    }
    if (matched < 0) {
        contractBroken(std::string(what) + " graph must declare output '" + name + "'");
    }
}

// Shape, dtype and buffer size are one check: a float16 tensor has the right
// shape, and a pointer cast below would read it at twice the element width.
const float *readLogitsRow(const CoreOutput &logits, size_t positions, size_t vocab,
                           std::vector<float> &rowOut) {
    if (!logits.valid) contractBroken("the decoder logits output is unreadable");
    if (logits.dtype != PHP_ORT_TENSOR_FLOAT) {
        contractBroken("the decoder logits must be float32");
    }
    if (logits.shape.size() != 3 || logits.shape[0] != 1 ||
        static_cast<size_t>(logits.shape[1]) != positions ||
        static_cast<size_t>(logits.shape[2]) != vocab) {
        contractBroken("the decoder logits must be [1," + std::to_string(positions) + "," +
                       std::to_string(vocab) + "]");
    }
    const size_t expected = checkedByteCount(checkedProduct(positions, vocab, "logits"), sizeof(float),
                                            "logits");
    if (logits.bytes.size() != expected) {
        contractBroken("the decoder logits buffer size disagrees with its shape");
    }
    const float *base = reinterpret_cast<const float *>(logits.bytes.data());
    if (base == nullptr) runFailed("the decoder returned an empty logits buffer");
    rowOut.assign(base + (positions - 1) * vocab, base + positions * vocab);
    return rowOut.data();
}

}  // namespace

Seq2SeqEngine::Seq2SeqEngine(zval *encoderSession, zval *decoderSession, Seq2SeqLimits limits)
    : limits_(std::move(limits)) {
    if (encoderSession == nullptr || decoderSession == nullptr) {
        throw TextError(TextErrorCode::ConfigInvalid, "both the encoder and the decoder graph are required");
    }
    if (limits_.vocabSize == 0) {
        throw TextError(TextErrorCode::ConfigInvalid, "vocabSize must be declared by the catalog entry");
    }
    if (limits_.maxNewTokens == 0) {
        throw TextError(TextErrorCode::ConfigInvalid, "maxNewTokens must be at least 1");
    }

    std::string encError, decError;
    if (resolveSession(encoderSession, encError) == nullptr) {
        throw TextError(TextErrorCode::ModelLoadFailed,
                        "encoder session is not a valid core session: " +
                            (encError.empty() ? "unresolvable" : encError));
    }
    if (resolveSession(decoderSession, decError) == nullptr) {
        throw TextError(TextErrorCode::ModelLoadFailed,
                        "decoder session is not a valid core session: " +
                            (decError.empty() ? "unresolvable" : decError));
    }

    // Validate every contract against the caller's zval before taking a
    // reference. A throwing C++ constructor never runs its destructor, so if a
    // check below failed after ZVAL_COPY the borrowed session refcounts would
    // never be released.
    const auto encoderInputs = readInputs(encoderSession, "encoder");
    const auto decoderInputs = readInputs(decoderSession, "decoder");
    encoderInputCount_ = encoderInputs.size();
    decoderInputCount_ = decoderInputs.size();
    if (encoderInputCount_ != 2 || decoderInputCount_ != 2) {
        contractBroken("the encoder and decoder graphs each declare exactly two inputs");
    }

    encoderIdsIndex_ = resolveInputSlot(encoderInputs, "input_ids", "encoder");
    encoderMaskIndex_ = resolveInputSlot(encoderInputs, "attention_mask", "encoder");
    if (encoderIdsIndex_ == encoderMaskIndex_) {
        contractBroken("encoder ids and mask map to the same input slot");
    }
    requireInt64(encoderInputs[static_cast<size_t>(encoderIdsIndex_)], "encoder");
    requireInt64(encoderInputs[static_cast<size_t>(encoderMaskIndex_)], "encoder");
    requireRank(encoderInputs[static_cast<size_t>(encoderIdsIndex_)], "encoder", 2);
    requireRank(encoderInputs[static_cast<size_t>(encoderMaskIndex_)], "encoder", 2);

    decoderIdsIndex_ = resolveInputSlot(decoderInputs, "decoder_input_ids", "decoder");
    decoderHiddenIndex_ = resolveInputSlot(decoderInputs, "encoder_hidden_states", "decoder");
    if (decoderIdsIndex_ == decoderHiddenIndex_) {
        contractBroken("decoder ids and hidden state map to the same input slot");
    }
    requireInt64(decoderInputs[static_cast<size_t>(decoderIdsIndex_)], "decoder");
    requireRank(decoderInputs[static_cast<size_t>(decoderIdsIndex_)], "decoder", 2);
    const CoreInputInfo &hiddenInfo = decoderInputs[static_cast<size_t>(decoderHiddenIndex_)];
    if (hiddenInfo.dtype != PHP_ORT_TENSOR_FLOAT) {
        contractBroken("the decoder expects 'encoder_hidden_states' as float32");
    }
    requireRank(hiddenInfo, "decoder", 3);

    // Outputs are bound by name; order in the exported graph is not a contract.
    requireOutputSlot(encoderSession, limits_.encoderHiddenName, "encoder",
                      PHP_ORT_TENSOR_FLOAT, 3);
    requireOutputSlot(decoderSession, limits_.decoderLogitsName, "decoder",
                      PHP_ORT_TENSOR_FLOAT, 3);

    // All checks passed; now hold strong references for the engine's lifetime.
    ZVAL_COPY(&encoderSession_, encoderSession);
    ZVAL_COPY(&decoderSession_, decoderSession);
    hasEncoder_ = true;
    hasDecoder_ = true;
}

Seq2SeqEngine::~Seq2SeqEngine() {
    if (hasEncoder_) zval_ptr_dtor(&encoderSession_);
    if (hasDecoder_) zval_ptr_dtor(&decoderSession_);
}

Seq2SeqResult Seq2SeqEngine::run(const Seq2SeqRequest &request) {
    const Seq2SeqLimits &limits = limits_;

    if (request.sourceIds.empty()) {
        throw TextError(TextErrorCode::InvalidInput, "sourceIds must hold at least one token");
    }
    if (limits.maxSourceTokens != 0 && request.sourceIds.size() > limits.maxSourceTokens) {
        // Truncation would rewrite the first sentence and leave the rest untouched
        // while reporting success for the whole input.
        throw TextError(TextErrorCode::InputTooLong,
                        "the prompt encodes to " + std::to_string(request.sourceIds.size()) +
                            " tokens, the model caps at " + std::to_string(limits.maxSourceTokens));
    }
    if (request.cancelled && request.cancelled()) {
        throw TextError(TextErrorCode::RequestCancelled, "the decode was cancelled before the encoder ran");
    }

    // Encoder: ids and mask are int64, shape [1, S]. Descriptors fill the
    // resolved slots in model input order.
    const size_t sourceLen = request.sourceIds.size();
    std::vector<int64_t> encoderIds(request.sourceIds.begin(), request.sourceIds.end());
    std::vector<int64_t> encoderMask(sourceLen, 1);
    const std::vector<int64_t> sourceShape{1, static_cast<int64_t>(sourceLen)};

    // The decoder logits upper bound is known before the encoder runs; reject a
    // hopeless budget up front so it fails before the encoder allocates anything.
    const size_t logitsBytes = checkedByteCount(
        checkedProduct(limits.maxNewTokens, limits.vocabSize, "logits"), sizeof(float), "logits");
    if (limits.memoryBudgetBytes != 0 && logitsBytes > limits.memoryBudgetBytes) {
        throw TextError(TextErrorCode::MemoryLimitExceeded,
                        "the decode needs about " + std::to_string(logitsBytes) +
                            " bytes of logits activations, the cap is " +
                            std::to_string(limits.memoryBudgetBytes));
    }

    std::vector<RunInputDesc> encoderDescs(encoderInputCount_);
    encoderDescs[static_cast<size_t>(encoderIdsIndex_)] = {
        encoderIds.data(), encoderIds.size() * sizeof(int64_t), sourceShape, PHP_ORT_TENSOR_INT64};
    encoderDescs[static_cast<size_t>(encoderMaskIndex_)] = {
        encoderMask.data(), encoderMask.size() * sizeof(int64_t), sourceShape, PHP_ORT_TENSOR_INT64};
    CoreRunResult encoderResult = runDescs(&encoderSession_, encoderDescs);
    if (!encoderResult.available) throw TextError(TextErrorCode::FeatureUnavailable, encoderResult.error);
    if (!encoderResult.runOk) runFailed(encoderResult.error.empty() ? "encoder inference failed" : encoderResult.error);

    const CoreOutput &hidden = pickOutputByName(encoderResult, limits.encoderHiddenName, "the encoder");
    if (!hidden.valid) contractBroken("the encoder returned an unreadable hidden state");
    if (hidden.dtype != PHP_ORT_TENSOR_FLOAT) contractBroken("the encoder returned a non-float32 hidden state");
    if (hidden.shape.size() != 3 || hidden.shape[0] != 1 ||
        static_cast<size_t>(hidden.shape[1]) != sourceLen) {
        contractBroken("the encoder returned shape [" + std::to_string(hidden.shape.size()) +
                       " dims], expected [1," + std::to_string(sourceLen) + ",H]");
    }
    const size_t hiddenSize = static_cast<size_t>(hidden.shape[2]);
    if (hiddenSize == 0) contractBroken("the encoder returned a zero-width hidden state");
    const size_t hiddenBytes = checkedByteCount(checkedProduct(sourceLen, hiddenSize, "hidden"),
                                                sizeof(float), "hidden");
    if (hidden.bytes.size() != hiddenBytes) {
        contractBroken("the encoder hidden buffer size disagrees with its shape");
    }

    if (limits.memoryBudgetBytes != 0) {
        // Estimated activation bytes only: this does not cover the model weights,
        // ORT's intermediate activations or scratch buffers, so it is not a hard
        // peak-memory ceiling. The logits bound was checked before the encoder;
        // the hidden bytes are now recomputed from the actual encoder shape.
        const size_t need = checkedAdd(hiddenBytes, logitsBytes, "activation estimate");
        if (need > limits.memoryBudgetBytes) {
            throw TextError(TextErrorCode::MemoryLimitExceeded,
                            "the decode needs about " + std::to_string(need) +
                                " bytes of activations, the cap is " +
                                std::to_string(limits.memoryBudgetBytes));
        }
    }

    GreedySettings settings;
    settings.ids = limits.ids;
    settings.maxNewTokens = limits.maxNewTokens;
    settings.vocabSize = limits.vocabSize;

    const RunInputDesc hiddenDesc{hidden.bytes.data(), hidden.bytes.size(), hidden.shape,
                                  PHP_ORT_TENSOR_FLOAT};
    std::vector<int64_t> fed;
    fed.reserve(limits.maxNewTokens + 1);
    std::vector<float> rowScratch;

    const GreedyOutcome outcome = greedyDecode(settings, [&](const std::vector<int32_t> &prefix) {
        if (request.cancelled && request.cancelled()) {
            throw TextError(TextErrorCode::RequestCancelled,
                            "the decode was cancelled at step " + std::to_string(prefix.size()));
        }
        fed.assign(prefix.begin(), prefix.end());
        const std::vector<int64_t> decodeShape{1, static_cast<int64_t>(fed.size())};
        std::vector<int64_t> decoderIds(fed.begin(), fed.end());
        std::vector<RunInputDesc> decoderDescs(decoderInputCount_);
        decoderDescs[static_cast<size_t>(decoderIdsIndex_)] = {
            decoderIds.data(), decoderIds.size() * sizeof(int64_t), decodeShape, PHP_ORT_TENSOR_INT64};
        decoderDescs[static_cast<size_t>(decoderHiddenIndex_)] = hiddenDesc;
        CoreRunResult decodeResult = runDescs(&decoderSession_, decoderDescs);
        if (!decodeResult.available) {
            throw TextError(TextErrorCode::FeatureUnavailable, decodeResult.error);
        }
        if (!decodeResult.runOk) {
            runFailed(decodeResult.error.empty() ? "decoder inference failed" : decodeResult.error);
        }
        const CoreOutput &logits = pickOutputByName(decodeResult, limits.decoderLogitsName, "the decoder");
        readLogitsRow(logits, fed.size(), limits.vocabSize, rowScratch);
        return rowScratch;
    });

    Seq2SeqResult result;
    result.ids = outcome.ids;
    result.finish = outcome.finish;
    return result;
}

}  // namespace ortt
