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

const CoreInputInfo *findInput(const std::vector<CoreInputInfo> &infos, const std::string &name) {
    for (const CoreInputInfo &info : infos) {
        if (info.name == name) return &info;
    }
    return nullptr;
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

const CoreOutput &pickOutput(const CoreRunResult &result, const char *what) {
    if (result.outputs.empty()) runFailed(std::string(what) + " returned no outputs");
    return result.outputs.front();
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

    ZVAL_COPY(&encoderSession_, encoderSession);
    ZVAL_COPY(&decoderSession_, decoderSession);
    hasEncoder_ = true;
    hasDecoder_ = true;

    // Names come from the catalog-free convention both exported graphs share.
    // A graph that does not follow it is rejected here rather than fed by
    // position: feeding by position is how a mask ends up in the ids slot and
    // the model still returns a tensor.
    const auto encoderInputs = readInputs(&encoderSession_, "encoder");
    const auto decoderInputs = readInputs(&decoderSession_, "decoder");

    const CoreInputInfo *encIds = findInput(encoderInputs, "input_ids");
    const CoreInputInfo *encMask = findInput(encoderInputs, "attention_mask");
    if (encIds == nullptr || encMask == nullptr) {
        contractBroken("the encoder graph must declare 'input_ids' and 'attention_mask'");
    }
    requireInt64(*encIds, "encoder");
    requireInt64(*encMask, "encoder");

    const CoreInputInfo *decIds = findInput(decoderInputs, "decoder_input_ids");
    const CoreInputInfo *decHidden = findInput(decoderInputs, "encoder_hidden_states");
    if (decIds == nullptr || decHidden == nullptr) {
        contractBroken("the decoder graph must declare 'decoder_input_ids' and 'encoder_hidden_states'");
    }
    requireInt64(*decIds, "decoder");
    if (decHidden->dtype != PHP_ORT_TENSOR_FLOAT) {
        contractBroken("the decoder expects 'encoder_hidden_states' as float32");
    }

    encoderIdsName_ = encIds->name;
    encoderMaskName_ = encMask->name;
    decoderIdsName_ = decIds->name;
    decoderHiddenName_ = decHidden->name;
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

    // Encoder: ids and mask are int64, shape [1, S].
    const size_t sourceLen = request.sourceIds.size();
    std::vector<int64_t> encoderIds(request.sourceIds.begin(), request.sourceIds.end());
    std::vector<int64_t> encoderMask(sourceLen, 1);
    const std::vector<int64_t> sourceShape{1, static_cast<int64_t>(sourceLen)};
    const std::vector<RunInputDesc> encoderDescs{
        {encoderIds.data(), encoderIds.size() * sizeof(int64_t), sourceShape, PHP_ORT_TENSOR_INT64},
        {encoderMask.data(), encoderMask.size() * sizeof(int64_t), sourceShape, PHP_ORT_TENSOR_INT64},
    };
    CoreRunResult encoderResult = runDescs(&encoderSession_, encoderDescs);
    if (!encoderResult.available) throw TextError(TextErrorCode::FeatureUnavailable, encoderResult.error);
    if (!encoderResult.runOk) runFailed(encoderResult.error.empty() ? "encoder inference failed" : encoderResult.error);

    const CoreOutput &hidden = pickOutput(encoderResult, "the encoder");
    if (!hidden.valid) contractBroken("the encoder returned an unreadable hidden state");
    if (hidden.dtype != PHP_ORT_TENSOR_FLOAT) contractBroken("the encoder returned a non-float32 hidden state");
    if (hidden.shape.size() != 3 || hidden.shape[0] != 1 ||
        static_cast<size_t>(hidden.shape[1]) != sourceLen) {
        contractBroken("the encoder returned shape [" + std::to_string(hidden.shape.size()) +
                       " dims], expected [1," + std::to_string(sourceLen) + ",H]");
    }
    const size_t hiddenSize = static_cast<size_t>(hidden.shape[2]);

    if (limits.memoryBudgetBytes != 0) {
        // The logits tensor is the peak: the decoder returns every position, so one
        // step allocates maxNewTokens x vocab floats.  Checked before the first
        // step because throwing after half a sentence produced is the same as
        // throwing before, only slower.
        const size_t hiddenBytes = checkedByteCount(checkedProduct(sourceLen, hiddenSize, "hidden"),
                                                    sizeof(float), "hidden");
        const size_t logitsBytes = checkedByteCount(checkedProduct(limits.maxNewTokens, limits.vocabSize,
                                                                  "logits"),
                                                    sizeof(float), "logits");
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
        const std::vector<RunInputDesc> decoderDescs{
            {decoderIds.data(), decoderIds.size() * sizeof(int64_t), decodeShape, PHP_ORT_TENSOR_INT64},
            hiddenDesc,
        };
        CoreRunResult decodeResult = runDescs(&decoderSession_, decoderDescs);
        if (!decodeResult.available) {
            throw TextError(TextErrorCode::FeatureUnavailable, decodeResult.error);
        }
        if (!decodeResult.runOk) {
            runFailed(decodeResult.error.empty() ? "decoder inference failed" : decodeResult.error);
        }
        const CoreOutput &logits = pickOutput(decodeResult, "the decoder");
        readLogitsRow(logits, fed.size(), limits.vocabSize, rowScratch);
        return rowScratch;
    });

    Seq2SeqResult result;
    result.ids = outcome.ids;
    result.finish = outcome.finish;
    return result;
}

}  // namespace ortt
