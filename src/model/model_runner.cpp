#include "model/model_runner.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "dependency/dependency_aligner.h"
#include "dependency/dependency_decoder.h"
#include "id_batch.h"
#include "model/engine_numeric.h"
#include "tokenizer/tokenizer_adapter.hpp"
#include "text_error.h"

namespace ortt {

namespace {

/* Flatten + pack a row-major integer grid into a byte buffer of the requested
 * ONNX dtype (INT32 or INT64). The caller validates the grid already. */
std::vector<uint8_t> packIds(const std::vector<std::vector<int32_t>> &grid, int32_t dtype) {
    const bool asInt32 = dtype == PHP_ORT_TENSOR_INT32;
    const size_t esize = asInt32 ? sizeof(int32_t) : sizeof(int64_t);
    size_t cells = 0;
    for (const auto &row : grid) cells = checkedAdd(cells, row.size(), "ids");
    std::vector<uint8_t> buf;
    buf.resize(checkedByteCount(cells, esize, "ids"));
    size_t offset = 0;
    for (const auto &row : grid) {
        const size_t rowBytes = checkedByteCount(row.size(), esize, "ids");
        if (asInt32) {
            std::memcpy(buf.data() + offset, row.data(), row.size() * sizeof(int32_t));
        } else {
            auto *dst = reinterpret_cast<int64_t *>(buf.data() + offset);
            for (size_t i = 0; i < row.size(); ++i) dst[i] = static_cast<int64_t>(row[i]);
        }
        offset = checkedAdd(offset, rowBytes, "ids");
    }
    return buf;
}

std::vector<uint8_t> packMask(const std::vector<std::vector<uint8_t>> &grid, int32_t dtype) {
    const bool asInt32 = dtype == PHP_ORT_TENSOR_INT32;
    const size_t esize = asInt32 ? sizeof(int32_t) : sizeof(int64_t);
    size_t cells = 0;
    for (const auto &row : grid) cells = checkedAdd(cells, row.size(), "mask");
    std::vector<uint8_t> buf;
    buf.resize(checkedByteCount(cells, esize, "mask"));
    size_t offset = 0;
    for (const auto &row : grid) {
        const size_t rowBytes = checkedByteCount(row.size(), esize, "mask");
        if (asInt32) {
            auto *dst = reinterpret_cast<int32_t *>(buf.data() + offset);
            for (size_t i = 0; i < row.size(); ++i) dst[i] = row[i];
        } else {
            auto *dst = reinterpret_cast<int64_t *>(buf.data() + offset);
            for (size_t i = 0; i < row.size(); ++i) dst[i] = row[i];
        }
        offset = checkedAdd(offset, rowBytes, "mask");
    }
    return buf;
}

std::vector<uint8_t> flattenMask(const IdBatch &batch) {
    std::vector<uint8_t> flat;
    flat.reserve(checkedProduct(batch.batchSize, batch.seqLength, "mask"));
    for (const auto &row : batch.mask) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

/* Keep a contiguous row slice of an already-validated batch; the slice inherits
 * the source flags and rectangular shape, so it needs no re-validation. */
IdBatch sliceBatch(const IdBatch &src, size_t begin, size_t count) {
    IdBatch out;
    out.batchSize = count;
    out.seqLength = src.seqLength;
    out.hasMask = src.hasMask;
    out.hasTypeIds = src.hasTypeIds;
    out.hasWordIds = src.hasWordIds;
    out.hasOffsets = src.hasOffsets;
    out.hasTexts = src.hasTexts;
    auto sliceRows = [&](const auto &rows) {
        using Row = typename std::decay_t<decltype(rows.front())>;
        std::vector<Row> part;
        part.reserve(count);
        for (size_t i = begin; i < begin + count; ++i) part.push_back(rows[i]);
        return part;
    };
    out.ids = sliceRows(src.ids);
    out.mask = sliceRows(src.mask);
    if (src.hasTypeIds) out.typeIds = sliceRows(src.typeIds);
    if (src.hasWordIds) out.wordIds = sliceRows(src.wordIds);
    if (src.hasOffsets) out.offsets = sliceRows(src.offsets);
    if (src.hasTexts) out.texts = sliceRows(src.texts);
    return out;
}

/* Chunking is the runner's own business; BATCH_TOO_LARGE never escapes
 * this layer. A maxBatchSize of 0 falls back to one row per chunk. */
size_t chunkSize(const BackendContract &contract) {
    return contract.maxBatchSize == 0 ? 1 : contract.maxBatchSize;
}

/* A static session input dimension (>= 0) must equal the run descriptor; a
 * -1 dimension is dynamic and may vary.  Missing metadata leaves the check
 * open (legacy no-metadata path). */
void matchInputShape(const BackendContract &contract, size_t index,
                     const std::vector<int64_t> &shape, const char *what) {
    if (index >= contract.inputShapes.size()) return;
    const auto &expected = contract.inputShapes[index];
    if (expected.size() != shape.size()) {
        throw TextError(TextErrorCode::ModelContractMismatch,
                        std::string(what) + " input rank does not match the model");
    }
    for (size_t d = 0; d < shape.size(); ++d) {
        if (expected[d] >= 0 && expected[d] != shape[d]) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            std::string(what) + " input dimension " + std::to_string(d) +
                            " does not match the model");
        }
    }
}

/* Validate every planned chunk's static input shape before the first Core
 * inference.  The total request may exceed a static batch dimension as long as
 * each chunk matches it (e.g. static batch 2, batch 4, chunk 2 runs two chunks);
 * only the per-chunk batch shape is checked, not the request total. */
void validateChunkShapes(const BackendContract &contract, const IdBatch &batch,
                         size_t chunk) {
    for (size_t begin = 0; begin < batch.batchSize; begin += chunk) {
        const size_t count = std::min(chunk, batch.batchSize - begin);
        const std::vector<int64_t> shape{
            static_cast<int64_t>(count), static_cast<int64_t>(batch.seqLength)};
        if (contract.inputIdsIndex >= 0) {
            matchInputShape(contract, static_cast<size_t>(contract.inputIdsIndex),
                            shape, "ids");
        }
        if (contract.maskIndex >= 0) {
            matchInputShape(contract, static_cast<size_t>(contract.maskIndex),
                            shape, "mask");
        }
        if (contract.typeIdsIndex >= 0) {
            matchInputShape(contract, static_cast<size_t>(contract.typeIdsIndex),
                            shape, "typeIds");
        }
    }
}

template <class Fn>
void runInChunks(const IdBatch &batch, const BackendContract &contract, Fn &&fn) {
    const size_t chunk = chunkSize(contract);
    validateChunkShapes(contract, batch, chunk);
    for (size_t begin = 0; begin < batch.batchSize; begin += chunk) {
        const size_t count = std::min(chunk, batch.batchSize - begin);
        IdBatch part = sliceBatch(batch, begin, count);
        fn(part, begin);
    }
}

/* Run one chunk; the slice already respects maxBatchSize.  Descriptors are laid
 * out in model input order: when the session metadata resolved the slots, each
 * descriptor sits at the index its mapped name holds in the model; otherwise
 * fall back to the declared config order. */
CoreRunResult runChunk(SessionExecutor &executor, const BackendContract &contract,
                       const IdBatch &batch) {
    std::vector<uint8_t> idsBuf = packIds(batch.ids, contract.inputIdsDtype);
    std::vector<int64_t> idsShape{static_cast<int64_t>(batch.batchSize),
                                  static_cast<int64_t>(batch.seqLength)};

    const bool hasMask = !contract.attentionMask.empty();
    const bool hasType = !contract.typeIds.empty();
    std::vector<uint8_t> maskBuf, typeBuf;
    if (hasMask) maskBuf = packMask(batch.mask, contract.maskDtype);
    if (hasType) {
        if (batch.hasTypeIds) {
            typeBuf = packIds(batch.typeIds, contract.typeIdsDtype);
        } else {
            const size_t cells = checkedProduct(batch.batchSize, batch.seqLength, "typeIds");
            const size_t esize = contract.typeIdsDtype == PHP_ORT_TENSOR_INT32
                                     ? sizeof(int32_t) : sizeof(int64_t);
            typeBuf.assign(checkedByteCount(cells, esize, "typeIds"), 0);
        }
    }

    std::vector<RunInputDesc> descs;
    if (contract.inputCount == 0) {
        descs.push_back({idsBuf.data(), idsBuf.size(), idsShape, contract.inputIdsDtype});
        if (hasMask) descs.push_back({maskBuf.data(), maskBuf.size(), idsShape, contract.maskDtype});
        if (hasType) descs.push_back({typeBuf.data(), typeBuf.size(), idsShape, contract.typeIdsDtype});
    } else {
        descs.resize(contract.inputCount);
        auto place = [&](int index, const std::vector<uint8_t> &buf,
                         const std::vector<int64_t> &shape, int32_t dtype, const char *what) {
            if (index < 0 || static_cast<size_t>(index) >= descs.size()) {
                throw TextError(TextErrorCode::ModelContractMismatch, "input slot not resolved");
            }
            matchInputShape(contract, static_cast<size_t>(index), shape, what);
            descs[static_cast<size_t>(index)] = {buf.data(), buf.size(), shape, dtype};
        };
        place(contract.inputIdsIndex, idsBuf, idsShape, contract.inputIdsDtype, "ids");
        if (hasMask) place(contract.maskIndex, maskBuf, idsShape, contract.maskDtype, "mask");
        if (hasType) place(contract.typeIdsIndex, typeBuf, idsShape, contract.typeIdsDtype, "typeIds");
    }

    CoreRunResult result = executor.run(descs);
    if (!result.available) {
        throw TextError(TextErrorCode::FeatureUnavailable, result.error);
    }
    if (!result.runOk) {
        throw TextError(TextErrorCode::InferenceFailed, result.error.empty() ? "inference failed" : result.error);
    }
    return result;
}

const CoreOutput &pickOutput(const CoreRunResult &result, const std::string &name, const char *what) {
    const int index = findOutputIndex(result, name);
    if (index < 0) {
        throw TextError(TextErrorCode::InferenceFailed,
                        std::string("the session did not return output '") + name + "'");
    }
    return result.outputs[static_cast<size_t>(index)];
}

/* Checked element count over an output shape: reject negative/zero dimensions
 * and multiplication/byte-size overflow before any element count is trusted. */
size_t checkedTensorElements(const CoreOutput &out, const char *what) {
    size_t elements = 1;
    for (int64_t d : out.shape) {
        if (d < 0) {
            throw TextError(TextErrorCode::InferenceFailed, std::string(what) + " has a negative dimension");
        }
        if (d == 0) {
            throw TextError(TextErrorCode::InferenceFailed, std::string(what) + " has a zero dimension");
        }
        const size_t ud = static_cast<size_t>(d);
        if (elements > SIZE_MAX / ud) {
            throw TextError(TextErrorCode::InferenceFailed, std::string(what) + " element count overflows");
        }
        elements *= ud;
    }
    if (elements > SIZE_MAX / sizeof(float)) {
        throw TextError(TextErrorCode::InferenceFailed, std::string(what) + " byte size overflows");
    }
    return elements;
}

const float *readFloat(const CoreOutput &out, const char *what) {
    if (!out.valid) {
        throw TextError(TextErrorCode::InferenceFailed, std::string(what) + " output unreadable");
    }
    if (out.dtype != PHP_ORT_TENSOR_FLOAT) {
        throw TextError(TextErrorCode::ModelContractMismatch,
                        std::string(what) + " output dtype must be float");
    }
    const size_t elements = checkedTensorElements(out, what);
    if (out.bytes.size() != elements * sizeof(float)) {
        throw TextError(TextErrorCode::InferenceFailed,
                        std::string(what) + " output size disagrees with its shape");
    }
    return reinterpret_cast<const float *>(out.bytes.data());
}

}  // namespace

EmbeddingResult runEncoder(zval *sessionZ, const BackendContract &contract, const IdBatch &batch) {
    EmbeddingResult out;
    out.dimension = 0;
    auto bridge = makeBridgeExecutor(sessionZ);

    const bool tokenPool = !contract.tokenEmbeddings.empty() && contract.pooling != Pooling::None;

    runInChunks(batch, contract, [&](const IdBatch &part, size_t /*begin*/) {
        CoreRunResult result = runChunk(*bridge, contract, part);
        if (tokenPool) {
            const CoreOutput &hidden = pickOutput(result, contract.tokenEmbeddings, "token embeddings");
            if (hidden.shape.size() != 3) {
                throw TextError(TextErrorCode::InferenceFailed, "token embeddings are not rank 3");
            }
            const size_t rows = static_cast<size_t>(hidden.shape[0]);
            const size_t sequence = static_cast<size_t>(hidden.shape[1]);
            const size_t dim = static_cast<size_t>(hidden.shape[2]);
            const float *data = readFloat(hidden, "token embeddings");
            if (rows != part.batchSize || sequence != part.seqLength) {
                throw TextError(TextErrorCode::InferenceFailed, "token embeddings do not match the batch rectangle");
            }
            if (out.dimension != 0 && out.dimension != dim) {
                throw TextError(TextErrorCode::InferenceFailed, "embedding dimension changes across chunks");
            }
            out.dimension = dim;
            const std::vector<uint8_t> flatMask = flattenMask(part);
            std::vector<float> pooled = poolSequences(data, rows, sequence, dim,
                                                     flatMask.empty() ? nullptr : flatMask.data(),
                                                     contract.pooling);
            for (size_t b = 0; b < part.batchSize; ++b) {
                std::vector<float> row(pooled.begin() + b * dim, pooled.begin() + (b + 1) * dim);
                out.rows.push_back(std::move(row));
            }
        } else {
            const CoreOutput &pooled = pickOutput(result, contract.pooledEmbedding, "pooled embedding");
            if (pooled.shape.size() != 2) {
                throw TextError(TextErrorCode::InferenceFailed, "pooled embedding is not rank 2");
            }
            const size_t rows = static_cast<size_t>(pooled.shape[0]);
            const size_t dim = static_cast<size_t>(pooled.shape[1]);
            const float *data = readFloat(pooled, "pooled embedding");
            if (rows != part.batchSize) {
                throw TextError(TextErrorCode::InferenceFailed, "pooled embedding does not match the batch");
            }
            if (out.dimension != 0 && out.dimension != dim) {
                throw TextError(TextErrorCode::InferenceFailed, "embedding dimension changes across chunks");
            }
            out.dimension = dim;
            for (size_t b = 0; b < rows; ++b) {
                out.rows.emplace_back(data + b * dim, data + (b + 1) * dim);
            }
        }
    });

    if (contract.normalize) {
        for (auto &row : out.rows) normalizeL2(row.data(), out.dimension);
    }
    return out;
}

std::vector<ClassifyRow> runClassifier(SessionExecutor &executor, const BackendContract &contract,
                                       const IdBatch &batch, size_t topK, bool all) {
    std::vector<ClassifyRow> out;
    const bool isProbability = contract.activation != Activation::None;

    runInChunks(batch, contract, [&](const IdBatch &part, size_t /*begin*/) {
        CoreRunResult result = runChunk(executor, contract, part);
        const CoreOutput &logits = pickOutput(result, contract.headOutput, "classification logits");
        if (logits.shape.size() != 2) {
            throw TextError(TextErrorCode::InferenceFailed, "classification logits are not rank 2");
        }
        const size_t rows = static_cast<size_t>(logits.shape[0]);
        const size_t classes = static_cast<size_t>(logits.shape[1]);
        const float *data = readFloat(logits, "classification logits");
        if (rows != part.batchSize) {
            throw TextError(TextErrorCode::InferenceFailed,
                            "classification logits do not match the batch");
        }
        if (classes == 1 && contract.activation != Activation::Sigmoid) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "a single-class head must use activation 'sigmoid'");
        }
        if (!contract.id2label.empty() && contract.id2label.size() != classes) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "id2label length does not match the model's class count");
        }
        const size_t keep = all ? classes : std::min(topK, classes);

        for (size_t row = 0; row < part.batchSize; ++row) {
            const std::vector<float> scores = activate(data + row * classes, classes, contract.activation);
            std::vector<LabelScore> rowScores(classes);
            for (size_t c = 0; c < classes; ++c) {
                rowScores[c].id = static_cast<int32_t>(c);
                rowScores[c].score = scores[c];
                if (c < contract.id2label.size()) rowScores[c].label = contract.id2label[c];
            }
            std::stable_sort(rowScores.begin(), rowScores.end(),
                             [](const LabelScore &l, const LabelScore &r) { return l.score > r.score; });
            rowScores.resize(keep);
            out.push_back({std::move(rowScores), isProbability});
        }
    });
    return out;
}

std::vector<ClassifyRow> runClassifier(zval *sessionZ, const BackendContract &contract,
                                       const IdBatch &batch, size_t topK, bool all) {
    auto bridge = makeBridgeExecutor(sessionZ);
    return runClassifier(*bridge, contract, batch, topK, all);
}

static std::vector<std::vector<WordPrediction>> runTokenClassification(
    SessionExecutor &executor, const BackendContract &contract, const IdBatch &batch) {
    if (!batch.hasWordIds || !batch.hasOffsets || !batch.hasTexts) {
        throw TextError(TextErrorCode::InvalidInput,
                        "this task requires wordIds, offsets and texts");
    }
    std::vector<std::vector<WordPrediction>> out;
    runInChunks(batch, contract, [&](const IdBatch &part, size_t /*begin*/) {
        CoreRunResult result = runChunk(executor, contract, part);
        const CoreOutput &logits = pickOutput(result, contract.headOutput, "token logits");
        if (logits.shape.size() != 3) {
            throw TextError(TextErrorCode::InferenceFailed, "token logits are not rank 3");
        }
        const size_t rows = static_cast<size_t>(logits.shape[0]);
        const size_t sequence = static_cast<size_t>(logits.shape[1]);
        const size_t classes = static_cast<size_t>(logits.shape[2]);
        const float *data = readFloat(logits, "token logits");
        if (rows != part.batchSize || sequence != part.seqLength) {
            throw TextError(TextErrorCode::InferenceFailed, "token logits do not match the batch rectangle");
        }
        if (!contract.id2label.empty() && contract.id2label.size() != classes) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "id2label length does not match the model's class count");
        }
        for (size_t row = 0; row < part.batchSize; ++row) {
            const float *rowLogits = data + row * sequence * classes;
            out.push_back(aggregateRow(rowLogits, sequence, classes, part.wordIds[row],
                                       part.offsets[row], part.texts[row],
                                       contract.activation, contract.aggregation, contract.id2label));
        }
    });
    return out;
}

std::vector<std::vector<DecodedEntity>> runNer(zval *sessionZ, const BackendContract &contract,
                                               const IdBatch &batch) {
    auto bridge = makeBridgeExecutor(sessionZ);
    const auto words = runTokenClassification(*bridge, contract, batch);
    std::vector<std::vector<DecodedEntity>> out;
    out.reserve(words.size());
    for (size_t row = 0; row < words.size(); ++row) {
        out.push_back(decodeEntities(words[row], batch.texts[row], contract.labelScheme));
    }
    return out;
}

std::vector<std::vector<WordPrediction>> runPos(zval *sessionZ, const BackendContract &contract,
                                               const IdBatch &batch) {
    auto bridge = makeBridgeExecutor(sessionZ);
    return runTokenClassification(*bridge, contract, batch);
}

std::vector<std::vector<WordPrediction>> runPunctuator(zval *sessionZ, const BackendContract &contract,
                                                       const IdBatch &batch) {
    if (!batch.hasWordIds || !batch.hasOffsets || !batch.hasTexts) {
        throw TextError(TextErrorCode::InvalidInput,
                        "this task requires wordIds, offsets and texts");
    }
    auto bridge = makeBridgeExecutor(sessionZ);
    std::vector<std::vector<WordPrediction>> out;
    runInChunks(batch, contract, [&](const IdBatch &part, size_t /*begin*/) {
        CoreRunResult result = runChunk(*bridge, contract, part);
        const CoreOutput &logits = pickOutput(result, contract.headOutput, "punctuation logits");
        if (logits.shape.size() != 3) {
            throw TextError(TextErrorCode::InferenceFailed, "punctuation logits are not rank 3");
        }
        const size_t rows = static_cast<size_t>(logits.shape[0]);
        const size_t sequence = static_cast<size_t>(logits.shape[1]);
        const size_t classes = static_cast<size_t>(logits.shape[2]);
        if (classes != contract.id2label.size()) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "punctuation logits class axis does not match the configured label set");
        }
        const float *data = readFloat(logits, "punctuation logits");
        if (rows != part.batchSize || sequence != part.seqLength) {
            throw TextError(TextErrorCode::InferenceFailed, "punctuation logits do not match the batch rectangle");
        }
        for (size_t row = 0; row < part.batchSize; ++row) {
            const float *rowLogits = data + row * sequence * classes;
            out.push_back(aggregatePunctRow(rowLogits, sequence, classes, part.wordIds[row],
                                           part.offsets[row], part.texts[row], contract.activation,
                                           contract.aggregation, contract.id2label,
                                           contract.punctLabelMap));
        }
    });
    return out;
}

std::vector<RankedScore> runReranker(zval *sessionZ, const BackendContract &contract,
                                     const IdBatch &batch, size_t topK) {
    // topK == 0 short-circuits to an empty set before inference (spec §Rerank);
    // a SIZE_MAX sentinel means "keep every document".
    if (topK == 0) return {};

    auto bridge = makeBridgeExecutor(sessionZ);
    std::vector<RankedScore> ranked;
    runInChunks(batch, contract, [&](const IdBatch &part, size_t begin) {
        CoreRunResult result = runChunk(*bridge, contract, part);
        const CoreOutput &logits = pickOutput(result, contract.headOutput, "rerank logits");
        if (logits.shape.size() != 2) {
            throw TextError(TextErrorCode::InferenceFailed, "rerank logits are not rank 2");
        }
        const size_t rows = static_cast<size_t>(logits.shape[0]);
        const size_t classes = static_cast<size_t>(logits.shape[1]);
        const float *data = readFloat(logits, "rerank logits");
        if (rows != part.batchSize) {
            throw TextError(TextErrorCode::InferenceFailed,
                            "rerank logits do not match the batch");
        }
        for (size_t row = 0; row < part.batchSize; ++row) {
            const double score = combineScore(data + row * classes, classes, contract.scoreMode,
                                             contract.positiveClass);
            if (!std::isfinite(score)) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "rerank scoreMode does not agree with the output class count");
            }
            ranked.push_back({static_cast<int32_t>(begin + row), score});
        }
    });
    sortAndTruncate(ranked, topK);
    return ranked;
}

MatchDecision runNliMatcher(zval *sessionZ, const BackendContract &contract,
                            const IdBatch &batch, const MatchThresholds &thresholds,
                            const std::vector<PairBudget> *budgets) {
    if (batch.batchSize % 2 != 0) {
        throw TextError(TextErrorCode::InvalidInput,
                        "nli batch must hold an even number of interleaved forward/backward rows");
    }

    // One reference runs twice; a pair chunk keeps both directions in the same
    // inference so a chunk boundary never splits a forward/backward pair.
    size_t pairChunk = contract.maxBatchSize / 2;
    if (pairChunk == 0) pairChunk = 1;
    const size_t rowChunk = pairChunk * 2;

    validateChunkShapes(contract, batch, rowChunk);

    std::vector<NliProbabilities> all;
    all.reserve(batch.batchSize);

    auto bridge = makeBridgeExecutor(sessionZ);
    for (size_t begin = 0; begin < batch.batchSize; begin += rowChunk) {
        const size_t count = std::min(rowChunk, batch.batchSize - begin);
        IdBatch part = sliceBatch(batch, begin, count);
        CoreRunResult result = runChunk(*bridge, contract, part);
        const CoreOutput &logits = pickOutput(result, contract.headOutput, "nli logits");
        if (logits.shape.size() != 2) {
            throw TextError(TextErrorCode::InferenceFailed, "nli logits are not rank 2");
        }
        const size_t rows = static_cast<size_t>(logits.shape[0]);
        const size_t classes = static_cast<size_t>(logits.shape[1]);
        const float *data = readFloat(logits, "nli logits");
        if (rows != part.batchSize) {
            throw TextError(TextErrorCode::InferenceFailed, "nli logits do not match the batch");
        }
        for (size_t row = 0; row < part.batchSize; ++row) {
            std::string error;
            const auto probs = summarizeNliRow(
                data + row * classes, classes, contract.nliEntailment, contract.nliNeutral,
                contract.nliContradiction, &error);
            if (!probs.has_value()) {
                throw TextError(TextErrorCode::InferenceFailed, error);
            }
            all.push_back(*probs);
        }
    }

    std::vector<PairJudgement> pairs;
    pairs.reserve(all.size() / 2);
    for (size_t i = 0; i < all.size(); i += 2) {
        PairJudgement pair;
        pair.fwdEntailment = all[i].entailment;
        pair.fwdContradiction = all[i].contradiction;
        pair.bwdEntailment = all[i + 1].entailment;
        pair.bwdContradiction = all[i + 1].contradiction;
        if (budgets != nullptr && i / 2 < budgets->size()) {
            const PairBudget &budget = (*budgets)[i / 2];
            pair.answerTruncated = budget.answerTruncated;
            pair.referenceTruncated = budget.referenceTruncated;
        }
        pairs.push_back(pair);
    }
    return decideMatch(pairs, thresholds, contract.matchDirection);
}

namespace {

struct FlatSentence {
    size_t textIndex;
    DependencySentence sentence;
};

}  // namespace

std::vector<std::vector<DependencyTree>> runDependencyParser(
    zval *sessionZ, const BackendContract &contract, const DependencyLabelSet &labels,
    TokenizerSink &adapter, const std::vector<std::string> &texts) {
    std::vector<std::vector<DependencyTree>> out(texts.size());
    auto bridge = makeBridgeExecutor(sessionZ);

    std::vector<FlatSentence> flat;
    for (size_t t = 0; t < texts.size(); ++t) {
        const std::string &input = texts[t];
        if (input.empty()) continue;

        const SentenceBreakResult spans = splitSentences(input);
        if (spans.status == SentenceBreakStatus::InvalidUtf8) {
            throw TextError(TextErrorCode::InvalidUnicodeInput,
                            "text " + std::to_string(t) + " is not well-formed UTF-8");
        }
        if (spans.status != SentenceBreakStatus::Ok) {
            throw TextError(TextErrorCode::InferenceFailed, "sentence splitting overflowed offsets");
        }

        const DependencyAlignResult aligned = alignDependencyTokens(input, spans.spans);
        if (aligned.status == DependencyAlignStatus::InvalidUtf8) {
            throw TextError(TextErrorCode::InvalidUnicodeInput,
                            "text " + std::to_string(t) + " is not well-formed UTF-8");
        }
        if (aligned.status != DependencyAlignStatus::Ok) {
            throw TextError(TextErrorCode::InferenceFailed, "dependency token alignment failed");
        }

        for (const DependencySentence &sentence : aligned.sentences) {
            if (sentence.tokens.size() > contract.maxTokens) {
                throw TextError(TextErrorCode::InputTooLong,
                                "sentence at " + std::to_string(sentence.start) + " has " +
                                    std::to_string(sentence.tokens.size()) + " tokens, maxTokens is " +
                                    std::to_string(contract.maxTokens));
            }
            flat.push_back(FlatSentence{t, sentence});
        }
    }
    if (flat.empty()) return out;

    const size_t relClasses = labels.deprel.size();
    const size_t uposClasses = labels.upos.size();
    const bool hasPos = uposClasses != 0;
    const size_t chunk = contract.maxBatchSize == 0 ? 1 : contract.maxBatchSize;

    for (size_t begin = 0; begin < flat.size(); begin += chunk) {
        const size_t count = std::min(chunk, flat.size() - begin);
        size_t width = 1;
        for (size_t b = 0; b < count; ++b) {
            width = std::max(width, flat[begin + b].sentence.tokens.size() + 1);
        }
        const size_t rows = count * width;
        const size_t batchRelStride = width * relClasses;

        std::vector<int64_t> grid(rows * kSubwordsPerWord, 0);
        for (size_t b = 0; b < count; ++b) {
            const FlatSentence &item = flat[begin + b];
            const size_t base = b * width;
            grid[base * kSubwordsPerWord] = kRootSlotToken;
            const auto &tokens = item.sentence.tokens;
            for (size_t i = 0; i < tokens.size(); ++i) {
                TokenizedSequence encoded;
                const TokenizerError error = adapter.encode(tokens[i].text, false, encoded);
                if (error != TokenizerError::None) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "tokenizer failed on dependency token '" + tokens[i].text + "'");
                }
                if (encoded.ids.empty()) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "tokenizer produced no ids for dependency token '" + tokens[i].text + "'");
                }
                if (encoded.ids.size() > kSubwordsPerWord) {
                    throw TextError(TextErrorCode::InputTooLong,
                                    "dependency token '" + tokens[i].text + "' needs " +
                                        std::to_string(encoded.ids.size()) + " subwords, the model accepts " +
                                        std::to_string(kSubwordsPerWord));
                }
                const size_t row = (base + i + 1) * kSubwordsPerWord;
                for (size_t s = 0; s < encoded.ids.size(); ++s) {
                    grid[row + s] = static_cast<int64_t>(encoded.ids[s]);
                }
            }
        }

        const std::vector<int64_t> shape{static_cast<int64_t>(count),
                                         static_cast<int64_t>(width),
                                         static_cast<int64_t>(kSubwordsPerWord)};
        std::vector<RunInputDesc> descs;
        descs.push_back({grid.data(), grid.size() * sizeof(int64_t), shape, PHP_ORT_TENSOR_INT64});

        CoreRunResult result = (*bridge).run(descs);
        if (!result.available) {
            throw TextError(TextErrorCode::FeatureUnavailable, result.error);
        }
        if (!result.runOk) {
            throw TextError(TextErrorCode::InferenceFailed,
                            result.error.empty() ? "inference failed" : result.error);
        }

        const CoreOutput &arc = pickOutput(result, contract.arcOutput, "arc scores");
        const CoreOutput &rel = pickOutput(result, contract.relOutput, "relation scores");
        if (arc.shape.size() != 3 || static_cast<size_t>(arc.shape[0]) != count ||
            static_cast<size_t>(arc.shape[1]) != width || static_cast<size_t>(arc.shape[2]) != width) {
            throw TextError(TextErrorCode::InferenceFailed, "s_arc shape does not match the batch");
        }
        if (rel.shape.size() != 4 || static_cast<size_t>(rel.shape[0]) != count ||
            static_cast<size_t>(rel.shape[1]) != width || static_cast<size_t>(rel.shape[2]) != width ||
            static_cast<size_t>(rel.shape[3]) != relClasses) {
            throw TextError(TextErrorCode::InferenceFailed, "s_rel shape does not match the batch");
        }

        const CoreOutput *pos = nullptr;
        if (hasPos) {
            pos = &pickOutput(result, contract.posOutput, "upos scores");
            if (pos->shape.size() != 3 || static_cast<size_t>(pos->shape[0]) != count ||
                static_cast<size_t>(pos->shape[1]) != width ||
                static_cast<size_t>(pos->shape[2]) != uposClasses) {
                throw TextError(TextErrorCode::InferenceFailed, "s_pos shape does not match the batch");
            }
        }

        const float *arcData = readFloat(arc, "arc scores");
        const float *relData = readFloat(rel, "relation scores");
        const float *posData = pos != nullptr ? readFloat(*pos, "upos scores") : nullptr;

        for (size_t b = 0; b < count; ++b) {
            const FlatSentence &item = flat[begin + b];
            const DependencySentence &sentence = item.sentence;
            const size_t n = sentence.tokens.size();

            std::vector<float> arcScores(n * (n + 1));
            std::vector<float> relScores(n * (n + 1) * relClasses);
            std::vector<int32_t> uposIds;
            uposIds.reserve(n);

            for (size_t i = 0; i < n; ++i) {
                const float *source = arcData + (b * width + i + 1) * width;
                std::copy(source, source + n + 1,
                          arcScores.begin() + static_cast<std::ptrdiff_t>(i * (n + 1)));
                const float *relSource = relData + (b * width + i + 1) * batchRelStride;
                std::copy(relSource, relSource + (n + 1) * relClasses,
                          relScores.begin() + static_cast<std::ptrdiff_t>(i * (n + 1) * relClasses));
                if (posData != nullptr) {
                    const float *posRow = posData + (b * width + i + 1) * uposClasses;
                    for (size_t k = 0; k < uposClasses; ++k) {
                        if (!std::isfinite(posRow[k])) {
                            throw TextError(TextErrorCode::ModelContractMismatch,
                                            "upos scores contain a non-finite value");
                        }
                    }
                    uposIds.push_back(static_cast<int32_t>(
                        std::max_element(posRow, posRow + uposClasses) - posRow));
                }
            }

            DependencyDecodeResult decoded = decodeDependencySentence(
                sentence, arcScores, {}, posData != nullptr ? &uposIds : nullptr,
                labels, contract.maxTokens, relClasses != 0 ? &relScores : nullptr);

            switch (decoded.status) {
                case DependencyDecodeStatus::Ok:
                    break;
                case DependencyDecodeStatus::LabelOutOfRange:
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "the model emitted a label id outside the label resource");
                case DependencyDecodeStatus::TokenLimitExceeded:
                    throw TextError(TextErrorCode::InputTooLong, "sentence exceeds maxTokens");
                case DependencyDecodeStatus::EmptySentence:
                    continue;
                case DependencyDecodeStatus::ShapeMismatch:
                case DependencyDecodeStatus::NoValidHead:
                    throw TextError(TextErrorCode::InferenceFailed, "dependency decoding failed");
            }
            out[item.textIndex].push_back(std::move(decoded.tree));
        }
    }
    return out;
}

}  // namespace ortt
