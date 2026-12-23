/*
 * Per-task backend runners.  Each runner packs the validated IdBatch into the
 * core ABI raw-buffer inputs, runs one synchronous inference through
 * core_bridge, reads the output tensor back, and applies the task head
 * decoder.  Result types stay plain C++ so the Zend layer only fills PHP
 * arrays; no ABI handle or borrowed pointer crosses this boundary.
 */

#ifndef ORTT_MODEL_RUNNER_H
#define ORTT_MODEL_RUNNER_H

#include <cstddef>
#include <string>
#include <vector>

#include "dependency/dependency_types.h"
#include "id_batch.h"
#include "model/backend_contract.h"
#include "model/engine_decode.h"
#include "model/engine_match.h"
#include "model/engine_score.h"
#include "model/session_io.h"

struct _zval_struct;
typedef struct _zval_struct zval;

namespace ortt {

struct EmbeddingResult {
    std::vector<std::vector<float>> rows;
    size_t dimension = 0;
};

struct LabelScore {
    int32_t id = 0;
    float score = 0.0f;
    std::string label;
};

struct ClassifyRow {
    std::vector<LabelScore> labels;
    bool isProbability = false;
};

/* Encoder: pool the token states (or take a supplied pooled vector), then L2
 * normalise per row when the contract asks for it. */
EmbeddingResult runEncoder(zval *sessionZ, const BackendContract &contract,
                           const IdBatch &batch);

/* Classifier: read `[B, C]` logits, apply the activation, rank per row. */
std::vector<ClassifyRow> runClassifier(zval *sessionZ, const BackendContract &contract,
                                       const IdBatch &batch, size_t topK, bool all);

/* Executor-backed classifier, for tests that inject a fake session. */
std::vector<ClassifyRow> runClassifier(SessionExecutor &executor,
                                       const BackendContract &contract,
                                       const IdBatch &batch, size_t topK, bool all);

/* NER: aggregate subword labels per word, then merge into entities. */
std::vector<std::vector<DecodedEntity>> runNer(zval *sessionZ, const BackendContract &contract,
                                                const IdBatch &batch);

/* POS: aggregate subword labels per word; one tag per real word. */
std::vector<std::vector<WordPrediction>> runPos(zval *sessionZ, const BackendContract &contract,
                                                const IdBatch &batch);

/* Punctuator: aggregate subword punctuation predictions per word. A non-empty
 * labelMap remaps the raw winner to the frozen five-label contract; an empty
 * labelMap uses the 15-way compound head, which passes through and parses a
 * mark plus an optional capitalize action. */
std::vector<std::vector<WordPrediction>> runPunctuator(zval *sessionZ,
                                                       const BackendContract &contract,
                                                       const IdBatch &batch);

/* Reranker: one score per pair row, transformed by the contract scoreMode,
 * then sorted by score (ties keep the original index). */
std::vector<RankedScore> runReranker(zval *sessionZ, const BackendContract &contract,
                                     const IdBatch &batch, size_t topK);

/* NLI matcher: the batch holds 2N interleaved rows (row 2i = forward, row
 * 2i+1 = backward for reference i). Each pair is summarized to entailment /
 * contradiction, aggregated both ways, then decided against the thresholds.
 * `budgets`, when present, carries the per-reference truncation flags from the
 * prepare stage; a null pointer leaves every flag at its default false. */
MatchDecision runNliMatcher(zval *sessionZ, const BackendContract &contract,
                            const IdBatch &batch, const MatchThresholds &thresholds,
                            const std::vector<PairBudget> *budgets = nullptr);

/* Dependency parser: split and align the input, pack one 3D subword grid per
 * batch, read the biaffine arc/relation (and optional UPOS) heads, decode each
 * sentence into a single-rooted tree. Results align 1:1 with `texts`. */
std::vector<std::vector<DependencyTree>> runDependencyParser(
    zval *sessionZ, const BackendContract &contract, const DependencyLabelSet &labels,
    class TokenizerSink &adapter, const std::vector<std::string> &texts);

}  // namespace ortt

#endif  // ORTT_MODEL_RUNNER_H
