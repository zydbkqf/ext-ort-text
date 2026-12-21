/*
 * Load-time model contract for the text backends.  Mirrors the RN
 * `ModelContract`/`ModelConfig` split: the parser turns the PHP `load(config)`
 * array into plain enums and scalars, and the runner applies them to every
 * inference without re-reading the config.
 *
 * The contract is task-agnostic on purpose: each task reads only the fields it
 * owns, and an illegal combination (e.g. a scoreMode on a classifier) is
 * rejected here rather than guessed at run time.
 */

#ifndef ORTT_BACKEND_CONTRACT_H
#define ORTT_BACKEND_CONTRACT_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/* Forward-declared: the parser signatures only hold a pointer; the Zend type
 * itself is pulled in by the Zend-facing translation units. */
struct _zval_struct;
typedef struct _zval_struct zval;

namespace ortt {

enum class TaskKind { Embedding, Classifier, Ner, Pos, Reranker, Nli, Grammar };
enum class TypeIdsMode { None, Auto, Zeros };

enum class Pooling { Cls, Mean, Max, None };
enum class Activation { None, Softmax, Sigmoid };
enum class ScoreMode { Logit, Sigmoid, Softmax1 };
enum class NerScheme { Bio, Bioes };
enum class PosScheme { Ud, Penn };
enum class NerAggregation { First, Simple, Max };

struct BackendContract {
    TaskKind task = TaskKind::Classifier;

    // Input tensor names (model's own spelling); empty when not declared.
    std::string inputIds;
    std::string attentionMask;
    std::string typeIds;
    TypeIdsMode typeIdsMode = TypeIdsMode::None;

    // Output tensor names; the legal subset depends on the task.
    std::string tokenEmbeddings;
    std::string pooledEmbedding;
    std::string logits;

    Pooling pooling = Pooling::None;
    bool normalize = true;
    Activation activation = Activation::Softmax;
    ScoreMode scoreMode = ScoreMode::Logit;
    bool hasScoreMode = false;
    NerScheme labelScheme = NerScheme::Bio;
    PosScheme tagset = PosScheme::Ud;
    NerAggregation aggregation = NerAggregation::Simple;

    std::vector<std::string> id2label;

    // NLI columns resolved by label name (entailment / neutral / contradiction);
    // -1 until the lookup succeeds.
    int nliEntailment = -1;
    int nliNeutral = -1;
    int nliContradiction = -1;

    size_t maxBatchSize = 1;
    size_t maxSequenceLength = 0;  // 0 = no declared cap

    // ONNX dtype for the packed id / mask buffers; resolved from the session
    // metadata at load, defaulting to INT64 (BERT-style graphs).
    int32_t inputIdsDtype = 7;  // PHP_ORT_TENSOR_INT64
    int32_t maskDtype = 7;
};

/* Parse the PHP config array into a contract.  Throws TextError(CONFIG_INVALID)
 * on a self-contradictory config, and applies the task-level cross-checks
 * (§3.4 / §8.6) against the supplied task. */
BackendContract parseBackendContract(zval *config, TaskKind task);

/* Resolve the declared id/mask dtypes against the session input metadata when
 * the config did not pin them; called at load once. */
void resolveContractDtypes(BackendContract &contract, zval *sessionZ);

}  // namespace ortt

#endif  // ORTT_BACKEND_CONTRACT_H
