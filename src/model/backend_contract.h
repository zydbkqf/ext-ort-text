/*
 * Load-time model contract for the text backends: the parser turns the PHP
 * `load(config)` array into plain enums and scalars, and the runner applies them
 * to every inference without re-reading the config.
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

enum class TaskKind { Embedding, Classifier, Ner, Pos, Reranker, Nli, Grammar, Parse, Punctuation, Rewrite };
enum class TypeIdsMode { None, Auto, Zeros };

enum class Pooling { Cls, Mean, Max, None };
enum class Activation { None, Softmax, Sigmoid };
enum class ScoreMode { Logit, Sigmoid, Softmax1 };
enum class NerScheme { Bio, Bioes };
enum class PosScheme { Ud, Penn };
enum class NerAggregation { First, Simple, Max };
// NLI bidirectional aggregation: Both entails only when both directions hold;
// Forward reads the forward (reference -> answer) direction alone.
enum class MatchDirection { Both, Forward };

struct BackendContract {
    TaskKind task = TaskKind::Classifier;

    // Input tensor names (model's own spelling); empty when not declared.
    std::string inputIds;
    std::string attentionMask;
    std::string typeIds;
    TypeIdsMode typeIdsMode = TypeIdsMode::None;

    // Input slots resolved against the session metadata at load time, indexed by
    // model order; -1 until the lookup succeeds.  The run descriptors are laid
    // out in this model order, not in the order the config lists them.
    int inputIdsIndex = -1;
    int maskIndex = -1;
    int typeIdsIndex = -1;
    size_t inputCount = 0;

    // Static input shapes recorded from session metadata, indexed by model
    // input order.  A -1 dimension is dynamic and may vary at run time; a
    // non-negative dimension is static and the run descriptor must match it.
    std::vector<std::vector<int64_t>> inputShapes;

    // Output tensor names; the legal subset depends on the task.
    std::string tokenEmbeddings;
    std::string pooledEmbedding;
    std::string logits;

    // Dependency parser heads: biaffine arc scores, per-head relation scores and
    // optional UPOS scores. The POS head is absent when the graph exposes no
    // `s_pos` output.
    std::string arcOutput;
    std::string relOutput;
    std::string posOutput;

    // Resolved task-head output name: `outputs.outputName` when present, else
    // `outputs.logits`.  The runner reads this single name; no positional or
    // count-based fallback is applied.
    std::string headOutput;

    Pooling pooling = Pooling::None;
    bool normalize = true;
    Activation activation = Activation::Softmax;
    ScoreMode scoreMode = ScoreMode::Logit;
    bool hasScoreMode = false;
    NerScheme labelScheme = NerScheme::Bio;
    PosScheme tagset = PosScheme::Ud;
    NerAggregation aggregation = NerAggregation::Simple;

    // Reranker C=2 softmax1 positive-class index; -1 means "default to 1".
    int32_t positiveClass = -1;
    MatchDirection matchDirection = MatchDirection::Both;

    std::vector<std::string> id2label;

    // Punctuator: raw model class id -> frozen 5-label contract id. Non-empty on
    // the five-label path; empty selects the 15-way compound head, which passes
    // the raw winner through without a remap.
    std::vector<int32_t> punctLabelMap;

    // Dependency parser label tables: relation labels and UPOS labels, indexed
    // by model class id. Both must be dense 0..n-1 by construction.
    std::vector<std::string> id2deprel;
    std::vector<std::string> id2upos;

    // NLI columns resolved by label name (entailment / neutral / contradiction);
    // -1 until the lookup succeeds.
    int nliEntailment = -1;
    int nliNeutral = -1;
    int nliContradiction = -1;

    size_t maxBatchSize = 1;
    size_t maxSequenceLength = 0;  // 0 = no declared cap
    size_t maxTokens = 0;  // parser per-sentence word cap; 0 = no declared cap

    // Per-call prefix chosen by task role; empty when the model adds none.
    std::string prefixDefault;
    std::string prefixQuery;
    std::string prefixPassage;

    // Pad id used by the text entry to pad rows to the rectangle; absent when
    // the caller feeds ids directly and pads themselves.
    bool hasPadToken = false;
    int32_t padTokenId = 0;

    // Per-input ONNX dtype, resolved from session metadata at load. The int64
    // initializers are parser defaults only; a successfully loaded model always
    // carries the metadata-resolved dtype, and metadata unavailable rejects load.
    int32_t inputIdsDtype = 7;  // PHP_ORT_TENSOR_INT64
    int32_t maskDtype = 7;
    int32_t typeIdsDtype = 7;

    // Rewriter: encoder-decoder seq2seq contract.  The three special ids come
    // from the catalog entry, never from the tokenizer defaults; the vocabulary
    // size is checked against the decoder logits at run time.
    size_t vocabSize = 0;
    size_t maxNewTokens = 1;
    int32_t decoderStart = 0;
    int32_t eos = 0;
    int32_t pad = 0;
    bool hasSpecialTokens = false;
    std::string promptPrefix;
    size_t memoryBudgetBytes = 0;
    // Output slots the two graphs are bound by name (not by output order).
    std::string encoderHiddenOutput = "encoder_hidden_states";
    std::string decoderLogitsOutput = "logits";
};

/* Parse the PHP config array into a contract.  Throws TextError(CONFIG_INVALID)
 * on a self-contradictory config, and applies the task-level cross-checks
 * against the supplied task. */
BackendContract parseBackendContract(zval *config, TaskKind task);

/* Resolve the declared inputs against the session metadata at load once:
 * look each configured name up by model input name, record its slot index,
 * dtype and static shape, and verify full coverage, no duplicate mapping and
 * an allowed dtype.  Throws MODEL_CONTRACT_MISMATCH when the session metadata
 * is unavailable or does not match the contract. */
void resolveContractInputs(BackendContract &contract, zval *sessionZ);

}  // namespace ortt

#endif  // ORTT_BACKEND_CONTRACT_H
