#include "model/backend_contract.h"

#include <cstdint>
#include <cstring>
#include <set>
#include <unordered_map>
#include <vector>

#include "core_bridge.h"
#include "dependency/dependency_types.h"
#include "text_error.h"
#include "zend_hash.h"

namespace ortt {

namespace {

const char *asString(zval *ht, const char *key) {
    zval *v = zend_hash_str_find(Z_ARRVAL_P(ht), key, std::strlen(key));
    if (v == nullptr || Z_TYPE_P(v) != IS_STRING) return nullptr;
    return Z_STRVAL_P(v);
}

bool hasKey(zval *ht, const char *key) {
    zval *v = zend_hash_str_find(Z_ARRVAL_P(ht), key, std::strlen(key));
    return v != nullptr && !Z_ISUNDEF_P(v);
}

bool asBool(zval *ht, const char *key, bool fallback) {
    zval *v = zend_hash_str_find(Z_ARRVAL_P(ht), key, std::strlen(key));
    if (v == nullptr || Z_ISUNDEF_P(v)) return fallback;
    if (Z_TYPE_P(v) == IS_TRUE) return true;
    if (Z_TYPE_P(v) == IS_FALSE) return false;
    throw TextError(TextErrorCode::ConfigInvalid, std::string(key) + " must be a boolean");
}

size_t asSize(zval *ht, const char *key, size_t fallback) {
    zval *v = zend_hash_str_find(Z_ARRVAL_P(ht), key, std::strlen(key));
    if (v == nullptr || Z_ISUNDEF_P(v)) return fallback;
    if (Z_TYPE_P(v) != IS_LONG) {
        throw TextError(TextErrorCode::ConfigInvalid, std::string(key) + " must be an integer");
    }
    long n = Z_LVAL_P(v);
    if (n < 0) throw TextError(TextErrorCode::ConfigInvalid, std::string(key) + " must be non-negative");
    return static_cast<size_t>(n);
}

// Signed optional integer; `missing` is returned when the key is absent.
int32_t asInt32(zval *ht, const char *key, int32_t missing) {
    zval *v = zend_hash_str_find(Z_ARRVAL_P(ht), key, std::strlen(key));
    if (v == nullptr || Z_ISUNDEF_P(v)) return missing;
    if (Z_TYPE_P(v) != IS_LONG) {
        throw TextError(TextErrorCode::ConfigInvalid, std::string(key) + " must be an integer");
    }
    long n = Z_LVAL_P(v);
    if (n < INT32_MIN || n > INT32_MAX) {
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string(key) + " exceeds the 32-bit integer range");
    }
    return static_cast<int32_t>(n);
}

std::string enumString(zval *ht, const char *section, const char *key) {
    zval *sec = zend_hash_str_find(Z_ARRVAL_P(ht), section, std::strlen(section));
    if (sec == nullptr || Z_TYPE_P(sec) != IS_ARRAY) return {};
    const char *v = asString(sec, key);
    return v != nullptr ? v : "";
}

template <class E>
E parseEnum(const std::string &raw, const std::unordered_map<std::string, E> &map,
            const char *field, E fallback) {
    if (raw.empty()) return fallback;
    auto it = map.find(raw);
    if (it == map.end()) {
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string(field) + " has unsupported value '" + raw + "'");
    }
    return it->second;
}

std::vector<std::string> asLabelList(zval *ht, const char *key) {
    std::vector<std::string> labels;
    zval *v = zend_hash_str_find(Z_ARRVAL_P(ht), key, std::strlen(key));
    if (v == nullptr || Z_ISUNDEF_P(v)) return labels;
    if (Z_TYPE_P(v) != IS_ARRAY) {
        throw TextError(TextErrorCode::ConfigInvalid, std::string(key) + " must be an array");
    }
    zval *entry;
    ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(v), entry) {
        if (Z_TYPE_P(entry) != IS_STRING) {
            throw TextError(TextErrorCode::ConfigInvalid, "id2label entries must be strings");
        }
        labels.emplace_back(Z_STRVAL_P(entry), Z_STRLEN_P(entry));
    }
    ZEND_HASH_FOREACH_END();
    return labels;
}

std::vector<std::string> labelListSection(zval *ht, const char *section, const char *key) {
    zval *sec = zend_hash_str_find(Z_ARRVAL_P(ht), section, std::strlen(section));
    if (sec == nullptr || Z_TYPE_P(sec) != IS_ARRAY) return {};
    return asLabelList(sec, key);
}

std::vector<int32_t> asIntList(zval *ht, const char *key) {
    std::vector<int32_t> values;
    zval *v = zend_hash_str_find(Z_ARRVAL_P(ht), key, std::strlen(key));
    if (v == nullptr || Z_ISUNDEF_P(v)) return values;
    if (Z_TYPE_P(v) != IS_ARRAY) {
        throw TextError(TextErrorCode::ConfigInvalid, std::string(key) + " must be an array");
    }
    zval *entry;
    ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(v), entry) {
        if (Z_TYPE_P(entry) != IS_LONG) {
            throw TextError(TextErrorCode::ConfigInvalid, std::string(key) + " entries must be integers");
        }
        long n = Z_LVAL_P(entry);
        if (n < INT32_MIN || n > INT32_MAX) {
            throw TextError(TextErrorCode::ConfigInvalid,
                            std::string(key) + " entries exceed the 32-bit integer range");
        }
        values.push_back(static_cast<int32_t>(n));
    }
    ZEND_HASH_FOREACH_END();
    return values;
}

int labelIndex(const std::vector<std::string> &labels, const char *wanted) {
    for (size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] == wanted) return static_cast<int>(i);
    }
    return -1;
}

const char *taskName(TaskKind task) {
    switch (task) {
        case TaskKind::Embedding: return "embedding";
        case TaskKind::Classifier: return "classification";
        case TaskKind::Ner: return "ner";
        case TaskKind::Pos: return "pos";
        case TaskKind::Reranker: return "rerank";
        case TaskKind::Nli: return "nli";
        case TaskKind::Grammar: return "grammar";
        case TaskKind::Parse: return "parse";
        case TaskKind::Punctuation: return "punctuation";
        case TaskKind::Rewrite: return "rewrite";
    }
    return "model";
}

void rejectEmbeddingOutputs(const BackendContract &c, const char *task) {
    if (!c.tokenEmbeddings.empty() || !c.pooledEmbedding.empty()) {
        throw TextError(TextErrorCode::ConfigInvalid,
                        std::string("tokenEmbeddings / pooledEmbedding belong to task 'embedding' only") +
                            std::string(" (task '") + task + "')");
    }
}

/* Every task-input/output combination that the contract forbids
 * is rejected here, not guessed at run time. */
void validateTaskContract(BackendContract &c) {
    if (c.maxBatchSize < 1) {
        throw TextError(TextErrorCode::ConfigInvalid, "maxBatchSize must be at least 1");
    }
    // Rewriter owns two encoder/decoder sessions and resolves its own graph
    // inputs from session metadata; the single-model inputs.inputIds mapping
    // does not apply to it.
    if (c.task != TaskKind::Rewrite && c.inputIds.empty()) {
        throw TextError(TextErrorCode::ConfigInvalid, "inputs.inputIds is required");
    }
    const char *task = taskName(c.task);

    switch (c.task) {
        case TaskKind::Reranker: {
            if (!c.hasScoreMode) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "task 'rerank' needs scoreMode ('logit' / 'sigmoid' / 'softmax1')");
            }
            if (c.positiveClass >= 0 && c.scoreMode != ScoreMode::Softmax1) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "positiveClass only applies to scoreMode 'softmax1'");
            }
            if (c.typeIdsMode == TypeIdsMode::Zeros) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "typeIds 'zeros' is not allowed for pair tasks; use 'auto' or 'none'");
            }
            if (c.pooling != Pooling::None) {
                throw TextError(TextErrorCode::ConfigInvalid, "pooling does not apply to task 'rerank'");
            }
            rejectEmbeddingOutputs(c, task);
            break;
        }
        case TaskKind::Nli: {
            if (c.maxBatchSize < 2) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "task 'nli' needs maxBatchSize of at least 2; each reference runs forward and backward in one inference");
            }
            if (c.typeIdsMode == TypeIdsMode::Zeros) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "typeIds 'zeros' is not allowed for pair tasks; use 'auto' or 'none'");
            }
            if (c.pooling != Pooling::None) {
                throw TextError(TextErrorCode::ConfigInvalid, "pooling does not apply to task 'nli'");
            }
            rejectEmbeddingOutputs(c, task);
            if (c.headOutput.empty()) {
                throw TextError(TextErrorCode::ConfigInvalid, "task 'nli' needs outputs.logits or outputs.outputName");
            }
            c.nliEntailment = labelIndex(c.id2label, "entailment");
            c.nliNeutral = labelIndex(c.id2label, "neutral");
            c.nliContradiction = labelIndex(c.id2label, "contradiction");
            if (c.id2label.size() != 3) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "task 'nli' needs exactly three id2label entries");
            }
            if (c.nliEntailment < 0 || c.nliNeutral < 0 || c.nliContradiction < 0) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "task 'nli' needs id2label entries 'entailment', 'neutral' and 'contradiction'");
            }
            if (c.nliEntailment == c.nliNeutral || c.nliEntailment == c.nliContradiction ||
                c.nliNeutral == c.nliContradiction) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "task 'nli' label entries must be unique");
            }
            break;
        }
        case TaskKind::Embedding: {
            const bool hasTokens = !c.tokenEmbeddings.empty();
            const bool hasPooled = !c.pooledEmbedding.empty();
            if (!hasTokens && !hasPooled) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "task 'embedding' needs tokenEmbeddings or pooledEmbedding");
            }
            if (!hasTokens && c.pooling != Pooling::None) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "pooling '" +
                                    std::string(c.pooling == Pooling::Cls ? "cls"
                                                : c.pooling == Pooling::Mean ? "mean" : "max") +
                                    "' needs tokenEmbeddings; a pooled-only model must declare pooling 'none'");
            }
            if (hasTokens && c.pooling == Pooling::None && !hasPooled) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "pooling must be explicit for a token-embedding model");
            }
            break;
        }
        case TaskKind::Classifier: {
            if (c.hasScoreMode) {
                throw TextError(TextErrorCode::ConfigInvalid, "scoreMode belongs to task 'rerank' only");
            }
            if (c.headOutput.empty()) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                std::string(task) + " needs outputs.logits or outputs.outputName");
            }
            rejectEmbeddingOutputs(c, task);
            break;
        }
        case TaskKind::Ner:
        case TaskKind::Pos: {
            if (c.hasScoreMode) {
                throw TextError(TextErrorCode::ConfigInvalid, "scoreMode belongs to task 'rerank' only");
            }
            if (c.headOutput.empty()) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                std::string(task) + " needs outputs.logits or outputs.outputName");
            }
            rejectEmbeddingOutputs(c, task);
            if (c.id2label.empty()) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                std::string(task) + " needs id2label to map class ids to labels");
            }
            break;
        }
        case TaskKind::Grammar: {
            if (c.hasScoreMode) {
                throw TextError(TextErrorCode::ConfigInvalid, "scoreMode belongs to task 'rerank' only");
            }
            rejectEmbeddingOutputs(c, task);
            if (c.headOutput.empty()) {
                throw TextError(TextErrorCode::ConfigInvalid, "grammar needs outputs.logits or outputs.outputName");
            }
            if (c.id2label.empty()) {
                throw TextError(TextErrorCode::ConfigInvalid, "grammar needs id2label");
            }
            break;
        }
        case TaskKind::Parse: {
            if (c.hasScoreMode) {
                throw TextError(TextErrorCode::ConfigInvalid, "scoreMode belongs to task 'rerank' only");
            }
            rejectEmbeddingOutputs(c, task);
            if (!c.attentionMask.empty() || !c.typeIds.empty()) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "task 'parse' feeds subwords only; it takes no attention mask or type ids");
            }
            if (c.id2deprel.empty()) {
                throw TextError(TextErrorCode::ConfigInvalid, "task 'parse' needs labels.deprel");
            }
            if (c.maxTokens == 0) {
                throw TextError(TextErrorCode::ConfigInvalid, "task 'parse' needs maxTokens");
            }
            break;
        }
        case TaskKind::Punctuation: {
            if (c.hasScoreMode) {
                throw TextError(TextErrorCode::ConfigInvalid, "scoreMode belongs to task 'rerank' only");
            }
            rejectEmbeddingOutputs(c, task);
            static const std::vector<std::string> kPunctLabels =
                {"none", "comma", "period", "question", "exclamation"};
            static const std::vector<std::string> kCompoundLabels = {
                "OU", "OO", ".O", "!O", ",O", ".U", "!U", ",U",
                ":O", ";O", ":U", "'O", "-O", "?O", "?U"};
            if (c.id2label == kPunctLabels) {
                if (!c.typeIds.empty()) {
                    throw TextError(TextErrorCode::ConfigInvalid,
                                    "task 'punctuation' five-label head takes no type ids");
                }
                if (c.punctLabelMap.size() != 5) {
                    throw TextError(TextErrorCode::ConfigInvalid,
                                    "task 'punctuation' needs a 5-class labelMap");
                }
                for (const int32_t mapped : c.punctLabelMap) {
                    if (mapped < 0 || mapped >= 5) {
                        throw TextError(TextErrorCode::ConfigInvalid,
                                        "labelMap entries must be in the 0..4 label range");
                    }
                }
            } else if (c.id2label == kCompoundLabels) {
                if (!c.punctLabelMap.empty()) {
                    throw TextError(TextErrorCode::ConfigInvalid,
                                    "task 'punctuation' 15-way compound head takes no labelMap");
                }
            } else {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "task 'punctuation' labels must be the frozen "
                                "none/comma/period/question/exclamation or the 15 compound tags");
            }
            break;
        }
        case TaskKind::Rewrite: {
            if (c.hasScoreMode) {
                throw TextError(TextErrorCode::ConfigInvalid, "scoreMode belongs to task 'rerank' only");
            }
            if (c.vocabSize == 0) {
                throw TextError(TextErrorCode::ConfigInvalid, "task 'rewrite' needs vocabSize");
            }
            if (c.maxNewTokens == 0) {
                throw TextError(TextErrorCode::ConfigInvalid, "task 'rewrite' needs maxNewTokens >= 1");
            }
            if (!c.hasSpecialTokens) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "task 'rewrite' needs specialTokens.decoderStart/eos/pad");
            }
            if (c.encoderHiddenOutput.empty() || c.decoderLogitsOutput.empty()) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "task 'rewrite' needs outputs.encoderHidden and outputs.decoderLogits");
            }
            const auto idInRange = [&](int32_t id, const char *name) {
                if (id < 0) {
                    throw TextError(TextErrorCode::ConfigInvalid,
                                    std::string("specialTokens.") + name + " must be non-negative");
                }
                if (static_cast<size_t>(id) >= c.vocabSize) {
                    throw TextError(TextErrorCode::ConfigInvalid,
                                    std::string("specialTokens.") + name +
                                        " must fall inside the declared vocabulary");
                }
            };
            idInRange(c.decoderStart, "decoderStart");
            idInRange(c.eos, "eos");
            idInRange(c.pad, "pad");
            if (c.decoderStart == c.eos) {
                throw TextError(TextErrorCode::ConfigInvalid,
                                "decoderStart and eos cannot be the same id");
            }
            break;
        }
    }
}

}  // namespace

BackendContract parseBackendContract(zval *config, TaskKind task) {
    BackendContract c;
    c.task = task;

    c.inputIds = enumString(config, "inputs", "inputIds");
    c.attentionMask = enumString(config, "inputs", "attentionMask");
    c.typeIds = enumString(config, "inputs", "typeIds");

    static const std::unordered_map<std::string, TypeIdsMode> typeIdsMap = {
        {"none", TypeIdsMode::None}, {"zeros", TypeIdsMode::Zeros}, {"auto", TypeIdsMode::Auto},
    };
    const std::string typeIdsModeRaw = enumString(config, "inputs", "typeIdsMode");
    if (!typeIdsModeRaw.empty()) {
        c.typeIdsMode = parseEnum(typeIdsModeRaw, typeIdsMap, "typeIdsMode", TypeIdsMode::None);
    } else if (c.typeIds.empty()) {
        c.typeIdsMode = TypeIdsMode::None;
    } else {
        c.typeIdsMode = TypeIdsMode::Auto;
    }
    if (c.typeIdsMode != TypeIdsMode::None && c.typeIds.empty()) {
        throw TextError(TextErrorCode::ConfigInvalid,
                        "typeIds '" + std::string(c.typeIdsMode == TypeIdsMode::Zeros ? "zeros" : "auto") +
                            "' requires inputs.typeIds and a model that declares it");
    }

    c.tokenEmbeddings = enumString(config, "outputs", "tokenEmbeddings");
    c.pooledEmbedding = enumString(config, "outputs", "pooledEmbedding");
    c.logits = enumString(config, "outputs", "logits");
    const std::string outputName = enumString(config, "outputs", "outputName");
    c.headOutput = !outputName.empty() ? outputName : c.logits;

    static const std::unordered_map<std::string, Pooling> poolingMap = {
        {"cls", Pooling::Cls}, {"mean", Pooling::Mean},
        {"max", Pooling::Max}, {"none", Pooling::None},
    };
    static const std::unordered_map<std::string, Activation> activationMap = {
        {"none", Activation::None}, {"softmax", Activation::Softmax},
        {"sigmoid", Activation::Sigmoid},
    };
    static const std::unordered_map<std::string, ScoreMode> scoreMap = {
        {"logit", ScoreMode::Logit}, {"sigmoid", ScoreMode::Sigmoid},
        {"softmax1", ScoreMode::Softmax1},
    };
    static const std::unordered_map<std::string, NerScheme> schemeMap = {
        {"bio", NerScheme::Bio}, {"bioes", NerScheme::Bioes},
    };
    static const std::unordered_map<std::string, PosScheme> tagsetMap = {
        {"ud", PosScheme::Ud}, {"penn", PosScheme::Penn},
    };
    static const std::unordered_map<std::string, NerAggregation> aggMap = {
        {"simple", NerAggregation::Simple}, {"first", NerAggregation::First},
        {"max", NerAggregation::Max},
    };
    static const std::unordered_map<std::string, MatchDirection> directionMap = {
        {"both", MatchDirection::Both}, {"forward", MatchDirection::Forward},
    };

    c.pooling = parseEnum(asString(config, "pooling") ? asString(config, "pooling") : "",
                          poolingMap, "pooling", Pooling::None);
    c.normalize = asBool(config, "normalize", true);
    c.activation = parseEnum(asString(config, "activation") ? asString(config, "activation") : "",
                             activationMap, "activation", Activation::Softmax);
    c.hasScoreMode = hasKey(config, "scoreMode");
    c.scoreMode = parseEnum(asString(config, "scoreMode") ? asString(config, "scoreMode") : "",
                            scoreMap, "scoreMode", ScoreMode::Logit);
    c.labelScheme = parseEnum(asString(config, "labelScheme") ? asString(config, "labelScheme") : "",
                              schemeMap, "labelScheme", NerScheme::Bio);
    c.tagset = parseEnum(asString(config, "tagset") ? asString(config, "tagset") : "",
                         tagsetMap, "tagset", PosScheme::Ud);
    c.aggregation = parseEnum(asString(config, "aggregation") ? asString(config, "aggregation") : "",
                              aggMap, "aggregation", NerAggregation::Simple);
    c.positiveClass = asInt32(config, "positiveClass", -1);
    c.matchDirection = parseEnum(asString(config, "matchDirection") ? asString(config, "matchDirection") : "",
                                 directionMap, "matchDirection", MatchDirection::Both);

    c.id2label = asLabelList(config, "id2label");
    if (c.task != TaskKind::Parse && c.id2label.empty()) {
        c.id2label = asLabelList(config, "labels");
    }
    c.id2deprel = labelListSection(config, "labels", "deprel");
    c.id2upos = labelListSection(config, "labels", "upos");
    c.punctLabelMap = asIntList(config, "labelMap");
    c.maxBatchSize = asSize(config, "maxBatchSize", 1);
    c.maxSequenceLength = asSize(config, "maxSequenceLength", 0);
    c.maxTokens = asSize(config, "maxTokens", 0);

    // Rewriter: seq2seq catalog fields.  The special-token ids are validated
    // against the declared vocabulary in the Rewrite task cross-check below.
    if (zval *special = zend_hash_str_find(Z_ARRVAL_P(config), "specialTokens",
                                           sizeof("specialTokens") - 1);
        special != nullptr && Z_TYPE_P(special) == IS_ARRAY) {
        c.hasSpecialTokens = true;
        c.decoderStart = asInt32(special, "decoderStart", 0);
        c.eos = asInt32(special, "eos", 0);
        c.pad = asInt32(special, "pad", 0);
    }
    c.vocabSize = asSize(config, "vocabSize", 0);
    c.maxNewTokens = asSize(config, "maxNewTokens", 1);
    if (const char *prefix = asString(config, "promptPrefix"); prefix != nullptr) {
        c.promptPrefix = prefix;
    }
    c.memoryBudgetBytes = asSize(config, "memoryBudgetBytes", 0);

    c.encoderHiddenOutput = enumString(config, "outputs", "encoderHidden");
    if (c.encoderHiddenOutput.empty()) c.encoderHiddenOutput = "encoder_hidden_states";
    c.decoderLogitsOutput = enumString(config, "outputs", "decoderLogits");
    if (c.decoderLogitsOutput.empty()) c.decoderLogitsOutput = "logits";

    c.arcOutput = enumString(config, "outputs", "arc");
    if (c.arcOutput.empty()) c.arcOutput = "s_arc";
    c.relOutput = enumString(config, "outputs", "rel");
    if (c.relOutput.empty()) c.relOutput = "s_rel";
    c.posOutput = enumString(config, "outputs", "pos");
    if (c.posOutput.empty()) c.posOutput = "s_pos";

    c.prefixDefault = enumString(config, "prefix", "common");
    c.prefixQuery = enumString(config, "prefix", "query");
    c.prefixPassage = enumString(config, "prefix", "passage");

    zval *pad = zend_hash_str_find(Z_ARRVAL_P(config), "padding", sizeof("padding") - 1);
    if (pad != nullptr && Z_TYPE_P(pad) == IS_ARRAY) {
        zval *pid = zend_hash_str_find(Z_ARRVAL_P(pad), "tokenId", sizeof("tokenId") - 1);
        if (pid != nullptr && !Z_ISUNDEF_P(pid)) {
            if (Z_TYPE_P(pid) != IS_LONG) {
                throw TextError(TextErrorCode::ConfigInvalid, "padding.tokenId must be a non-negative integer");
            }
            long padValue = Z_LVAL_P(pid);
            if (padValue < 0) {
                throw TextError(TextErrorCode::ConfigInvalid, "padding.tokenId must be a non-negative integer");
            }
            if (padValue > INT32_MAX) {
                throw TextError(TextErrorCode::ConfigInvalid, "padding.tokenId exceeds the 32-bit integer range");
            }
            c.hasPadToken = true;
            c.padTokenId = static_cast<int32_t>(padValue);
        }
    }

    const char *dtype = asString(config, "inputDtype");
    if (dtype != nullptr) {
        if (std::strcmp(dtype, "int32") == 0) {
            c.inputIdsDtype = PHP_ORT_TENSOR_INT32;
            c.maskDtype = PHP_ORT_TENSOR_INT32;
            c.typeIdsDtype = PHP_ORT_TENSOR_INT32;
        } else if (std::strcmp(dtype, "int64") == 0) {
            c.inputIdsDtype = PHP_ORT_TENSOR_INT64;
            c.maskDtype = PHP_ORT_TENSOR_INT64;
            c.typeIdsDtype = PHP_ORT_TENSOR_INT64;
        } else {
            throw TextError(TextErrorCode::ConfigInvalid,
                            "inputDtype must be 'int32' or 'int64'");
        }
    }

    validateTaskContract(c);
    return c;
}

namespace {

// Token inputs are integer tensors; accept either int32 or int64 layout.
int32_t resolveIntTokenDtype(int32_t dtype) {
    if (dtype == PHP_ORT_TENSOR_INT32 || dtype == PHP_ORT_TENSOR_INT64) return dtype;
    return -1;
}

// Load-time head-output validation against the session metadata: existence,
// rank, float32 dtype and the task's class-axis shape.  A missing head output
// or a dtype/shape mismatch is rejected here, not deferred to the first
// inference.  Undeclared extra outputs (hidden states, auxiliary logits) are
// left untouched.
void validateContractOutputs(BackendContract &c, zval *sessionZ) {
    std::string err;
    const size_t outCount = sessionOutputCount(sessionZ, err);
    if (outCount == 0) {
        throw TextError(TextErrorCode::ModelContractMismatch,
                        "session output metadata unavailable: " +
                        (err.empty() ? "model declares no outputs" : err));
    }

    std::vector<CoreOutputInfo> outs;
    std::unordered_map<std::string, size_t> byName;
    for (size_t i = 0; i < outCount; ++i) {
        CoreOutputInfo o = sessionOutputInfo(sessionZ, i);
        if (!o.valid) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "session output metadata unavailable: " + o.error);
        }
        byName[o.name] = i;
        outs.push_back(std::move(o));
    }

    auto findOut = [&](const std::string &name) -> int {
        auto it = byName.find(name);
        return it == byName.end() ? -1 : static_cast<int>(it->second);
    };

    auto requireFloat = [&](const CoreOutputInfo &o, const char *what) {
        if (o.dtype != PHP_ORT_TENSOR_FLOAT) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            std::string(what) + " output dtype must be float32");
        }
    };

    auto requireRank = [&](const CoreOutputInfo &o, size_t rank, const char *what) {
        if (o.shape.size() != rank) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            std::string(what) + " output is not rank " + std::to_string(rank));
        }
    };

    switch (c.task) {
        case TaskKind::Embedding: {
            if (!c.tokenEmbeddings.empty()) {
                int idx = findOut(c.tokenEmbeddings);
                if (idx < 0) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "model has no output '" + c.tokenEmbeddings + "'");
                }
                const CoreOutputInfo &o = outs[idx];
                requireFloat(o, "token embeddings");
                requireRank(o, 3, "token embeddings");
                if (o.shape[2] <= 0) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "token embeddings hidden dimension is not positive");
                }
            } else {
                int idx = findOut(c.pooledEmbedding);
                if (idx < 0) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "model has no output '" + c.pooledEmbedding + "'");
                }
                const CoreOutputInfo &o = outs[idx];
                requireFloat(o, "pooled embedding");
                requireRank(o, 2, "pooled embedding");
                if (o.shape[1] <= 0) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "pooled embedding hidden dimension is not positive");
                }
            }
            break;
        }
        case TaskKind::Ner:
        case TaskKind::Pos: {
            int idx = findOut(c.headOutput);
            if (idx < 0) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "model has no output '" + c.headOutput + "'");
            }
            const CoreOutputInfo &o = outs[idx];
            requireFloat(o, "token logits");
            requireRank(o, 3, "token logits");
            const int64_t classes = o.shape[2];
            if (classes > 0 && !c.id2label.empty() &&
                c.id2label.size() != static_cast<size_t>(classes)) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "id2label length does not match the model's class count");
            }
            break;
        }
        case TaskKind::Punctuation: {
            int idx = findOut(c.headOutput);
            if (idx < 0) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "model has no output '" + c.headOutput + "'");
            }
            const CoreOutputInfo &o = outs[idx];
            requireFloat(o, "punctuation logits");
            requireRank(o, 3, "punctuation logits");
            const int64_t classes = o.shape[2];
            if (classes > 0 && !c.id2label.empty() &&
                c.id2label.size() != static_cast<size_t>(classes)) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "punctuation id2label length does not match the model's class count");
            }
            break;
        }
        case TaskKind::Parse: {
            int arcIdx = findOut(c.arcOutput);
            if (arcIdx < 0) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "model has no output '" + c.arcOutput + "'");
            }
            const CoreOutputInfo &arc = outs[arcIdx];
            requireFloat(arc, "arc scores");
            requireRank(arc, 3, "arc scores");

            int relIdx = findOut(c.relOutput);
            if (relIdx < 0) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "model has no output '" + c.relOutput + "'");
            }
            const CoreOutputInfo &rel = outs[relIdx];
            requireFloat(rel, "relation scores");
            requireRank(rel, 4, "relation scores");
            if (rel.shape[3] > 0 && static_cast<size_t>(rel.shape[3]) != c.id2deprel.size()) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "s_rel class count does not match the deprel labels");
            }
            // Static sentence axes must agree across heads; dynamic axes (0) are skipped.
            for (size_t axis = 1; axis <= 2; ++axis) {
                if (arc.shape[axis] > 0 && rel.shape[axis] > 0 &&
                    arc.shape[axis] != rel.shape[axis]) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "s_arc and s_rel sentence axes do not match");
                }
            }

            int posIdx = findOut(c.posOutput);
            if (posIdx >= 0) {
                const CoreOutputInfo &pos = outs[posIdx];
                requireFloat(pos, "upos scores");
                requireRank(pos, 3, "upos scores");
                if (pos.shape[2] > 0 && !c.id2upos.empty() &&
                    static_cast<size_t>(pos.shape[2]) != c.id2upos.size()) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "s_pos class count does not match the upos labels");
                }
                if (arc.shape[1] > 0 && pos.shape[1] > 0 && arc.shape[1] != pos.shape[1]) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "s_arc and s_pos sentence axes do not match");
                }
            }
            break;
        }
        case TaskKind::Classifier:
        case TaskKind::Grammar:
        case TaskKind::Reranker:
        case TaskKind::Nli: {
            int idx = findOut(c.headOutput);
            if (idx < 0) {
                throw TextError(TextErrorCode::ModelContractMismatch,
                                "model has no output '" + c.headOutput + "'");
            }
            const CoreOutputInfo &o = outs[idx];
            requireFloat(o, "head logits");
            requireRank(o, 2, "head logits");
            const int64_t classes = o.shape[1];

            if (c.task == TaskKind::Reranker) {
                if (classes > 0) {
                    if (classes != 1 && classes != 2) {
                        throw TextError(TextErrorCode::ModelContractMismatch,
                                        "rerank head must have 1 or 2 classes");
                    }
                    if (classes == 1 && c.scoreMode == ScoreMode::Softmax1) {
                        throw TextError(TextErrorCode::ModelContractMismatch,
                                        "scoreMode 'softmax1' needs a 2-class head");
                    }
                    if (classes == 2 && c.scoreMode != ScoreMode::Softmax1) {
                        throw TextError(TextErrorCode::ModelContractMismatch,
                                        "a 2-class rerank head must use scoreMode 'softmax1'");
                    }
                }
                if (c.scoreMode == ScoreMode::Softmax1) {
                    const int32_t pos = c.positiveClass < 0 ? 1 : c.positiveClass;
                    if (classes > 0 && (pos < 0 || pos >= classes)) {
                        throw TextError(TextErrorCode::ModelContractMismatch,
                                        "positiveClass is outside the rerank class range");
                    }
                    c.positiveClass = pos;
                }
            } else if (c.task == TaskKind::Nli) {
                if (classes > 0 && classes != 3) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "NLI head must have 3 columns");
                }
            } else if (c.task == TaskKind::Classifier || c.task == TaskKind::Grammar) {
                if (classes > 0 && classes == 1 && c.activation != Activation::Sigmoid) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "a single-class head must use activation 'sigmoid'");
                }
                if (classes > 0 && !c.id2label.empty() &&
                    c.id2label.size() != static_cast<size_t>(classes)) {
                    throw TextError(TextErrorCode::ModelContractMismatch,
                                    "id2label length does not match the model's class count");
                }
            }
            break;
        }
    }
}

}  // namespace

void resolveContractInputs(BackendContract &contract, zval *sessionZ) {
    if (sessionZ == nullptr) {
        throw TextError(TextErrorCode::ModelContractMismatch,
                        "session input metadata unavailable: no session");
    }

    std::string error;
    const size_t count = sessionInputCount(sessionZ, error);
    if (count == 0) {
        // A Session that cannot be resolved or whose input metadata cannot be
        // read must fail the load; do not fall back to default dtypes and defer
        // the failure to inference time.
        throw TextError(TextErrorCode::ModelContractMismatch,
                        "session input metadata unavailable: " +
                        (error.empty() ? "model declares no inputs" : error));
    }

    std::vector<CoreInputInfo> infos;
    infos.reserve(count);
    std::unordered_map<std::string, size_t> byName;
    for (size_t i = 0; i < count; ++i) {
        CoreInputInfo info = sessionInputInfo(sessionZ, i);
        if (!info.valid) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "session input metadata unavailable: " + info.error);
        }
        byName[info.name] = i;
        infos.push_back(std::move(info));
    }
    contract.inputShapes.clear();
    for (const auto &info : infos) contract.inputShapes.push_back(info.shape);

    auto find = [&](const std::string &name) -> int {
        auto it = byName.find(name);
        return it == byName.end() ? -1 : static_cast<int>(it->second);
    };

    contract.inputIdsIndex = find(contract.inputIds);
    if (contract.inputIdsIndex < 0) {
        throw TextError(TextErrorCode::ModelContractMismatch,
                        "model has no input '" + contract.inputIds + "'");
    }
    contract.maskIndex = contract.attentionMask.empty() ? -1 : find(contract.attentionMask);
    if (!contract.attentionMask.empty() && contract.maskIndex < 0) {
        throw TextError(TextErrorCode::ModelContractMismatch,
                        "model has no input '" + contract.attentionMask + "'");
    }
    contract.typeIdsIndex = contract.typeIds.empty() ? -1 : find(contract.typeIds);
    if (!contract.typeIds.empty() && contract.typeIdsIndex < 0) {
        throw TextError(TextErrorCode::ModelContractMismatch,
                        "model has no input '" + contract.typeIds + "'");
    }

    std::set<int> occupied;
    auto occupy = [&](int idx, const std::string &what) {
        if (idx < 0) return;
        if (!occupied.insert(idx).second) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "configured inputs map to the same slot (" + what + ")");
        }
    };
    occupy(contract.inputIdsIndex, "inputIds");
    occupy(contract.maskIndex, "attentionMask");
    occupy(contract.typeIdsIndex, "typeIds");

    for (size_t i = 0; i < infos.size(); ++i) {
        if (occupied.find(static_cast<int>(i)) == occupied.end()) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "model input '" + infos[i].name + "' is not covered by the config");
        }
    }

    int32_t idsDtype = resolveIntTokenDtype(infos[contract.inputIdsIndex].dtype);
    if (idsDtype < 0) {
        throw TextError(TextErrorCode::ModelContractMismatch,
                        "input '" + contract.inputIds + "' dtype must be int32/int64");
    }
    if (contract.task == TaskKind::Parse) {
        const auto &shape = infos[contract.inputIdsIndex].shape;
        if (shape.size() != 3) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "subwords input must be rank 3");
        }
        if (shape[2] >= 0 && static_cast<size_t>(shape[2]) != kSubwordsPerWord) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "subwords must hold exactly " + std::to_string(kSubwordsPerWord) +
                                " slots per word");
        }
        if (idsDtype != PHP_ORT_TENSOR_INT64) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "subwords input must be int64");
        }
    }
    contract.inputIdsDtype = idsDtype;
    if (contract.maskIndex >= 0) {
        int32_t maskDtype = resolveIntTokenDtype(infos[contract.maskIndex].dtype);
        if (maskDtype < 0) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "input '" + contract.attentionMask + "' dtype must be int32/int64");
        }
        contract.maskDtype = maskDtype;
    }
    if (contract.typeIdsIndex >= 0) {
        int32_t typeDtype = resolveIntTokenDtype(infos[contract.typeIdsIndex].dtype);
        if (typeDtype < 0) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "input '" + contract.typeIds + "' dtype must be int32/int64");
        }
        contract.typeIdsDtype = typeDtype;
    }
    if (contract.maxSequenceLength != 0) {
        const auto &idsShape = infos[contract.inputIdsIndex].shape;
        if (idsShape.size() >= 2 && idsShape[1] > 0 &&
            static_cast<int64_t>(contract.maxSequenceLength) > idsShape[1]) {
            throw TextError(TextErrorCode::ModelContractMismatch,
                            "maxSequenceLength exceeds the model's static sequence dimension");
        }
    }
    validateContractOutputs(contract, sessionZ);
    contract.inputCount = count;
}

}  // namespace ortt
