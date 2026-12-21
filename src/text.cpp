#include "php_ort_text.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

extern "C" {
#include "php.h"
#include "zend_exceptions.h"
#include "ext/spl/spl_exceptions.h"
#include "ext/standard/info.h"
}

#include "core_bridge.h"
#include "id_batch.h"
#include "model/backend_contract.h"
#include "model/model_runner.h"
#include "text_error.h"
#include "zval_parse.h"

#include "rule/graph_rank.h"
#include "rule/text_rank_engine.h"
#include "rule/sentence_segmenter.h"
#include "rule/keyword_extractor.h"

namespace {

zend_class_entry *text_exception_ce = nullptr;

zend_class_entry *encoder_ce = nullptr;
zend_class_entry *classifier_ce = nullptr;
zend_class_entry *ner_ce = nullptr;
zend_class_entry *pos_ce = nullptr;
zend_class_entry *reranker_ce = nullptr;
zend_class_entry *grammar_ce = nullptr;
zend_class_entry *matcher_ce = nullptr;
zend_class_entry *segmenter_ce = nullptr;
zend_class_entry *keyword_ce = nullptr;
zend_class_entry *summarizer_ce = nullptr;

zend_object_handlers model_handlers;
zend_object_handlers rule_handlers;

zend_class_entry *registerClassWithFlags(
    zend_class_entry *ce, zend_class_entry *parent, uint32_t flags) {
#if PHP_VERSION_ID >= 80400
    return zend_register_internal_class_with_flags(ce, parent, flags);
#else
    zend_class_entry *registered = zend_register_internal_class_ex(ce, parent);
    if (registered != nullptr) registered->ce_flags |= flags;
    return registered;
#endif
}

static void throwTextError(const ortt::TextError &e) {
    zend_throw_exception(text_exception_ce, e.what(), 0);
}

/* C++ -> PHP Zend boundary: rethrow the active exception and map it onto the
 * PHP exception so no bad_alloc / std::exception crosses a method or callback.
 * Call only from a catch(...) handler. */
static void convertCppException() {
    try {
        throw;
    } catch (const ortt::TextError &e) {
        throwTextError(e);
    } catch (const std::bad_alloc &) {
        zend_throw_error(nullptr, "out of memory");
    } catch (const std::exception &e) {
        zend_throw_exception(text_exception_ce, e.what(), 0);
    } catch (...) {
        zend_throw_exception(text_exception_ce, "unknown internal error", 0);
    }
}

ortt::zend::ModelObject *modelObjectFromZendObject(zend_object *object) {
    return reinterpret_cast<ortt::zend::ModelObject *>(
        reinterpret_cast<char *>(object) -
        offsetof(ortt::zend::ModelObject, std));
}

ortt::zend::RuleObject *ruleObjectFromZendObject(zend_object *object) {
    return reinterpret_cast<ortt::zend::RuleObject *>(
        reinterpret_cast<char *>(object) -
        offsetof(ortt::zend::RuleObject, std));
}

zend_object *modelCreateObject(zend_class_entry *ce) {
    auto *object = reinterpret_cast<ortt::zend::ModelObject *>(
        zend_object_alloc(sizeof(ortt::zend::ModelObject), ce));
    object->backend = nullptr;
    zend_object_std_init(&object->std, ce);
    object->std.handlers = &model_handlers;
    object_properties_init(&object->std, ce);
    return &object->std;
}

void modelFreeObject(zend_object *object) {
    auto *self = modelObjectFromZendObject(object);
    delete self->backend;
    self->backend = nullptr;
    zend_object_std_dtor(&self->std);
}

zend_object *modelCloneObject(zend_object *object) {
    auto *source = modelObjectFromZendObject(object);
    zend_object *clone = modelCreateObject(object->ce);
    auto *target = modelObjectFromZendObject(clone);
    if (source->backend != nullptr) {
        try {
            // A loaded model owns a core Session reference; cloning the state
            // shell does not duplicate the session handle.
            target->backend = new ortt::ModelBackend();
            target->backend->setTask(source->backend->task());
        } catch (...) {
            delete target->backend;
            target->backend = nullptr;
            convertCppException();
        }
    }
    if (EG(exception) == nullptr) zend_objects_clone_members(clone, object);
    return clone;
}

zend_object *ruleCreateObject(zend_class_entry *ce) {
    auto *object = reinterpret_cast<ortt::zend::RuleObject *>(
        zend_object_alloc(sizeof(ortt::zend::RuleObject), ce));
    object->backend = nullptr;
    zend_object_std_init(&object->std, ce);
    object->std.handlers = &rule_handlers;
    object_properties_init(&object->std, ce);
    return &object->std;
}

void ruleFreeObject(zend_object *object) {
    auto *self = ruleObjectFromZendObject(object);
    delete self->backend;
    self->backend = nullptr;
    zend_object_std_dtor(&self->std);
}

zend_object *ruleCloneObject(zend_object *object) {
    auto *source = ruleObjectFromZendObject(object);
    zend_object *clone = ruleCreateObject(object->ce);
    auto *target = ruleObjectFromZendObject(clone);
    if (source->backend != nullptr) {
        try {
            target->backend = new ortt::ModelBackend();
            target->backend->setTask(source->backend->task());
        } catch (...) {
            delete target->backend;
            target->backend = nullptr;
            convertCppException();
        }
    }
    if (EG(exception) == nullptr) zend_objects_clone_members(clone, object);
    return clone;
}

/* Parse a *Ids() batch zval into a validated IdBatch.  `requireWordLevel`
 * mirrors the NER/POS contract: wordIds/offsets/texts are mandatory and
 * rejected when missing or malformed. */
ortt::IdBatch parseBatch(zval *batch, bool requireWordLevel) {
    if (Z_TYPE_P(batch) != IS_ARRAY) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "batch must be an object/array of fields");
    }
    HashTable *ht = Z_ARRVAL_P(batch);

    zval *ids = zend_hash_str_find(ht, "ids", sizeof("ids") - 1);
    if (ids == nullptr) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "ids is required");
    }
    auto idsRows = ortt::parseInt64Matrix(ids, "ids");

    zval *mask = zend_hash_str_find(ht, "attentionMask", sizeof("attentionMask") - 1);
    const bool hasMask = mask != nullptr && !Z_ISUNDEF_P(mask);
    auto maskRows = hasMask ? ortt::parseInt64Matrix(mask, "attentionMask")
                            : std::vector<std::vector<int64_t>>{};

    zval *typeIds = zend_hash_str_find(ht, "typeIds", sizeof("typeIds") - 1);
    const bool hasTypeIds = typeIds != nullptr && !Z_ISUNDEF_P(typeIds);
    auto typeRows = hasTypeIds ? ortt::parseInt64Matrix(typeIds, "typeIds")
                               : std::vector<std::vector<int64_t>>{};

    zval *wordIds = zend_hash_str_find(ht, "wordIds", sizeof("wordIds") - 1);
    const bool hasWordIds = wordIds != nullptr && !Z_ISUNDEF_P(wordIds);
    if (requireWordLevel && !hasWordIds) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "wordIds is required for this task");
    }
    auto wordRows = hasWordIds ? ortt::parseInt64Matrix(wordIds, "wordIds")
                               : std::vector<std::vector<int64_t>>{};

    zval *texts = zend_hash_str_find(ht, "texts", sizeof("texts") - 1);
    const bool hasTexts = texts != nullptr && !Z_ISUNDEF_P(texts);
    if (requireWordLevel && !hasTexts) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "texts is required for this task");
    }
    std::vector<std::string> textList;
    if (hasTexts) textList = ortt::parseStringList(texts, "texts");

    ortt::IdBatch batchOut;
    ortt::validateIds(idsRows, batchOut);
    ortt::validateMask(maskRows, batchOut, hasMask);
    ortt::validateTypeIds(typeRows, batchOut, hasTypeIds);
    ortt::validateWordIds(wordRows, batchOut, hasWordIds);
    batchOut.texts = std::move(textList);
    batchOut.hasTexts = hasTexts;

    zval *offsets = zend_hash_str_find(ht, "offsets", sizeof("offsets") - 1);
    const bool hasOffsets = offsets != nullptr && !Z_ISUNDEF_P(offsets);
    if (requireWordLevel && !hasOffsets) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "offsets is required for this task");
    }
    auto offsetRows = hasOffsets ? ortt::parseOffsetMatrix(offsets)
                                 : std::vector<std::vector<ortt::Utf16Span>>{};
    ortt::validateOffsets(offsetRows, batchOut, hasOffsets);

    return batchOut;
}

}  // namespace

/* ---------------------------------------------------------------------------
 * Model backend lifecycle (shared by the seven model objects).
 * ------------------------------------------------------------------------ */

static ortt::ModelBackend *modelBackend(zval *object, bool create) {
    auto *self = modelObjectFromZendObject(Z_OBJ_P(object));
    if (self->backend == nullptr && create) {
        self->backend = new ortt::ModelBackend();
    }
    return self->backend;
}

static ortt::ModelBackend *ruleBackend(zval *object, bool create) {
    auto *self = ruleObjectFromZendObject(Z_OBJ_P(object));
    if (self->backend == nullptr && create) {
        self->backend = new ortt::ModelBackend();
    }
    return self->backend;
}

static const char *taskName(ortt::TaskKind task) {
    switch (task) {
        case ortt::TaskKind::Embedding: return "embedding";
        case ortt::TaskKind::Classifier: return "classification";
        case ortt::TaskKind::Ner: return "ner";
        case ortt::TaskKind::Pos: return "pos";
        case ortt::TaskKind::Reranker: return "rerank";
        case ortt::TaskKind::Nli: return "nli";
        case ortt::TaskKind::Grammar: return "grammar";
    }
    return "model";
}

static zend_result modelLoad(zval *object, HashTable *config, ortt::TaskKind task) {
    ortt::ModelBackend *backend = modelBackend(object, true);
    try {
        backend->state().claimLoad();
        backend->setTask(taskName(task));

        zval *modelPath = zend_hash_str_find(config, "model", sizeof("model") - 1);
        if (modelPath == nullptr || Z_TYPE_P(modelPath) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "model identifier is required");
        }

        // Contract cross-validation first: an illegal task/field combination is
        // refused before any Session is touched.
        zval configZv;
        ZVAL_ARR(&configZv, config);
        ortt::BackendContract contract = ortt::parseBackendContract(&configZv, task);

        // The caller supplies the Session; Text never builds one. A missing or
        // unresolvable Session fails the load, so isLoaded() only reports a
        // state that can actually execute.
        zval *session = zend_hash_str_find(config, "session", sizeof("session") - 1);
        if (session == nullptr || Z_ISUNDEF_P(session)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "session is required: the caller supplies a valid core Session");
        }
        std::string sessionError;
        php_ort_session_t handle = ortt::resolveSession(session, sessionError);
        if (handle == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed,
                                  "session is not a valid core session: " +
                                  (sessionError.empty() ? "unresolvable" : sessionError));
        }
        backend->setSession(session);

        ortt::resolveContractInputs(contract, backend->sessionRef());
        backend->setContract(std::move(contract));

        backend->registry().setCore(ortt::coreApiValid()
            ? ortt::CoreDimension::Available : ortt::CoreDimension::Missing);
        backend->registry().setSessionLoaded(backend->hasSession());
        backend->registry().setAsset(ortt::AssetState::Provided,
                                     Z_STRVAL_P(modelPath));
        backend->registry().setContract(ortt::ContractDimension::Matched);
        backend->state().finishLoad();
    } catch (...) {
        backend->state().failLoad();
        convertCppException();
    }
    return SUCCESS;
}

static zend_result modelUnload(zval *object) {
    ortt::ModelBackend *backend = modelBackend(object, false);
    if (backend == nullptr) return SUCCESS;
    try {
        if (backend->state().beginUnload()) {
            backend->clearSession();
            backend->registry().setSessionLoaded(false);
            backend->registry().setAsset(ortt::AssetState::Missing);
            backend->registry().setContract(ortt::ContractDimension::Unchecked);
            backend->state().finishUnload();
        }
    } catch (...) {
        backend->state().rollbackUnload();
        convertCppException();
    }
    return SUCCESS;
}

static zend_result modelIsLoaded(zval *object, zval *returnValue) {
    ortt::ModelBackend *backend = modelBackend(object, false);
    ZVAL_BOOL(returnValue, backend != nullptr && backend->state().isLoaded());
    return SUCCESS;
}

/* ---- Generic Zend entry points reused by each model method table. ------- */

static void zendModelLoadFor(INTERNAL_FUNCTION_PARAMETERS, ortt::TaskKind task) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();
    modelLoad(getThis(), Z_ARRVAL_P(config), task);
}

#define DEFINE_MODEL_LOAD(entry, task) \
    static void entry(INTERNAL_FUNCTION_PARAMETERS) { \
        zendModelLoadFor(INTERNAL_FUNCTION_PARAM_PASSTHRU, task); \
    }

DEFINE_MODEL_LOAD(zendEncoderLoad, ortt::TaskKind::Embedding)
DEFINE_MODEL_LOAD(zendClassifierLoad, ortt::TaskKind::Classifier)
DEFINE_MODEL_LOAD(zendNerLoad, ortt::TaskKind::Ner)
DEFINE_MODEL_LOAD(zendPosLoad, ortt::TaskKind::Pos)
DEFINE_MODEL_LOAD(zendRerankerLoad, ortt::TaskKind::Reranker)
DEFINE_MODEL_LOAD(zendGrammarLoad, ortt::TaskKind::Grammar)
DEFINE_MODEL_LOAD(zendMatcherLoad, ortt::TaskKind::Nli)

static void zendModelIsLoaded(INTERNAL_FUNCTION_PARAMETERS) {
    modelIsLoaded(getThis(), return_value);
}

static void zendModelUnload(INTERNAL_FUNCTION_PARAMETERS) {
    modelUnload(getThis());
}

/* ---- Rule object lifecycle -------------------------------------------- */

static zend_result ruleLoad(zval *object, HashTable *config, std::string_view task) {
    ortt::ModelBackend *backend = ruleBackend(object, true);
    try {
        backend->state().claimLoad();
        backend->setTask(task);
        (void)config;
        backend->state().finishLoad();
    } catch (...) {
        backend->state().failLoad();
        convertCppException();
    }
    return SUCCESS;
}

static void zendRuleLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();
    ruleLoad(getThis(), Z_ARRVAL_P(config), "rule");
}

static void zendRuleIsLoaded(INTERNAL_FUNCTION_PARAMETERS) {
    ortt::ModelBackend *backend = ruleBackend(getThis(), false);
    RETURN_BOOL(backend != nullptr && backend->state().isLoaded());
}

static void zendRuleUnload(INTERNAL_FUNCTION_PARAMETERS) {
    ortt::ModelBackend *backend = ruleBackend(getThis(), false);
    if (backend == nullptr) return;
    try {
        if (backend->state().beginUnload()) backend->state().finishUnload();
    } catch (...) {
        backend->state().rollbackUnload();
        convertCppException();
    }
}

/* ---- SentenceSegmenter::segment ---------------------------------------- */

static void zendSegment(INTERNAL_FUNCTION_PARAMETERS) {
    zval *texts;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(texts)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        backend->state().admitRun();
        admitted = true;
        const auto list = ortt::parseStringList(texts, "texts");
        array_init(return_value);
        for (const std::string &text : list) {
            auto segments = ortt::segmentText(text);
            zval row;
            array_init(&row);
            for (const ortt::Segment &segment : segments) {
                zval span;
                array_init(&span);
                add_assoc_long_ex(&span, "start", 5, segment.start);
                add_assoc_long_ex(&span, "end", 3, segment.end);
                add_next_index_zval(&row, &span);
            }
            add_next_index_zval(return_value, &row);
        }
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

/* ---- KeywordExtractor::extract ------------------------------------------ */

static void zendExtractKeywords(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(text)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    ortt::KeywordOptions opt;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        if (options != nullptr) {
            zval *topK = zend_hash_str_find(Z_ARRVAL_P(options), "topK", sizeof("topK") - 1);
            if (topK != nullptr && Z_TYPE_P(topK) == IS_LONG) {
                const long v = Z_LVAL_P(topK);
                if (v < 0) throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "topK must be non-negative");
                opt.topK = static_cast<size_t>(v);
            }
        }

        backend->state().admitRun();
        admitted = true;
        auto candidates = ortt::extractKeywords(std::string(Z_STRVAL_P(text), Z_STRLEN_P(text)), opt);
        array_init(return_value);
        for (const ortt::KeywordCandidate &candidate : candidates) {
            zval row;
            array_init(&row);
            add_assoc_stringl_ex(&row, "keyword", 7, candidate.keyword.c_str(), candidate.keyword.size());
            add_assoc_double_ex(&row, "score", 5, candidate.score);
            add_assoc_long_ex(&row, "start", 5, candidate.start);
            add_assoc_long_ex(&row, "end", 3, candidate.end);
            add_assoc_long_ex(&row, "frequency", 9, candidate.frequency);
            add_next_index_zval(return_value, &row);
        }
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

/* ---- Summarizer::summarize -------------------------------------------- */

static void zendSummarize(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(text)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    ortt::TextRankOptions opt;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        if (options != nullptr) {
            zval *maxSentences = zend_hash_str_find(Z_ARRVAL_P(options), "maxSentences", sizeof("maxSentences") - 1);
            zval *maxLength = zend_hash_str_find(Z_ARRVAL_P(options), "maxLength", sizeof("maxLength") - 1);
            if (maxSentences != nullptr && Z_TYPE_P(maxSentences) == IS_LONG) {
                opt.maxSentences = static_cast<size_t>(std::max<long>(0, Z_LVAL_P(maxSentences)));
            }
            if (maxLength != nullptr && Z_TYPE_P(maxLength) == IS_LONG) {
                opt.maxLength = static_cast<size_t>(std::max<long>(0, Z_LVAL_P(maxLength)));
            }
        }

        backend->state().admitRun();
        admitted = true;
        auto sentences = ortt::rankSentences(std::string(Z_STRVAL_P(text), Z_STRLEN_P(text)), opt);
        array_init(return_value);
        zval list;
        array_init(&list);
        for (const ortt::RankedSentence &sentence : sentences) {
            zval row;
            array_init(&row);
            add_assoc_stringl_ex(&row, "text", 4, sentence.text.c_str(), sentence.text.size());
            add_assoc_double_ex(&row, "score", 5, sentence.score);
            add_assoc_long_ex(&row, "start", 5, sentence.start);
            add_assoc_long_ex(&row, "end", 3, sentence.end);
            add_next_index_zval(&list, &row);
        }
        add_assoc_zval_ex(return_value, "sentences", 9, &list);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

/* ---- Model *Ids() entry points ----------------------------------------
 * The batch is parsed and validated here (strict §6 contract), then handed to
 * the per-task runner.  Admission and release stay in this shared path so
 * every task follows the same single-flight lifecycle. */

namespace {

size_t optionTopK(HashTable *options, size_t fallback) {
    if (options == nullptr) return fallback;
    zval *v = zend_hash_str_find(options, "topK", sizeof("topK") - 1);
    if (v == nullptr || Z_ISUNDEF_P(v)) return fallback;
    if (Z_TYPE_P(v) != IS_LONG) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "topK must be an integer");
    }
    long n = Z_LVAL_P(v);
    if (n < 0) throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "topK must be non-negative");
    return static_cast<size_t>(n);
}

bool optionAll(HashTable *options) {
    if (options == nullptr) return false;
    zval *v = zend_hash_str_find(options, "all", sizeof("all") - 1);
    return v != nullptr && !Z_ISUNDEF_P(v) && Z_TYPE_P(v) == IS_TRUE;
}

ortt::NerAggregation optionAggregation(HashTable *options, ortt::NerAggregation fallback) {
    if (options == nullptr) return fallback;
    zval *v = zend_hash_str_find(options, "aggregation", sizeof("aggregation") - 1);
    if (v == nullptr || Z_ISUNDEF_P(v) || Z_TYPE_P(v) != IS_STRING) return fallback;
    const std::string raw(Z_STRVAL_P(v), Z_STRLEN_P(v));
    if (raw == "simple") return ortt::NerAggregation::Simple;
    if (raw == "first") return ortt::NerAggregation::First;
    if (raw == "max") return ortt::NerAggregation::Max;
    throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "aggregation must be simple|first|max");
}

double thresholdNumber(HashTable *ht, const char *key, const char *what) {
    zval *v = zend_hash_str_find(ht, key, std::strlen(key));
    if (v == nullptr || Z_ISUNDEF_P(v)) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput,
                              std::string("thresholds.") + what + " is required");
    }
    if (Z_TYPE_P(v) != IS_DOUBLE && Z_TYPE_P(v) != IS_LONG) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput,
                              std::string("thresholds.") + what + " must be a number");
    }
    const double n = Z_TYPE_P(v) == IS_DOUBLE ? Z_DVAL_P(v) : static_cast<double>(Z_LVAL_P(v));
    if (!std::isfinite(n)) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput,
                              std::string("thresholds.") + what + " must be finite");
    }
    return n;
}

/* Absent thresholds resolve to the built-in triple; a supplied triple must be
 * complete (per-field overrides are refused), then range/order validated. */
ortt::MatchThresholds optionMatchThresholds(HashTable *options) {
    ortt::MatchThresholds thresholds;
    if (options == nullptr) return thresholds;
    zval *v = zend_hash_str_find(options, "thresholds", sizeof("thresholds") - 1);
    if (v == nullptr || Z_ISUNDEF_P(v)) return thresholds;
    if (Z_TYPE_P(v) != IS_ARRAY) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "thresholds must be an array");
    }
    HashTable *ht = Z_ARRVAL_P(v);
    thresholds.contradiction = thresholdNumber(ht, "contradiction", "contradiction");
    thresholds.equivalent = thresholdNumber(ht, "equivalent", "equivalent");
    thresholds.partial = thresholdNumber(ht, "partial", "partial");
    std::string error;
    if (!ortt::validateMatchThresholds(thresholds, &error)) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, error);
    }
    thresholds.source = "call";
    return thresholds;
}

void fillEmbedding(zval *returnValue, const ortt::EmbeddingResult &out) {
    array_init(returnValue);
    zval vectors;
    array_init(&vectors);
    for (const auto &row : out.rows) {
        zval rowZv;
        array_init(&rowZv);
        for (float value : row) add_next_index_double(&rowZv, static_cast<double>(value));
        add_next_index_zval(&vectors, &rowZv);
    }
    add_assoc_zval_ex(returnValue, "vectors", 7, &vectors);
    add_assoc_long_ex(returnValue, "count", 5, static_cast<zend_long>(out.rows.size()));
    add_assoc_long_ex(returnValue, "dimension", 9, static_cast<zend_long>(out.dimension));
}

void fillClassify(zval *returnValue, const std::vector<ortt::ClassifyRow> &rows) {
    array_init(returnValue);
    for (const auto &row : rows) {
        zval rowZv;
        array_init(&rowZv);
        zval labels;
        array_init(&labels);
        for (const auto &label : row.labels) {
            zval item;
            array_init(&item);
            add_assoc_long_ex(&item, "id", 2, label.id);
            add_assoc_stringl_ex(&item, "label", 5, label.label.c_str(), label.label.size());
            add_assoc_double_ex(&item, "score", 5, static_cast<double>(label.score));
            add_next_index_zval(&labels, &item);
        }
        add_assoc_zval_ex(&rowZv, "labels", 6, &labels);
        add_assoc_bool_ex(&rowZv, "isProbability", 13, row.isProbability);
        add_next_index_zval(returnValue, &rowZv);
    }
}

void fillNer(zval *returnValue, const std::vector<std::vector<ortt::DecodedEntity>> &rows) {
    array_init(returnValue);
    for (const auto &row : rows) {
        zval rowZv;
        array_init(&rowZv);
        for (const auto &entity : row) {
            zval item;
            array_init(&item);
            add_assoc_stringl_ex(&item, "label", 5, entity.label.c_str(), entity.label.size());
            add_assoc_stringl_ex(&item, "text", 4, entity.text.c_str(), entity.text.size());
            add_assoc_long_ex(&item, "start", 5, entity.start);
            add_assoc_long_ex(&item, "end", 3, entity.end);
            add_assoc_double_ex(&item, "score", 5, static_cast<double>(entity.score));
            add_next_index_zval(&rowZv, &item);
        }
        add_next_index_zval(returnValue, &rowZv);
    }
}

void fillPos(zval *returnValue, const std::vector<std::vector<ortt::WordPrediction>> &rows,
             const std::string &tagset) {
    array_init(returnValue);
    for (const auto &row : rows) {
        zval rowZv;
        array_init(&rowZv);
        for (const auto &word : row) {
            zval item;
            array_init(&item);
            add_assoc_stringl_ex(&item, "text", 4, word.text.c_str(), word.text.size());
            add_assoc_long_ex(&item, "start", 5, word.start);
            add_assoc_long_ex(&item, "end", 3, word.end);
            add_assoc_stringl_ex(&item, "tag", 3, word.label.c_str(), word.label.size());
            add_assoc_stringl_ex(&item, "tagset", 6, tagset.c_str(), tagset.size());
            add_assoc_double_ex(&item, "score", 5, static_cast<double>(word.score));
            add_next_index_zval(&rowZv, &item);
        }
        add_next_index_zval(returnValue, &rowZv);
    }
}

void fillRerank(zval *returnValue, const std::vector<ortt::RankedScore> &ranked, bool isProbability) {
    array_init(returnValue);
    for (const auto &doc : ranked) {
        zval item;
        array_init(&item);
        add_assoc_long_ex(&item, "index", 5, doc.index);
        add_assoc_double_ex(&item, "score", 5, doc.score);
        add_assoc_bool_ex(&item, "isProbability", 13, isProbability);
        add_next_index_zval(returnValue, &item);
    }
}

void fillMatchResult(zval *returnValue, const ortt::MatchDecision &decision,
                     const ortt::MatchThresholds &thresholds) {
    array_init(returnValue);
    add_assoc_stringl_ex(returnValue, "label", 5, decision.label.c_str(), decision.label.size());
    add_assoc_double_ex(returnValue, "score", 5, decision.score);
    if (decision.bestIndex >= 0) {
        add_assoc_long_ex(returnValue, "bestReferenceIndex", 18, decision.bestIndex);
    }

    zval thresholdsZv;
    array_init(&thresholdsZv);
    add_assoc_double_ex(&thresholdsZv, "contradiction", 13, thresholds.contradiction);
    add_assoc_double_ex(&thresholdsZv, "equivalent", 10, thresholds.equivalent);
    add_assoc_double_ex(&thresholdsZv, "partial", 7, thresholds.partial);
    add_assoc_stringl_ex(&thresholdsZv, "source", 6, thresholds.source, std::strlen(thresholds.source));
    add_assoc_zval_ex(returnValue, "thresholds", 10, &thresholdsZv);

    zval perReference;
    array_init(&perReference);
    for (const auto &verdict : decision.perReference) {
        zval item;
        array_init(&item);
        add_assoc_long_ex(&item, "index", 5, verdict.index);
        add_assoc_double_ex(&item, "entailment", 10, verdict.entailment);
        add_assoc_double_ex(&item, "contradiction", 13, verdict.contradiction);
        add_assoc_double_ex(&item, "score", 5, verdict.score);
        add_next_index_zval(&perReference, &item);
    }
    add_assoc_zval_ex(returnValue, "perReference", 12, &perReference);
}

/* Shared admission + batch parse; `backend` is assigned before any batch
 * validation so the catch path can always release the in-flight reservation. */
void admitModelRun(zval *object, zval *batch, bool requireWordLevel,
                   ortt::IdBatch &outBatch, ortt::ModelBackend *&backend, bool &admitted) {
    backend = modelBackend(object, false);
    if (backend == nullptr) {
        throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
    }
    backend->state().admitRun();
    admitted = true;
    outBatch = parseBatch(batch, requireWordLevel);
    const auto &cap = backend->contract();
    if (cap.maxSequenceLength != 0 && outBatch.seqLength > cap.maxSequenceLength) {
        throw ortt::TextError(ortt::TextErrorCode::InputTooLong,
                              "sequence length exceeds maxSequenceLength");
    }
}

}  // namespace

static void zendEncoderEncodeIds(INTERNAL_FUNCTION_PARAMETERS) {
    zval *batch;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(batch)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        ortt::IdBatch b;
        admitModelRun(getThis(), batch, false, b, backend, admitted);
        (void)options;
        auto out = ortt::runEncoder(backend->sessionRef(), backend->contract(), b);
        fillEmbedding(return_value, out);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void zendClassifierClassifyIds(INTERNAL_FUNCTION_PARAMETERS) {
    zval *batch;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(batch)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        ortt::IdBatch b;
        admitModelRun(getThis(), batch, false, b, backend, admitted);
        HashTable *opt = options != nullptr ? Z_ARRVAL_P(options) : nullptr;
        const size_t topK = optionTopK(opt, 1);
        const bool all = optionAll(opt);
        auto rows = ortt::runClassifier(backend->sessionRef(), backend->contract(), b, topK, all);
        fillClassify(return_value, rows);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void zendNerExtractIds(INTERNAL_FUNCTION_PARAMETERS) {
    zval *batch;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(batch)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        ortt::IdBatch b;
        admitModelRun(getThis(), batch, true, b, backend, admitted);
        HashTable *opt = options != nullptr ? Z_ARRVAL_P(options) : nullptr;
        ortt::BackendContract contract = backend->contract();
        contract.aggregation = optionAggregation(opt, contract.aggregation);
        auto rows = ortt::runNer(backend->sessionRef(), contract, b);
        fillNer(return_value, rows);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void zendPosTagIds(INTERNAL_FUNCTION_PARAMETERS) {
    zval *batch;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(batch)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        ortt::IdBatch b;
        admitModelRun(getThis(), batch, true, b, backend, admitted);
        (void)options;
        auto rows = ortt::runPos(backend->sessionRef(), backend->contract(), b);
        const char *tagset = backend->contract().tagset == ortt::PosScheme::Penn ? "penn" : "ud";
        fillPos(return_value, rows, tagset);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void zendRerankerRerankIds(INTERNAL_FUNCTION_PARAMETERS) {
    zval *batch;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(batch)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        ortt::IdBatch b;
        admitModelRun(getThis(), batch, false, b, backend, admitted);
        HashTable *opt = options != nullptr ? Z_ARRVAL_P(options) : nullptr;
        const size_t topK = optionTopK(opt, SIZE_MAX);  // absent = keep all
        const bool isProbability = backend->contract().scoreMode != ortt::ScoreMode::Logit;
        auto ranked = ortt::runReranker(backend->sessionRef(), backend->contract(), b, topK);
        fillRerank(return_value, ranked, isProbability);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

/* Grammar: a classification head over already-encoded sentences; one label per
 * row. Sentence splitting and rule suggestions belong to the text entry (P1). */
static void zendGrammarCheckIds(INTERNAL_FUNCTION_PARAMETERS) {
    zval *batch;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(batch)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        ortt::IdBatch b;
        admitModelRun(getThis(), batch, false, b, backend, admitted);
        (void)options;
        auto rows = ortt::runClassifier(backend->sessionRef(), backend->contract(), b, 1, false);
        fillClassify(return_value, rows);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

/* Semantic matcher: the batch holds 2N interleaved forward/backward NLI pairs;
 * the label is decided from the NLI result and thresholds, never a model head. */
static void zendMatcherMatchIds(INTERNAL_FUNCTION_PARAMETERS) {
    zval *batch;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(batch)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        ortt::IdBatch b;
        admitModelRun(getThis(), batch, false, b, backend, admitted);
        HashTable *opt = options != nullptr ? Z_ARRVAL_P(options) : nullptr;
        const ortt::MatchThresholds thresholds = optionMatchThresholds(opt);
        const ortt::MatchDecision decision =
            ortt::runNliMatcher(backend->sessionRef(), backend->contract(), b, thresholds);
        fillMatchResult(return_value, decision, thresholds);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

/* ---- Argument info ----------------------------------------------------- */

ZEND_BEGIN_ARG_INFO_EX(arginfo_load, 0, 0, 1)
    ZEND_ARG_INFO(0, config)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_noargs, 0, 0, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_ids, 0, 0, 1)
    ZEND_ARG_INFO(0, batch)
    ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_segment, 0, 0, 1)
    ZEND_ARG_INFO(0, texts)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_text_options, 0, 0, 1)
    ZEND_ARG_INFO(0, text)
    ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

/* ---- Method tables ----------------------------------------------------- */

#define MODEL_METHODS(load_handler, ids_handler, ids_name)                \
    {"load", load_handler, arginfo_load, 0, 0},                         \
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, 0, 0},               \
    {"unload", zendModelUnload, arginfo_noargs, 0, 0},                  \
    {ids_name, ids_handler, arginfo_ids, 0, 0},                         \
    PHP_FE_END

const zend_function_entry encoder_methods[] = {
    MODEL_METHODS(zendEncoderLoad, zendEncoderEncodeIds, "encodeIds")};
const zend_function_entry classifier_methods[] = {
    MODEL_METHODS(zendClassifierLoad, zendClassifierClassifyIds, "classifyIds")};
const zend_function_entry ner_methods[] = {
    MODEL_METHODS(zendNerLoad, zendNerExtractIds, "extractEntitiesIds")};
const zend_function_entry pos_methods[] = {
    MODEL_METHODS(zendPosLoad, zendPosTagIds, "tagIds")};
const zend_function_entry reranker_methods[] = {
    {"load", zendRerankerLoad, arginfo_load, 0, 0},
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, 0, 0},
    {"unload", zendModelUnload, arginfo_noargs, 0, 0},
    {"rerankIds", zendRerankerRerankIds, arginfo_ids, 0, 0},
    PHP_FE_END
};
const zend_function_entry grammar_methods[] = {
    {"load", zendGrammarLoad, arginfo_load, 0, 0},
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, 0, 0},
    {"unload", zendModelUnload, arginfo_noargs, 0, 0},
    {"checkIds", zendGrammarCheckIds, arginfo_ids, 0, 0},
    PHP_FE_END
};
const zend_function_entry matcher_methods[] = {
    {"load", zendMatcherLoad, arginfo_load, 0, 0},
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, 0, 0},
    {"unload", zendModelUnload, arginfo_noargs, 0, 0},
    {"matchIds", zendMatcherMatchIds, arginfo_ids, 0, 0},
    PHP_FE_END
};

const zend_function_entry segmenter_methods[] = {
    {"load", zendRuleLoad, arginfo_load, 0, 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, 0, 0},
    {"unload", zendRuleUnload, arginfo_noargs, 0, 0},
    {"segment", zendSegment, arginfo_segment, 0, 0},
    PHP_FE_END
};
const zend_function_entry keyword_methods[] = {
    {"load", zendRuleLoad, arginfo_load, 0, 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, 0, 0},
    {"unload", zendRuleUnload, arginfo_noargs, 0, 0},
    {"extract", zendExtractKeywords, arginfo_text_options, 0, 0},
    PHP_FE_END
};
const zend_function_entry summarizer_methods[] = {
    {"load", zendRuleLoad, arginfo_load, 0, 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, 0, 0},
    {"unload", zendRuleUnload, arginfo_noargs, 0, 0},
    {"summarize", zendSummarize, arginfo_text_options, 0, 0},
    PHP_FE_END
};

PHP_MINIT_FUNCTION(ort_text) {
    zend_class_entry ce;

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "TextException", nullptr);
    text_exception_ce = zend_register_internal_class_ex(&ce, spl_ce_RuntimeException);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Encoder", encoder_methods);
    encoder_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Classifier", classifier_methods);
    classifier_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Ner", ner_methods);
    ner_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Pos", pos_methods);
    pos_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Reranker", reranker_methods);
    reranker_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "GrammarChecker", grammar_methods);
    grammar_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "SemanticMatcher", matcher_methods);
    matcher_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "SentenceSegmenter", segmenter_methods);
    segmenter_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "KeywordExtractor", keyword_methods);
    keyword_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Summarizer", summarizer_methods);
    summarizer_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    std::memcpy(&model_handlers, zend_get_std_object_handlers(), sizeof(model_handlers));
    model_handlers.offset = offsetof(ortt::zend::ModelObject, std);
    model_handlers.free_obj = modelFreeObject;
    model_handlers.clone_obj = modelCloneObject;
    encoder_ce->create_object = modelCreateObject;
    classifier_ce->create_object = modelCreateObject;
    ner_ce->create_object = modelCreateObject;
    pos_ce->create_object = modelCreateObject;
    reranker_ce->create_object = modelCreateObject;
    grammar_ce->create_object = modelCreateObject;
    matcher_ce->create_object = modelCreateObject;

    std::memcpy(&rule_handlers, zend_get_std_object_handlers(), sizeof(rule_handlers));
    rule_handlers.offset = offsetof(ortt::zend::RuleObject, std);
    rule_handlers.free_obj = ruleFreeObject;
    rule_handlers.clone_obj = ruleCloneObject;
    segmenter_ce->create_object = ruleCreateObject;
    keyword_ce->create_object = ruleCreateObject;
    summarizer_ce->create_object = ruleCreateObject;

    return SUCCESS;
}

PHP_RINIT_FUNCTION(ort_text) {
#if defined(ZTS) && defined(COMPILE_DL_ORT_TEXT)
    ZEND_TSRMLS_CACHE_UPDATE();
#endif
    return SUCCESS;
}

PHP_MSHUTDOWN_FUNCTION(ort_text) {
    ortt::coreResetCache();
    return SUCCESS;
}

PHP_MINFO_FUNCTION(ort_text) {
    php_info_print_table_start();
    php_info_print_table_header(2, "ort_text", "value");
    php_info_print_table_row(2, "version", PHP_ORT_TEXT_VERSION);
    php_info_print_table_end();
}

zend_module_entry ort_text_module_entry = {
    STANDARD_MODULE_HEADER,
    PHP_ORT_TEXT_EXTNAME,
    nullptr,
    PHP_MINIT(ort_text),
    PHP_MSHUTDOWN(ort_text),
    PHP_RINIT(ort_text),
    nullptr,
    PHP_MINFO(ort_text),
    PHP_ORT_TEXT_VERSION,
    STANDARD_MODULE_PROPERTIES,
};

#ifdef COMPILE_DL_ORT_TEXT
#ifdef ZTS
ZEND_TSRMLS_CACHE_DEFINE()
#endif
ZEND_GET_MODULE(ort_text)
#endif
