#include "php_ort_text.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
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
#include "model/engine_numeric.h"
#include "model/pair_budget.h"
#include "capability_report.h"
#include "text_error.h"
#include "zval_parse.h"

#include "rule/graph_rank.h"
#include "rule/text_rank_engine.h"
#include "rule/sentence_segmenter.h"
#include "rule/keyword_extractor.h"
#include "rule/completer.h"
#include "rule/readability.h"
#include "rule/lemmatizer.h"
#include "tokenizer/tokenizer_adapter.hpp"
#include "engine/fasttext_lid_adapter.hpp"
#include "engine/jieba_adapter.hpp"
#include "engine/hunspell_adapter.hpp"
#include "spell/cjk_spell_engine.hpp"
#include "morph/morph_engine.h"
#include "morph/ud_features.h"
#include "morph/en_rules.h"
#include "base/asset_path.h"
#include "base/sha256.h"
#include "base/utf8_offset.h"
#include "base/grapheme.h"
#include "base/sentence_spans.h"
#include "base/word_splitter.h"
#include "base/sentence_break.h"
#include "dependency/dependency_types.h"
#include "rewrite/rewrite_profile.h"
#include "rewrite/rewrite_engine.h"

namespace {

namespace morph = ortt::morph;

void validateReferences(const std::vector<std::string> &references);

ortt::PairTruncationPolicy matchPolicyFromConfig(HashTable *ht);

struct TokenizerState {
    std::unique_ptr<ortt::TokenizerAdapter> adapter;
    std::string digest;  // SHA-256 of the tokenizer.json bytes, lowercase hex
};

static std::shared_ptr<TokenizerState> tokenizerState(ortt::ModelBackend *backend) {
    auto engine = backend->engine();
    if (!engine) return nullptr;
    return std::static_pointer_cast<TokenizerState>(engine);
}

zend_class_entry *text_exception_ce = nullptr;

zend_class_entry *encoder_ce = nullptr;
zend_class_entry *classifier_ce = nullptr;
zend_class_entry *ner_ce = nullptr;
zend_class_entry *pos_ce = nullptr;
zend_class_entry *reranker_ce = nullptr;
zend_class_entry *grammar_ce = nullptr;
zend_class_entry *parser_ce = nullptr;
zend_class_entry *punctuator_ce = nullptr;
zend_class_entry *rewriter_ce = nullptr;
zend_class_entry *matcher_ce = nullptr;
zend_class_entry *segmenter_ce = nullptr;
zend_class_entry *keyword_ce = nullptr;
zend_class_entry *summarizer_ce = nullptr;
zend_class_entry *completer_ce = nullptr;
zend_class_entry *readability_ce = nullptr;
zend_class_entry *lemmatizer_ce = nullptr;
zend_class_entry *inflector_ce = nullptr;
zend_class_entry *tokenizer_ce = nullptr;
zend_class_entry *spell_ce = nullptr;
zend_class_entry *lid_ce = nullptr;
zend_class_entry *cjk_ce = nullptr;
zend_class_entry *cjk_spell_ce = nullptr;
zend_class_entry *onnxtext_ce = nullptr;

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
    ortt::validateTexts(batchOut);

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

// Compare the recorded lowercase-hex digest against an optional caller-supplied
// expectedDigest; a mismatch refuses the load as an asset integrity failure.
// An absent/empty expectation leaves the asset unchecked.
static void checkExpectedDigest(const std::string &actualHex,
                                const zval *expected,
                                const char *what) {
    if (expected == nullptr || Z_ISUNDEF_P(expected) || Z_TYPE_P(expected) == IS_NULL) return;
    if (Z_TYPE_P(expected) != IS_STRING) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                              "expectedDigest must be a string");
    }
    std::string want(Z_STRVAL_P(expected), Z_STRLEN_P(expected));
    for (char &c : want) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (want.empty()) return;
    if (want != actualHex) {
        throw ortt::TextError(ortt::TextErrorCode::AssetIntegrityMismatch,
                              std::string(what) + " digest does not match the expected asset");
    }
}

// True when an `expectedDigest` key is present and not an explicit null; an
// absent/undef/null expectation means "do not verify". Used to refuse digest
// expectations on loaders that never read a byte here.
static bool digestPresent(HashTable *config) {
    zval *v = zend_hash_str_find(config, "expectedDigest", sizeof("expectedDigest") - 1);
    return v != nullptr && !Z_ISUNDEF_P(v) && Z_TYPE_P(v) != IS_NULL;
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
        case ortt::TaskKind::Parse: return "parse";
        case ortt::TaskKind::Punctuation: return "punctuation";
        case ortt::TaskKind::Rewrite: return "rewrite";
    }
    return "model";
}

static zend_result modelLoad(zval *object, HashTable *config, ortt::TaskKind task) {
    ortt::ModelBackend *backend = modelBackend(object, true);
    bool claimed = false;
    try {
        backend->state().claimLoad();
        claimed = true;
        backend->setTask(taskName(task));

        zval *modelPath = zend_hash_str_find(config, "model", sizeof("model") - 1);
        if (modelPath == nullptr || Z_TYPE_P(modelPath) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "model identifier is required");
        }
        if (task != ortt::TaskKind::Nli && digestPresent(config)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "expectedDigest is only supported for the NLI matcher; "
                                  "session-supplied models are verified by the core session");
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

        zval *refs = zend_hash_str_find(config, "references", sizeof("references") - 1);
        if (refs != nullptr && !Z_ISUNDEF_P(refs)) {
            if (Z_TYPE_P(refs) != IS_ARRAY) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "references must be an array");
            }
            auto list = ortt::parseStringList(refs, "references");
            validateReferences(list);
            for (const auto &reference : list) {
                if (ortt::validateUtf8(reference) != ortt::OffsetMapStatus::Ok) {
                    throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput,
                                          "references is not well-formed UTF-8");
                }
            }
            backend->setReferences(std::move(list));
        }
        if (task == ortt::TaskKind::Nli && backend->references().empty()) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "references are required for the matcher");
        }

        if (task == ortt::TaskKind::Nli) {
            backend->setMatchPolicy(matchPolicyFromConfig(config));
            zval *expectedDigest =
                zend_hash_str_find(config, "expectedDigest", sizeof("expectedDigest") - 1);
            const bool wantsDigest = expectedDigest != nullptr &&
                !Z_ISUNDEF_P(expectedDigest) && Z_TYPE_P(expectedDigest) == IS_STRING &&
                Z_STRLEN_P(expectedDigest) > 0;
            std::string actualDigest;
            try {
                const ortt::ModelPath nliPath = ortt::parseModelPath(modelPath, "model");
                actualDigest = ortt::sha256File(nliPath, "nli model");
            } catch (...) {
                // Fail closed: an explicitly supplied expectation must not be
                // skipped because the asset could not be read. Without an
                // expectation the read failure does not block the load.
                if (wantsDigest) throw;
                actualDigest.clear();
            }
            if (wantsDigest && actualDigest.empty()) {
                throw ortt::TextError(ortt::TextErrorCode::AssetNotFound,
                                      "model: expectedDigest supplied but the asset digest could not be read");
            }
            checkExpectedDigest(actualDigest, expectedDigest, "model");
            if (!actualDigest.empty()) backend->setNliArtifactDigest(actualDigest);
        }

        ortt::resolveContractInputs(contract, backend->sessionRef());
        backend->setContract(std::move(contract));

        zval *tokZ = zend_hash_str_find(config, "tokenizer", sizeof("tokenizer") - 1);
        if (tokZ != nullptr && !Z_ISUNDEF_P(tokZ)) {
            if (Z_TYPE_P(tokZ) != IS_OBJECT ||
                !instanceof_function(Z_OBJCE_P(tokZ), tokenizer_ce)) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                      "tokenizer must be a loaded Tokenizer instance");
            }
            ortt::ModelBackend *tokBackend = ruleBackend(tokZ, false);
            if (tokBackend == nullptr || !tokBackend->state().isLoaded()) {
                throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "tokenizer is not loaded");
            }
            auto tokState = std::static_pointer_cast<TokenizerState>(tokBackend->engine());
            backend->setEngine(tokBackend->engine());
            if (tokState) backend->setTokenizerDigest(tokState->digest);
        }

        backend->registry().setCore(ortt::coreApiValid()
            ? ortt::CoreDimension::Available : ortt::CoreDimension::Missing);
        backend->registry().setSessionLoaded(backend->hasSession());
        backend->registry().setAsset(ortt::AssetState::Provided,
                                     Z_STRVAL_P(modelPath));
        backend->registry().setContract(ortt::ContractDimension::Matched);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) backend->state().failLoad();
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
            backend->clearEngine();
            backend->setReferences({});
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
    static void ZEND_FASTCALL entry(INTERNAL_FUNCTION_PARAMETERS) { \
        zendModelLoadFor(INTERNAL_FUNCTION_PARAM_PASSTHRU, task); \
    }

DEFINE_MODEL_LOAD(zendEncoderLoad, ortt::TaskKind::Embedding)
DEFINE_MODEL_LOAD(zendClassifierLoad, ortt::TaskKind::Classifier)
DEFINE_MODEL_LOAD(zendNerLoad, ortt::TaskKind::Ner)
DEFINE_MODEL_LOAD(zendPosLoad, ortt::TaskKind::Pos)
DEFINE_MODEL_LOAD(zendRerankerLoad, ortt::TaskKind::Reranker)
DEFINE_MODEL_LOAD(zendGrammarLoad, ortt::TaskKind::Grammar)
DEFINE_MODEL_LOAD(zendMatcherLoad, ortt::TaskKind::Nli)
DEFINE_MODEL_LOAD(zendParserLoad, ortt::TaskKind::Parse)
DEFINE_MODEL_LOAD(zendPunctuatorLoad, ortt::TaskKind::Punctuation)

static void ZEND_FASTCALL zendModelIsLoaded(INTERNAL_FUNCTION_PARAMETERS) {
    modelIsLoaded(getThis(), return_value);
}

static void ZEND_FASTCALL zendModelUnload(INTERNAL_FUNCTION_PARAMETERS) {
    modelUnload(getThis());
}

/* ---- Rule object lifecycle -------------------------------------------- */

static zend_result ruleLoad(zval *object, HashTable *config, std::string_view task) {
    ortt::ModelBackend *backend = ruleBackend(object, true);
    bool claimed = false;
    try {
        backend->state().claimLoad();
        claimed = true;
        backend->setTask(task);
        (void)config;
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) backend->state().failLoad();
        convertCppException();
    }
    return SUCCESS;
}

static void ZEND_FASTCALL zendRuleLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();
    ruleLoad(getThis(), Z_ARRVAL_P(config), "rule");
}

static void ZEND_FASTCALL zendRuleIsLoaded(INTERNAL_FUNCTION_PARAMETERS) {
    ortt::ModelBackend *backend = ruleBackend(getThis(), false);
    RETURN_BOOL(backend != nullptr && backend->state().isLoaded());
}

static void ZEND_FASTCALL zendRuleUnload(INTERNAL_FUNCTION_PARAMETERS) {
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

static void ZEND_FASTCALL zendSegment(INTERNAL_FUNCTION_PARAMETERS) {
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

/* ---- SentenceSegmenter::availableBuiltinLanguages --------------------- */

static void ZEND_FASTCALL zendSegmenterBuiltinLanguages(INTERNAL_FUNCTION_PARAMETERS) {
    try {
        array_init(return_value);
        for (const std::string &language : ortt::availableBuiltinLanguages()) {
            add_next_index_stringl(return_value, language.c_str(), language.size());
        }
    } catch (...) {
        convertCppException();
    }
}

struct KeywordState {
    ortt::KeywordOptions options;
    ortt::KeywordCorpus corpus;
    bool hasCorpus = false;
};

static std::shared_ptr<KeywordState> keywordState(ortt::ModelBackend *backend) {
    auto engine = backend->engine();
    if (!engine) return nullptr;
    return std::static_pointer_cast<KeywordState>(engine);
}

static void ZEND_FASTCALL zendKeywordLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool claimed = false;
    try {
        backend = ruleBackend(getThis(), true);
        backend->state().claimLoad();
        claimed = true;

        HashTable *ht = Z_ARRVAL_P(config);
        auto state = std::make_shared<KeywordState>();
        ortt::KeywordOptions &opt = state->options;

        if (zval *v = zend_hash_str_find(ht, "filterStopwords", sizeof("filterStopwords") - 1);
            v != nullptr && !Z_ISUNDEF_P(v)) {
            if (Z_TYPE_P(v) != IS_TRUE && Z_TYPE_P(v) != IS_FALSE) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "filterStopwords must be a boolean");
            }
            opt.filterStopwords = Z_TYPE_P(v) == IS_TRUE;
        }
        if (zval *v = zend_hash_str_find(ht, "useDefaultStopwords", sizeof("useDefaultStopwords") - 1);
            v != nullptr && !Z_ISUNDEF_P(v)) {
            if (Z_TYPE_P(v) != IS_TRUE && Z_TYPE_P(v) != IS_FALSE) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "useDefaultStopwords must be a boolean");
            }
            opt.useDefaultStopwords = Z_TYPE_P(v) == IS_TRUE;
        }
        if (zval *sw = zend_hash_str_find(ht, "stopwords", sizeof("stopwords") - 1);
            sw != nullptr && !Z_ISUNDEF_P(sw)) {
            const std::vector<std::string> words = ortt::parseStringList(sw, "stopwords");
            for (const std::string &word : words) {
                opt.stopwords.insert(ortt::keywordNormalize(word));
            }
        }
        if (zval *doc = zend_hash_str_find(ht, "documents", sizeof("documents") - 1);
            doc != nullptr && !Z_ISUNDEF_P(doc)) {
            const std::vector<std::string> documents = ortt::parseStringList(doc, "documents");
            state->corpus = ortt::buildKeywordCorpus(documents, opt);
            state->hasCorpus = true;
        }

        backend->setEngine(state);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
}

static void fillKeywordRow(zval &row, const ortt::KeywordCandidate &candidate) {
    array_init(&row);
    add_assoc_stringl_ex(&row, "keyword", 7, candidate.keyword.c_str(), candidate.keyword.size());
    add_assoc_double_ex(&row, "score", 5, candidate.score);
    add_assoc_double_ex(&row, "tf", 2, candidate.tf);
    add_assoc_double_ex(&row, "idf", 3, candidate.idf);
    add_assoc_long_ex(&row, "start", 5, candidate.start);
    add_assoc_long_ex(&row, "end", 3, candidate.end);
    add_assoc_long_ex(&row, "frequency", 9, candidate.frequency);
}

static void ZEND_FASTCALL zendExtractKeywords(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(text)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto state = keywordState(backend);
        ortt::KeywordOptions opt = state != nullptr ? state->options : ortt::KeywordOptions{};
        if (options != nullptr) {
            zval *topK = zend_hash_str_find(Z_ARRVAL_P(options), "topK", sizeof("topK") - 1);
            if (topK != nullptr && Z_TYPE_P(topK) == IS_LONG) {
                const zend_long v = Z_LVAL_P(topK);
                if (v < 0) throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "topK must be non-negative");
                opt.topK = static_cast<size_t>(v);
            }
        }

        backend->state().admitRun();
        admitted = true;
        const ortt::KeywordCorpus *corpus =
            state != nullptr && state->hasCorpus ? &state->corpus : nullptr;
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        auto candidates = ortt::extractKeywords(std::string(Z_STRVAL_P(text), Z_STRLEN_P(text)), opt, corpus);
        array_init(return_value);
        for (const ortt::KeywordCandidate &candidate : candidates) {
            zval row;
            fillKeywordRow(row, candidate);
            add_next_index_zval(return_value, &row);
        }
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendExtractMany(INTERNAL_FUNCTION_PARAMETERS) {
    zval *documents;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(documents)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto state = keywordState(backend);
        ortt::KeywordOptions opt = state != nullptr ? state->options : ortt::KeywordOptions{};
        if (options != nullptr) {
            zval *topK = zend_hash_str_find(Z_ARRVAL_P(options), "topK", sizeof("topK") - 1);
            if (topK != nullptr && Z_TYPE_P(topK) == IS_LONG) {
                const zend_long v = Z_LVAL_P(topK);
                if (v < 0) throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "topK must be non-negative");
                opt.topK = static_cast<size_t>(v);
            }
        }

        const auto list = ortt::parseStringList(documents, "documents");
        backend->state().admitRun();
        admitted = true;
        const auto batches = ortt::extractKeywordsBatch(list, opt);
        array_init(return_value);
        for (const auto &candidates : batches) {
            zval group;
            array_init(&group);
            for (const ortt::KeywordCandidate &candidate : candidates) {
                zval row;
                fillKeywordRow(row, candidate);
                add_next_index_zval(&group, &row);
            }
            add_next_index_zval(return_value, &group);
        }
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

/* ---- Summarizer::summarize -------------------------------------------- */

static void ZEND_FASTCALL zendSummarize(INTERNAL_FUNCTION_PARAMETERS) {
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
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        if (options != nullptr) {
            zval *maxSentences = zend_hash_str_find(Z_ARRVAL_P(options), "maxSentences", sizeof("maxSentences") - 1);
            zval *maxLength = zend_hash_str_find(Z_ARRVAL_P(options), "maxLength", sizeof("maxLength") - 1);
            if (maxSentences != nullptr && Z_TYPE_P(maxSentences) == IS_LONG) {
                opt.maxSentences = static_cast<size_t>(std::max<zend_long>(0, Z_LVAL_P(maxSentences)));
            }
            if (maxLength != nullptr && Z_TYPE_P(maxLength) == IS_LONG) {
                opt.maxLength = static_cast<size_t>(std::max<zend_long>(0, Z_LVAL_P(maxLength)));
            }
        }

        backend->state().admitRun();
        admitted = true;
        auto rankResult = ortt::rankSentences(std::string(Z_STRVAL_P(text), Z_STRLEN_P(text)), opt);
        array_init(return_value);
        zval list;
        array_init(&list);
        for (const ortt::RankedSentence &sentence : rankResult.sentences) {
            zval row;
            array_init(&row);
            add_assoc_stringl_ex(&row, "text", 4, sentence.text.c_str(), sentence.text.size());
            add_assoc_double_ex(&row, "score", 5, sentence.score);
            add_assoc_long_ex(&row, "start", 5, sentence.start);
            add_assoc_long_ex(&row, "end", 3, sentence.end);
            add_next_index_zval(&list, &row);
        }
        add_assoc_zval_ex(return_value, "sentences", 9, &list);
        add_assoc_bool_ex(return_value, "truncated", 9, rankResult.truncated);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

/* ---- Completer ---------------------------------------------------------- */

struct CompleterState {
    std::shared_ptr<ortt::TrieCompleter> completer;
    size_t maxCandidates = 10;
    size_t contextWindow = 0;
};

static std::shared_ptr<CompleterState> completerState(ortt::ModelBackend *backend) {
    auto engine = backend->engine();
    if (!engine) return nullptr;
    return std::static_pointer_cast<CompleterState>(engine);
}

static zend_long completerNonNegative(zval *v, const char *what, bool requirePositive) {
    if (Z_TYPE_P(v) != IS_LONG) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, std::string(what) + " must be an integer");
    }
    const zend_long n = Z_LVAL_P(v);
    if (requirePositive ? n < 1 : n < 0) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                              std::string(what) + (requirePositive ? " must be a positive integer" : " must be non-negative"));
    }
    return n;
}

static void ZEND_FASTCALL zendCompleterLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool claimed = false;
    try {
        backend = ruleBackend(getThis(), true);
        backend->state().claimLoad();
        claimed = true;

        HashTable *ht = Z_ARRVAL_P(config);
        bool wantsNgram = false;
        zval *scorerZ = zend_hash_str_find(ht, "scorer", sizeof("scorer") - 1);
        if (scorerZ != nullptr && Z_TYPE_P(scorerZ) == IS_STRING) {
            std::string_view scorer(Z_STRVAL_P(scorerZ), Z_STRLEN_P(scorerZ));
            if (scorer == "ngram") {
                wantsNgram = true;
            } else if (scorer != "frequency") {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "scorer must be 'frequency' or 'ngram'");
            }
        }

        const bool hasNgram = zend_hash_str_find(ht, "ngram", sizeof("ngram") - 1) != nullptr;
        const bool hasJieba = zend_hash_str_find(ht, "jieba", sizeof("jieba") - 1) != nullptr;
        if (!wantsNgram && (hasNgram || hasJieba)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "ngram/jieba only apply to scorer 'ngram'; pass scorer: 'ngram'");
        }
        if (wantsNgram) {
            throw ortt::TextError(ortt::TextErrorCode::FeatureUnavailable, "this build has no ngram component");
        }

        size_t maxCandidates = 10;
        size_t contextWindow = 0;
        if (zval *v = zend_hash_str_find(ht, "maxCandidates", sizeof("maxCandidates") - 1);
            v != nullptr && !Z_ISUNDEF_P(v)) {
            maxCandidates = static_cast<size_t>(completerNonNegative(v, "maxCandidates", true));
        }
        if (zval *v = zend_hash_str_find(ht, "contextWindow", sizeof("contextWindow") - 1);
            v != nullptr && !Z_ISUNDEF_P(v)) {
            contextWindow = static_cast<size_t>(completerNonNegative(v, "contextWindow", false));
        }

        zval *dictZ = zend_hash_str_find(ht, "dictionary", sizeof("dictionary") - 1);
        if (dictZ == nullptr || Z_ISUNDEF_P(dictZ)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "dictionary is required");
        }
        const ortt::ModelPath mp = ortt::parseModelPath(dictZ, "dictionary");
        const std::string bytes = ortt::readAssetBytes(mp, "dictionary");
        checkExpectedDigest(ortt::sha256Hex(bytes),
                            zend_hash_str_find(ht, "expectedDigest", sizeof("expectedDigest") - 1),
                            "dictionary");

        auto trie = std::make_unique<ortt::TrieCompleter>();
        switch (trie->build(bytes)) {
            case ortt::CompleterStatus::Ok:
                break;
            case ortt::CompleterStatus::EmptyDictionary:
                throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed, "dictionary holds no usable entries");
            case ortt::CompleterStatus::InvalidLine:
                throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed,
                                      "dictionary line is not valid UTF-8 or has no word");
        }

        auto state = std::make_shared<CompleterState>();
        state->completer = std::shared_ptr<ortt::TrieCompleter>(trie.release());
        state->maxCandidates = maxCandidates;
        state->contextWindow = contextWindow;
        backend->setEngine(state);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
}

static void ZEND_FASTCALL zendCompleterComplete(INTERNAL_FUNCTION_PARAMETERS) {
    zval *prefix;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(prefix)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto state = completerState(backend);
        if (state == nullptr || state->completer == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "complete() needs a loaded dictionary");
        }
        if (Z_TYPE_P(prefix) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "prefix must be a string");
        }
        std::string prefixStr(Z_STRVAL_P(prefix), Z_STRLEN_P(prefix));

        size_t limit = state->maxCandidates;
        if (options != nullptr) {
            if (zval *v = zend_hash_str_find(Z_ARRVAL_P(options), "limit", sizeof("limit") - 1);
                v != nullptr && !Z_ISUNDEF_P(v)) {
                limit = static_cast<size_t>(completerNonNegative(v, "limit", false));
            }
            zval *ctx = zend_hash_str_find(Z_ARRVAL_P(options), "context", sizeof("context") - 1);
            if (ctx != nullptr && !Z_ISUNDEF_P(ctx)) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "context only applies to scorer 'ngram'");
            }
        }

        if (ortt::validateUtf8(prefixStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "prefix is not well-formed UTF-8");
        }

        backend->state().admitRun();
        admitted = true;
        const auto hits = state->completer->complete(prefixStr, limit);
        array_init(return_value);
        for (const ortt::CompletionHit &hit : hits) {
            zval row;
            array_init(&row);
            add_assoc_stringl_ex(&row, "text", 4, hit.text.c_str(), hit.text.size());
            add_assoc_double_ex(&row, "score", 5, hit.score);
            add_next_index_zval(return_value, &row);
        }
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendCompleterUnload(INTERNAL_FUNCTION_PARAMETERS) {
    ortt::ModelBackend *backend = ruleBackend(getThis(), false);
    if (backend == nullptr) return;
    try {
        if (backend->state().beginUnload()) {
            backend->clearEngine();
            backend->state().finishUnload();
        }
    } catch (...) {
        backend->state().rollbackUnload();
        convertCppException();
    }
}

/* ---- ReadabilityAnalyzer ------------------------------------------------ */

struct ReadabilityState {
    ortt::SyllableCounter syllables;
};

static std::shared_ptr<ReadabilityState> readabilityState(ortt::ModelBackend *backend) {
    auto engine = backend->engine();
    if (!engine) return nullptr;
    return std::static_pointer_cast<ReadabilityState>(engine);
}

static std::string readabilityConfigString(HashTable *ht, const char *key, const char *what,
                                           bool required) {
    zval *v = zend_hash_str_find(ht, key, strlen(key));
    if (v == nullptr || Z_ISUNDEF_P(v)) {
        if (required) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, std::string(what) + " is required");
        }
        return "";
    }
    if (Z_TYPE_P(v) != IS_STRING) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, std::string(what) + " must be a string");
    }
    return std::string(Z_STRVAL_P(v), Z_STRLEN_P(v));
}

static bool readabilityWhitespaceOnly(std::string_view text) {
    for (char c : text) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') return false;
    }
    return true;
}

static void ZEND_FASTCALL zendReadabilityLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool claimed = false;
    try {
        backend = ruleBackend(getThis(), true);
        backend->state().claimLoad();
        claimed = true;

        HashTable *ht = Z_ARRVAL_P(config);
        const std::string language = readabilityConfigString(ht, "language", "language", true);
        if (language == "zh") {
            throw ortt::TextError(ortt::TextErrorCode::LanguageUnavailable,
                                  "Chinese readability needs jieba segmentation, not built in this slice");
        }
        if (language == "auto") {
            throw ortt::TextError(ortt::TextErrorCode::LanguageUnavailable,
                                  "auto language detection needs fastText LID, not built in this slice");
        }
        if (language != "en") {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "language must be 'en'");
        }

        const std::string segmentation =
            readabilityConfigString(ht, "wordSegmentation", "wordSegmentation", false);
        if (segmentation == "jieba") {
            throw ortt::TextError(ortt::TextErrorCode::FeatureUnavailable,
                                  "jieba segmentation is not compiled in this slice");
        }
        if (!segmentation.empty() && segmentation != "none") {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "wordSegmentation must be 'none' or 'jieba'");
        }

        auto state = std::make_shared<ReadabilityState>();
        zval *syl = zend_hash_str_find(ht, "syllableDictionary", sizeof("syllableDictionary") - 1);
        if (syl != nullptr && !Z_ISUNDEF_P(syl)) {
            const ortt::ModelPath mp = ortt::parseModelPath(syl, "syllableDictionary");
            const std::string bytes = ortt::readAssetBytes(mp, "syllable dictionary");
            checkExpectedDigest(ortt::sha256Hex(bytes),
                                zend_hash_str_find(ht, "expectedDigest", sizeof("expectedDigest") - 1),
                                "syllable dictionary");
            if (state->syllables.loadDictionary(bytes) != ortt::SyllableDictStatus::Ok) {
                throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed,
                                      "syllable dictionary could not be loaded");
            }
        }

        backend->setEngine(state);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
}

static void ZEND_FASTCALL zendReadabilityAnalyze(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(text)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto state = readabilityState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "analyze() needs a loaded object");
        }
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        const std::string textStr(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(textStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        if (textStr.empty() || readabilityWhitespaceOnly(textStr)) {
            throw ortt::TextError(ortt::TextErrorCode::EmptyText, "analyze() needs some text");
        }

        backend->state().admitRun();
        admitted = true;

        const auto words = ortt::splitWords(textStr);
        if (words.status != ortt::WordSplitStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        std::vector<std::string> wordList;
        wordList.reserve(words.tokens.size());
        for (const auto &token : words.tokens) wordList.push_back(token.text);

        const auto sentences = ortt::splitSentences(textStr);
        if (sentences.status != ortt::SentenceBreakStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }

        const auto metrics =
            ortt::computeReadability(textStr, wordList, static_cast<int32_t>(sentences.spans.size()),
                                     state->syllables);

        array_init(return_value);
        zval metricsZ;
        array_init(&metricsZ);
        for (const auto &entry : metrics) {
            zval row;
            array_init(&row);
            if (entry.second.value.has_value()) {
                add_assoc_double_ex(&row, "value", 5, *entry.second.value);
            } else {
                add_assoc_null_ex(&row, "value", 5);
            }
            add_assoc_stringl_ex(&row, "unit", 4, entry.second.unit.c_str(), entry.second.unit.size());
            add_assoc_zval_ex(&metricsZ, entry.first.c_str(), entry.first.size(), &row);
        }
        add_assoc_zval_ex(return_value, "metrics", 7, &metricsZ);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendReadabilityUnload(INTERNAL_FUNCTION_PARAMETERS) {
    ortt::ModelBackend *backend = ruleBackend(getThis(), false);
    if (backend == nullptr) return;
    try {
        if (backend->state().beginUnload()) {
            backend->clearEngine();
            backend->state().finishUnload();
        }
    } catch (...) {
        backend->state().rollbackUnload();
        convertCppException();
    }
}

/* ---- Lemmatizer ---------------------------------------------------------- */

struct LemmatizerState {
    std::shared_ptr<ortt::LemmaDictionary> dictionary;
};

static std::shared_ptr<LemmatizerState> lemmatizerState(ortt::ModelBackend *backend) {
    auto engine = backend->engine();
    if (!engine) return nullptr;
    return std::static_pointer_cast<LemmatizerState>(engine);
}

static const char *lemmaSourceName(ortt::LemmaSource source) {
    switch (source) {
        case ortt::LemmaSource::Dict: return "dict";
        case ortt::LemmaSource::Rule: return "rule";
        case ortt::LemmaSource::Identity: return "identity";
    }
    return "identity";
}

static void ZEND_FASTCALL zendLemmatizerLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool claimed = false;
    try {
        backend = ruleBackend(getThis(), true);
        backend->state().claimLoad();
        claimed = true;

        HashTable *ht = Z_ARRVAL_P(config);
        zval *langZ = zend_hash_str_find(ht, "language", sizeof("language") - 1);
        if (langZ == nullptr || Z_ISUNDEF_P(langZ) || Z_TYPE_P(langZ) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "language is required");
        }
        const std::string language(Z_STRVAL_P(langZ), Z_STRLEN_P(langZ));
        if (language != "en") {
            throw ortt::TextError(ortt::TextErrorCode::LanguageUnavailable,
                                  "this build only supports lemmatizer language 'en'");
        }

        zval *dictZ = zend_hash_str_find(ht, "dictionary", sizeof("dictionary") - 1);
        if (dictZ == nullptr || Z_ISUNDEF_P(dictZ)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "dictionary is required");
        }
        const ortt::ModelPath mp = ortt::parseModelPath(dictZ, "dictionary");
        const std::string bytes = ortt::readAssetBytes(mp, "dictionary");
        checkExpectedDigest(ortt::sha256Hex(bytes),
                            zend_hash_str_find(ht, "expectedDigest", sizeof("expectedDigest") - 1),
                            "dictionary");

        auto dictionary = std::make_shared<ortt::LemmaDictionary>();
        switch (dictionary->load(bytes)) {
            case ortt::LemmaDictionaryStatus::Ok:
                break;
            case ortt::LemmaDictionaryStatus::InvalidUtf8:
                throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed,
                                      "dictionary is not well-formed UTF-8");
            case ortt::LemmaDictionaryStatus::InvalidLine:
                throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed,
                                      "dictionary line must be `word<TAB>lemma`");
            case ortt::LemmaDictionaryStatus::DuplicateEntry:
                throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed,
                                      "dictionary lists the same word twice");
        }

        auto state = std::make_shared<LemmatizerState>();
        state->dictionary = dictionary;
        backend->setEngine(state);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
}

static void ZEND_FASTCALL zendLemmatizerLemmatize(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(text)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto state = lemmatizerState(backend);
        if (state == nullptr || state->dictionary == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "lemmatize() needs a loaded dictionary");
        }
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        const std::string textStr(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(textStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }

        backend->state().admitRun();
        admitted = true;

        const auto result = ortt::lemmatize(*state->dictionary, textStr);
        if (result.status == ortt::LemmaStatus::InvalidUtf8) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        if (result.status == ortt::LemmaStatus::OffsetOverflow) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text exceeds offset range");
        }

        array_init(return_value);
        for (const ortt::LemmaToken &token : result.tokens) {
            zval row;
            array_init(&row);
            add_assoc_stringl_ex(&row, "text", 4, token.text.c_str(), token.text.size());
            add_assoc_stringl_ex(&row, "lemma", 5, token.lemma.c_str(), token.lemma.size());
            add_assoc_long_ex(&row, "start", 5, token.start);
            add_assoc_long_ex(&row, "end", 3, token.end);
            add_assoc_stringl_ex(&row, "source", 6, lemmaSourceName(token.source),
                                 std::strlen(lemmaSourceName(token.source)));
            add_next_index_zval(return_value, &row);
        }
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendLemmatizerIndexInfo(INTERNAL_FUNCTION_PARAMETERS) {
    try {
        ortt::ModelBackend *backend = ruleBackend(getThis(), false);
        auto state = backend == nullptr ? nullptr : lemmatizerState(backend);
        if (state == nullptr || state->dictionary == nullptr) {
            RETURN_NULL();
        }
        const auto info = ortt::describeLemmaIndex(*state->dictionary);
        if (!info.has_value()) {
            RETURN_NULL();
        }
        array_init(return_value);
        add_assoc_stringl_ex(return_value, "normalizationOrder", 18, info->normalizationOrder.c_str(),
                             info->normalizationOrder.size());
        add_assoc_stringl_ex(return_value, "unicodeVersion", 14, info->unicodeVersion.c_str(),
                             info->unicodeVersion.size());
        add_assoc_stringl_ex(return_value, "lowercaseMappingDigest", 22,
                             info->lowercaseMappingDigest.c_str(), info->lowercaseMappingDigest.size());
        add_assoc_stringl_ex(return_value, "dictionaryDigest", 16, info->dictionaryDigest.c_str(),
                             info->dictionaryDigest.size());
        add_assoc_stringl_ex(return_value, "indexRevision", 13, info->indexRevision.c_str(),
                             info->indexRevision.size());
        add_assoc_bool_ex(return_value, "headwordList", 12, info->headwordList);
    } catch (...) {
        convertCppException();
    }
}

static void ZEND_FASTCALL zendLemmatizerUnload(INTERNAL_FUNCTION_PARAMETERS) {
    ortt::ModelBackend *backend = ruleBackend(getThis(), false);
    if (backend == nullptr) return;
    try {
        if (backend->state().beginUnload()) {
            backend->clearEngine();
            backend->state().finishUnload();
        }
    } catch (...) {
        backend->state().rollbackUnload();
        convertCppException();
    }
}

/* ---- Tokenizer ----------------------------------------------------------- */

// Rewriter owns the encoder-decoder engine and shares the injected tokenizer's
// state (the shared_ptr copy keeps the adapter alive for this object's life).
struct RewriteSession {
    std::shared_ptr<TokenizerState> tokenizer;
    std::shared_ptr<ortt::Seq2SeqEngine> engine;
    ortt::RewriteConfig config;
};

static void throwTokenizerError(ortt::TokenizerError err) {
    using E = ortt::TextErrorCode;
    switch (err) {
        case ortt::TokenizerError::None: return;
        case ortt::TokenizerError::AbiMismatch:
            throw ortt::TextError(E::TokenizerAbiMismatch,
                                  "tokenizer native ABI mismatch; rebuild the extension");
        case ortt::TokenizerError::InvalidJson:
            throw ortt::TextError(E::ModelLoadFailed, "tokenizer.json is invalid or could not be loaded");
        case ortt::TokenizerError::InvalidUtf8Input:
            throw ortt::TextError(E::InvalidUnicodeInput, "text is not well-formed UTF-8");
        case ortt::TokenizerError::OffsetUnavailable:
            throw ortt::TextError(E::TokenizerOffsetUnavailable, "tokenizer offsets could not be mapped");
        case ortt::TokenizerError::InputTooLong:
            throw ortt::TextError(E::InputTooLong, "text exceeds tokenizer input range");
        case ortt::TokenizerError::DecodeFailed:
            throw ortt::TextError(E::InvalidInput, "tokenizer decode failed");
        case ortt::TokenizerError::EncodeFailed:
        default:
            throw ortt::TextError(E::InvalidInput, "tokenizer encode failed");
    }
}

static bool tokenizerOptionBool(HashTable *ht, const char *key, bool fallback) {
    zval *v = zend_hash_str_find(ht, key, std::strlen(key));
    if (v == nullptr || Z_ISUNDEF_P(v)) return fallback;
    if (Z_TYPE_P(v) == IS_TRUE) return true;
    if (Z_TYPE_P(v) == IS_FALSE) return false;
    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, std::string(key) + " must be a boolean");
}

static void ZEND_FASTCALL zendTokenizerLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool claimed = false;
    try {
        backend = ruleBackend(getThis(), true);
        backend->state().claimLoad();
        claimed = true;

        HashTable *ht = Z_ARRVAL_P(config);
        zval *tokZ = zend_hash_str_find(ht, "tokenizer", sizeof("tokenizer") - 1);
        if (tokZ == nullptr || Z_ISUNDEF_P(tokZ)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "tokenizer is required");
        }
        const ortt::ModelPath mp = ortt::parseModelPath(tokZ, "tokenizer");
        const std::string bytes = ortt::readAssetBytes(mp, "tokenizer");
        const std::string actualDigest = ortt::sha256Hex(bytes);
        checkExpectedDigest(actualDigest,
                            zend_hash_str_find(ht, "expectedDigest", sizeof("expectedDigest") - 1),
                            "tokenizer");

        size_t maxLength = 0;
        if (zval *v = zend_hash_str_find(ht, "maxLength", sizeof("maxLength") - 1);
            v != nullptr && !Z_ISUNDEF_P(v)) {
            if (Z_TYPE_P(v) != IS_LONG) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "maxLength must be an integer");
            }
            const zend_long n = Z_LVAL_P(v);
            if (n < 0) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "maxLength must be non-negative");
            }
            maxLength = static_cast<size_t>(n);
        }

        ortt::TokenizerError err = ortt::TokenizerError::None;
        auto adapter = ortt::TokenizerAdapter::fromJson(bytes, &err);
        if (adapter == nullptr) throwTokenizerError(err);

        if (maxLength > 0) {
            throwTokenizerError(adapter->setTruncation(maxLength));
        }

        auto state = std::make_shared<TokenizerState>();
        state->adapter = std::move(adapter);
        state->digest = actualDigest;
        backend->setEngine(state);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
}

static void ZEND_FASTCALL zendTokenizerEncode(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(text)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto state = tokenizerState(backend);
        if (state == nullptr || state->adapter == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "encode() needs a loaded tokenizer");
        }
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        const std::string textStr(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(textStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }

        bool addSpecial = true;
        if (options != nullptr) {
            addSpecial = tokenizerOptionBool(Z_ARRVAL_P(options), "addSpecialTokens", true);
        }

        backend->state().admitRun();
        admitted = true;

        ortt::TokenizedSequence out;
        throwTokenizerError(state->adapter->encode(textStr, addSpecial, out));

        zval ids, tokens, offsets, wordIds, specialMask;
        array_init(&ids);
        array_init(&tokens);
        array_init(&offsets);
        array_init(&wordIds);
        array_init(&specialMask);
        for (size_t i = 0; i < out.ids.size(); ++i) {
            add_next_index_long(&ids, out.ids[i]);
            add_next_index_stringl(&tokens, out.tokens[i].c_str(), out.tokens[i].size());
            zval off;
            array_init(&off);
            add_assoc_long(&off, "start", out.offsets[i].start);
            add_assoc_long(&off, "end", out.offsets[i].end);
            add_next_index_zval(&offsets, &off);
            add_next_index_long(&wordIds, out.wordIds[i]);
            add_next_index_bool(&specialMask, out.specialMask[i] != 0);
        }
        array_init(return_value);
        add_assoc_zval(return_value, "ids", &ids);
        add_assoc_zval(return_value, "tokens", &tokens);
        add_assoc_zval(return_value, "offsets", &offsets);
        add_assoc_zval(return_value, "wordIds", &wordIds);
        add_assoc_zval(return_value, "specialMask", &specialMask);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendTokenizerDecode(INTERNAL_FUNCTION_PARAMETERS) {
    zval *ids;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(ids)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto state = tokenizerState(backend);
        if (state == nullptr || state->adapter == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "decode() needs a loaded tokenizer");
        }
        if (Z_TYPE_P(ids) != IS_ARRAY) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "ids must be an array");
        }
        std::vector<int32_t> idList;
        zval *v = nullptr;
        ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(ids), v) {
            if (Z_TYPE_P(v) != IS_LONG) {
                throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "ids must be integers");
            }
            const zend_long n = Z_LVAL_P(v);
            if (n < static_cast<zend_long>(INT32_MIN) || n > static_cast<zend_long>(INT32_MAX)) {
                throw ortt::TextError(ortt::TextErrorCode::InputTooLong, "id exceeds int32 range");
            }
            idList.push_back(static_cast<int32_t>(n));
        }
        ZEND_HASH_FOREACH_END();

        bool skipSpecial = true;
        if (options != nullptr) {
            skipSpecial = tokenizerOptionBool(Z_ARRVAL_P(options), "skipSpecialTokens", true);
        }

        backend->state().admitRun();
        admitted = true;
        std::string decoded;
        throwTokenizerError(state->adapter->decode(idList, skipSpecial, decoded));
        backend->state().releaseRun();
        RETURN_STRINGL(decoded.c_str(), decoded.size());
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendTokenizerVocabSize(INTERNAL_FUNCTION_PARAMETERS) {
    ortt::ModelBackend *backend = ruleBackend(getThis(), false);
    auto state = backend == nullptr ? nullptr : tokenizerState(backend);
    if (state == nullptr || state->adapter == nullptr) {
        RETURN_NULL();
    }
    RETURN_LONG(static_cast<zend_long>(state->adapter->vocabSize()));
}

static void ZEND_FASTCALL zendTokenizerUnload(INTERNAL_FUNCTION_PARAMETERS) {
    ortt::ModelBackend *backend = ruleBackend(getThis(), false);
    if (backend == nullptr) return;
    try {
        if (backend->state().beginUnload()) {
            backend->clearEngine();
            backend->state().finishUnload();
        }
    } catch (...) {
        backend->state().rollbackUnload();
        convertCppException();
    }
}

/* ---- External-component shells (hunspell / fastText / cppjieba) ---------- */

// fastText and cppjieba are vendored and compiled into this build; only their
// dictionaries and models stay external (resolved by absolute path at load).
// Hunspell is deferred (system package or backlog): its shell validates the
// external paths up front and rejects with FEATURE_UNAVAILABLE.

struct LidState {
    static constexpr size_t kDefaultMinLength = 10;

    std::shared_ptr<ortt::FasttextLidAdapter> adapter;
    size_t minLength = kDefaultMinLength;
    std::string modelDigest;
};

static std::shared_ptr<LidState> lidState(ortt::ModelBackend *backend) {
    auto engine = backend->engine();
    if (!engine) return nullptr;
    return std::static_pointer_cast<LidState>(engine);
}

struct CjkState {
    std::shared_ptr<ortt::JiebaSegmenter> segmenter;
};

static std::shared_ptr<CjkState> cjkState(ortt::ModelBackend *backend) {
    auto engine = backend->engine();
    if (!engine) return nullptr;
    return std::static_pointer_cast<CjkState>(engine);
}

static ortt::ModelPath shellRequirePath(HashTable *ht, const char *key, const char *what) {
    zval *v = zend_hash_str_find(ht, key, std::strlen(key));
    if (v == nullptr || Z_ISUNDEF_P(v)) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, std::string(what) + " is required");
    }
    return ortt::parseModelPath(v, what);
}

static void shellFeatureUnavailable(const char *component) {
    throw ortt::TextError(ortt::TextErrorCode::FeatureUnavailable,
                          std::string("this build has no ") + component + " component");
}

static void shellCheckNotLoaded(ortt::ModelBackend *backend) {
    if (backend == nullptr) {
        throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
    }
}

// ---- SpellChecker (hunspell) ----

struct SpellState {
    std::shared_ptr<ortt::HunspellAdapter> adapter;
    size_t maxCandidates = 5;
};

static std::shared_ptr<SpellState> spellState(ortt::ModelBackend *backend) {
    auto engine = backend->engine();
    if (!engine) return nullptr;
    return std::static_pointer_cast<SpellState>(engine);
}

// Resolve the primary `.aff`/`.dic` pair and any extra `.dic` dictionaries:
// either a top-level pair, or a `dictionaries` list whose first entry carries
// both `dic` and `aff`; later entries carry only `dic` and are appended to the
// primary aff rules via `add_dic`. A later entry with its own `aff` is rejected
// (multiple aff rules are not supported in this version). Throws CONFIG_INVALID
// on a malformed entry; parseModelPath rejects non-absolute paths.
static void spellDictionaries(HashTable *ht, ortt::ModelPath &primaryDic,
                               ortt::ModelPath &primaryAff,
                               std::vector<std::string> &extraDics) {
    zval *dicts = zend_hash_str_find(ht, "dictionaries", sizeof("dictionaries") - 1);
    if (dicts != nullptr && !Z_ISUNDEF_P(dicts)) {
        if (Z_TYPE_P(dicts) != IS_ARRAY) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "dictionaries must be an array");
        }
        HashTable *dh = Z_ARRVAL_P(dicts);
        zval *entry = nullptr;
        bool first = true;
        ZEND_HASH_FOREACH_VAL(dh, entry) {
            if (Z_TYPE_P(entry) != IS_ARRAY) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "each dictionary must be an array");
            }
            HashTable *eh = Z_ARRVAL_P(entry);
            zval *dicZ = zend_hash_str_find(eh, "dic", sizeof("dic") - 1);
            zval *affZ = zend_hash_str_find(eh, "aff", sizeof("aff") - 1);
            if (first) {
                if (dicZ == nullptr || affZ == nullptr || Z_ISUNDEF_P(dicZ) || Z_ISUNDEF_P(affZ)) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "first dictionary needs dic and aff");
                }
                primaryDic = ortt::parseModelPath(dicZ, "dic");
                primaryAff = ortt::parseModelPath(affZ, "aff");
                first = false;
            } else {
                if (dicZ == nullptr || Z_ISUNDEF_P(dicZ)) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "extra dictionary needs dic");
                }
                if (affZ != nullptr && !Z_ISUNDEF_P(affZ)) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                          "extra dictionaries share the primary aff; aff is not supported");
                }
                extraDics.push_back(ortt::parseModelPath(dicZ, "dic").path);
            }
        } ZEND_HASH_FOREACH_END();
        if (first) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "dictionaries must hold at least one pair");
        }
        return;
    }
    zval *dicZ = zend_hash_str_find(ht, "dic", sizeof("dic") - 1);
    zval *affZ = zend_hash_str_find(ht, "aff", sizeof("aff") - 1);
    if (dicZ == nullptr || affZ == nullptr || Z_ISUNDEF_P(dicZ) || Z_ISUNDEF_P(affZ)) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "dic and aff are required");
    }
    primaryDic = ortt::parseModelPath(dicZ, "dic");
    primaryAff = ortt::parseModelPath(affZ, "aff");
}

static size_t spellOptionMaxCandidates(HashTable *ht) {
    zval *v = zend_hash_str_find(ht, "maxCandidates", sizeof("maxCandidates") - 1);
    if (v == nullptr || Z_ISUNDEF_P(v)) return 5;
    if (Z_TYPE_P(v) != IS_LONG) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "maxCandidates must be an integer");
    }
    if (Z_LVAL_P(v) < 0) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "maxCandidates must be non-negative");
    }
    return static_cast<size_t>(Z_LVAL_P(v));
}

static bool spellHasWhitespace(const std::string &word) {
    for (char character : word) {
        if (character == ' ' || character == '\t' || character == '\n' || character == '\r') {
            return true;
        }
    }
    return false;
}

static void ZEND_FASTCALL zendSpellLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool claimed = false;
    try {
        backend = ruleBackend(getThis(), true);
        backend->state().claimLoad();
        claimed = true;

        HashTable *ht = Z_ARRVAL_P(config);
        if (digestPresent(ht)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "expectedDigest is not supported for hunspell dictionaries; "
                                  "the adapter opens the dictionaries by path");
        }
        ortt::ModelPath dic, aff;
        std::vector<std::string> extraDics;
        spellDictionaries(ht, dic, aff, extraDics);

        auto state = std::make_shared<SpellState>();
        state->maxCandidates = spellOptionMaxCandidates(ht);
        auto adapter = ortt::HunspellAdapter::create(aff.path, dic.path, extraDics);
        state->adapter = std::move(adapter);
        backend->setEngine(state);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
}

static void ZEND_FASTCALL zendSpellCheck(INTERNAL_FUNCTION_PARAMETERS) {
    zval *word;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(word)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = ruleBackend(getThis(), false);
    bool admitted = false;
    try {
        shellCheckNotLoaded(backend);
        auto state = spellState(backend);
        if (state == nullptr || state->adapter == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "check() needs a loaded dictionary");
        }
        if (Z_TYPE_P(word) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "word must be a string");
        }
        std::string wordStr(Z_STRVAL_P(word), Z_STRLEN_P(word));
        if (ortt::validateUtf8(wordStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "word is not well-formed UTF-8");
        }
        if (spellHasWhitespace(wordStr)) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "word must be a single token without whitespace");
        }

        size_t limit = state->maxCandidates;
        if (options != nullptr) {
            zval *v = zend_hash_str_find(Z_ARRVAL_P(options), "maxCandidates", sizeof("maxCandidates") - 1);
            if (v != nullptr && !Z_ISUNDEF_P(v)) {
                if (Z_TYPE_P(v) != IS_LONG) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "maxCandidates must be an integer");
                }
                if (Z_LVAL_P(v) < 0) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "maxCandidates must be non-negative");
                }
                limit = static_cast<size_t>(Z_LVAL_P(v));
            }
        }

        backend->state().admitRun();
        admitted = true;
        array_init(return_value);
        if (state->adapter->check(wordStr)) {
            backend->state().releaseRun();
            return;
        }
        const auto hits = state->adapter->suggest(wordStr, limit);
        for (const ortt::SpellHit &hit : hits) {
            zval row;
            array_init(&row);
            add_assoc_stringl_ex(&row, "word", 4, hit.word.c_str(), hit.word.size());
            add_assoc_long_ex(&row, "distance", 8, hit.distance);
            add_assoc_double_ex(&row, "score", 5, static_cast<double>(hit.score));
            add_next_index_zval(return_value, &row);
        }
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

// ---- LanguageDetector (fastText) ----

static void ZEND_FASTCALL zendLidLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool claimed = false;
    try {
        backend = ruleBackend(getThis(), true);
        backend->state().claimLoad();
        claimed = true;

        HashTable *ht = Z_ARRVAL_P(config);
        const ortt::ModelPath model = shellRequirePath(ht, "model", "model");
        const std::string bytes = ortt::readAssetBytes(model, "model");
        const std::string actualDigest = ortt::sha256Hex(bytes);
        checkExpectedDigest(actualDigest,
                            zend_hash_str_find(ht, "expectedDigest", sizeof("expectedDigest") - 1),
                            "model");

        size_t minLength = LidState::kDefaultMinLength;
        if (zval *v = zend_hash_str_find(ht, "minLength", sizeof("minLength") - 1);
            v != nullptr && !Z_ISUNDEF_P(v)) {
            if (Z_TYPE_P(v) != IS_LONG || Z_LVAL_P(v) < 0) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                      "minLength must be a non-negative integer");
            }
            minLength = static_cast<size_t>(Z_LVAL_P(v));
        }

        auto adapter = ortt::FasttextLidAdapter::create(bytes);
        auto state = std::make_shared<LidState>();
        state->adapter = std::move(adapter);
        state->minLength = minLength;
        state->modelDigest = actualDigest;
        backend->setEngine(state);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
}

static void ZEND_FASTCALL zendLidDetect(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(text)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        shellCheckNotLoaded(backend);
        auto state = lidState(backend);
        if (state == nullptr || state->adapter == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "detect() needs a loaded model");
        }
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        std::string textStr(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(textStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }

        size_t topK = 1;
        if (options != nullptr) {
            if (zval *v = zend_hash_str_find(Z_ARRVAL_P(options), "topK", sizeof("topK") - 1);
                v != nullptr && !Z_ISUNDEF_P(v)) {
                if (Z_TYPE_P(v) != IS_LONG) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "topK must be an integer");
                }
                if (Z_LVAL_P(v) < 0) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "topK must be non-negative");
                }
                topK = static_cast<size_t>(Z_LVAL_P(v));
            }
        }

        backend->state().admitRun();
        admitted = true;
        const auto predictions = state->adapter->predict(textStr, topK);
        backend->state().releaseRun();
        admitted = false;

        array_init(return_value);
        zval results;
        array_init(&results);
        for (const ortt::LanguagePrediction &prediction : predictions) {
            zval row;
            array_init(&row);
            add_assoc_stringl_ex(&row, "code", 4, prediction.code.c_str(), prediction.code.size());
            add_assoc_double_ex(&row, "score", 5, prediction.score);
            add_next_index_zval(&results, &row);
        }
        add_assoc_zval(return_value, "results", &results);
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendLidDetectSentences(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    zval *segments;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(text)
        Z_PARAM_ARRAY(segments)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        std::string textStr(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(textStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }

        std::vector<ortt::SentenceSpanIn> spans;
        HashTable *segTable = Z_ARRVAL_P(segments);
        spans.reserve(static_cast<size_t>(zend_hash_num_elements(segTable)));
        size_t segIndex = 0;
        zval *entry = nullptr;
        ZEND_HASH_FOREACH_VAL(segTable, entry) {
            if (Z_TYPE_P(entry) != IS_ARRAY) {
                throw ortt::TextError(ortt::TextErrorCode::InvalidInput,
                                      "segments[" + std::to_string(segIndex) + "] must be an array");
            }
            HashTable *eh = Z_ARRVAL_P(entry);
            zval *startZ = zend_hash_str_find(eh, "start", sizeof("start") - 1);
            zval *endZ = zend_hash_str_find(eh, "end", sizeof("end") - 1);
            if (startZ == nullptr || endZ == nullptr || Z_TYPE_P(startZ) != IS_LONG ||
                Z_TYPE_P(endZ) != IS_LONG) {
                throw ortt::TextError(ortt::TextErrorCode::InvalidInput,
                                      "segments[" + std::to_string(segIndex) +
                                          "] must hold integer offsets");
            }
            const zend_long start = Z_LVAL_P(startZ);
            const zend_long end = Z_LVAL_P(endZ);
            if (!ortt::spanOffsetInRange(start) || !ortt::spanOffsetInRange(end)) {
                throw ortt::TextError(ortt::TextErrorCode::InvalidInput,
                                      "segments[" + std::to_string(segIndex) +
                                          "] offsets exceed the supported range");
            }
            ortt::SentenceSpanIn span;
            span.start = static_cast<int32_t>(start);
            span.end = static_cast<int32_t>(end);
            spans.push_back(span);
            ++segIndex;
        }
        ZEND_HASH_FOREACH_END();

        backend = ruleBackend(getThis(), false);
        shellCheckNotLoaded(backend);

        auto state = lidState(backend);
        if (state == nullptr || state->adapter == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "detectSentences() needs a loaded model");
        }

        size_t minLength = state->minLength;
        bool hasOverride = false;
        if (options != nullptr) {
            if (zval *v = zend_hash_str_find(Z_ARRVAL_P(options), "minLength", sizeof("minLength") - 1);
                v != nullptr && !Z_ISUNDEF_P(v)) {
                hasOverride = true;
                if (Z_TYPE_P(v) != IS_LONG || Z_LVAL_P(v) < 0) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                          "minLength must be a non-negative integer");
                }
                minLength = static_cast<size_t>(Z_LVAL_P(v));
            }
        }

        const ortt::SpanCheck check = ortt::checkSentenceSpans(spans, textStr);
        if (check.error != ortt::SpanCheckError::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, check.detail());
        }

        ortt::Utf16ByteIndex units(textStr);

        array_init(return_value);
        zval sentences;
        array_init(&sentences);
        for (const ortt::SentenceSpanIn &span : spans) {
            const std::string slice(units.slice(span.start, span.end));
            zval row;
            array_init(&row);
            add_assoc_stringl_ex(&row, "text", 4, slice.c_str(), slice.size());
            add_assoc_long_ex(&row, "start", 5, span.start);
            add_assoc_long_ex(&row, "end", 3, span.end);

            const int64_t clusters = ortt::graphemeCount(slice);
            std::string status;
            if (minLength > 0 && clusters < static_cast<int64_t>(minLength)) {
                status = "below-min-length";
                add_assoc_null(&row, "language");
                add_assoc_null(&row, "confidence");
            } else {
                backend->state().admitRun();
                admitted = true;
                const auto predictions = state->adapter->predict(slice, 1);
                backend->state().releaseRun();
                admitted = false;
                if (predictions.empty()) {
                    status = "no-prediction";
                    add_assoc_null(&row, "language");
                    add_assoc_null(&row, "confidence");
                } else {
                    status = "predicted";
                    add_assoc_stringl_ex(&row, "language", 8, predictions[0].code.c_str(),
                                          predictions[0].code.size());
                    add_assoc_double_ex(&row, "confidence", 10, predictions[0].score);
                }
            }
            add_assoc_stringl_ex(&row, "status", 6, status.c_str(), status.size());
            add_next_index_zval(&sentences, &row);
        }
        add_assoc_zval(return_value, "sentences", &sentences);

        zval provenance;
        array_init(&provenance);
        add_assoc_stringl_ex(&provenance, "modelArtifactDigest", 19, state->modelDigest.c_str(),
                             state->modelDigest.size());
        add_assoc_double_ex(&provenance, "minLength", 9, static_cast<double>(minLength));
        add_assoc_stringl_ex(&provenance, "graphemeRevision", 16, ortt::kGraphemeRevision,
                             std::strlen(ortt::kGraphemeRevision));
        add_assoc_stringl_ex(&provenance, "algorithm", 9, "lid-v1", 6);
        add_assoc_zval(return_value, "provenance", &provenance);
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

// ---- CjkSegmenter (cppjieba) ----

static void ZEND_FASTCALL zendCjkLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool claimed = false;
    try {
        backend = ruleBackend(getThis(), true);
        backend->state().claimLoad();
        claimed = true;

        HashTable *ht = Z_ARRVAL_P(config);
        const ortt::ModelPath dict = shellRequirePath(ht, "dict", "dict");
        const ortt::ModelPath hmm = shellRequirePath(ht, "hmm", "hmm");
        std::string userDict;
        if (zval *user = zend_hash_str_find(ht, "userDict", sizeof("userDict") - 1);
            user != nullptr && !Z_ISUNDEF_P(user)) {
            userDict = ortt::parseModelPath(user, "userDict").path;
        }

        auto segmenter = std::make_shared<ortt::JiebaSegmenter>();
        ortt::JiebaResult loaded = segmenter->load(dict.path, hmm.path, userDict);
        switch (loaded.status) {
            case ortt::JiebaStatus::Ok:
                break;
            case ortt::JiebaStatus::DictLoadFailed:
                throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed, "jieba main dictionary is not readable");
            case ortt::JiebaStatus::HmmLoadFailed:
                throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed, "jieba HMM model is not readable");
            case ortt::JiebaStatus::UserDictLoadFailed:
                throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed, "jieba user dictionary is not readable");
            case ortt::JiebaStatus::InvalidUtf8Input:
                throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "jieba dictionary is not well-formed UTF-8");
            case ortt::JiebaStatus::OffsetMismatch:
                throw ortt::TextError(ortt::TextErrorCode::InferenceFailed, "jieba dictionary span mapping failed");
        }

        auto state = std::make_shared<CjkState>();
        state->segmenter = std::move(segmenter);
        backend->setEngine(state);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
}

static void ZEND_FASTCALL zendCjkSegment(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(text)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        shellCheckNotLoaded(backend);
        auto state = cjkState(backend);
        if (state == nullptr || state->segmenter == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "segment() needs a loaded dictionary");
        }
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        std::string textStr(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(textStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }

        bool hmm = true;
        if (options != nullptr) {
            if (zval *v = zend_hash_str_find(Z_ARRVAL_P(options), "hmm", sizeof("hmm") - 1);
                v != nullptr && !Z_ISUNDEF_P(v)) {
                if (Z_TYPE_P(v) != IS_TRUE && Z_TYPE_P(v) != IS_FALSE) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "hmm must be a boolean");
                }
                hmm = Z_TYPE_P(v) == IS_TRUE;
            }
        }

        backend->state().admitRun();
        admitted = true;
        ortt::JiebaResult result = state->segmenter->segment(textStr, hmm);
        backend->state().releaseRun();
        admitted = false;

        switch (result.status) {
            case ortt::JiebaStatus::Ok:
                break;
            case ortt::JiebaStatus::InvalidUtf8Input:
                throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
            case ortt::JiebaStatus::OffsetMismatch:
                throw ortt::TextError(ortt::TextErrorCode::InferenceFailed, "jieba span mapping failed");
            default:
                throw ortt::TextError(ortt::TextErrorCode::InferenceFailed, "jieba segmentation failed");
        }

        array_init(return_value);
        for (const ortt::SegToken &token : result.tokens) {
            zval row;
            array_init(&row);
            add_assoc_stringl_ex(&row, "text", 4, token.text.c_str(), token.text.size());
            zval span;
            array_init(&span);
            add_assoc_long_ex(&span, "start", 5, token.span.start);
            add_assoc_long_ex(&span, "end", 3, token.span.end);
            add_assoc_zval(&row, "span", &span);
            add_assoc_stringl_ex(&row, "tag", 3, token.tag.c_str(), token.tag.size());
            add_next_index_zval(return_value, &row);
        }
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

// ---- CjkSpellChecker (zh homophone / shape / word) ----

struct CjkSpellState {
    ortt::SpellLexicon lexicon;
    ortt::SpellConfusion confusion;
    ortt::SpellPinyin pinyin;
    bool hasPinyin = false;
    size_t maxCandidates = 5;
    ortt::CjkSpellOptions options;
};

static std::shared_ptr<CjkSpellState> cjkSpellState(ortt::ModelBackend *backend) {
    auto engine = backend->engine();
    if (!engine) return nullptr;
    return std::static_pointer_cast<CjkSpellState>(engine);
}

static void spellDatasetCheck(ortt::SpellDatasetStatus status, const char *what) {
    switch (status) {
        case ortt::SpellDatasetStatus::Ok:
            return;
        case ortt::SpellDatasetStatus::InvalidUtf8:
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput,
                                  std::string(what) + " is not well-formed UTF-8");
        case ortt::SpellDatasetStatus::InvalidLine:
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  std::string(what) + " has a malformed entry");
        case ortt::SpellDatasetStatus::DuplicateEntry:
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  std::string(what) + " has a duplicate entry");
    }
}

static void ZEND_FASTCALL zendCjkSpellLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool claimed = false;
    try {
        backend = ruleBackend(getThis(), true);
        backend->state().claimLoad();
        claimed = true;

        HashTable *ht = Z_ARRVAL_P(config);
        if (digestPresent(ht)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "expectedDigest is not supported for CJK dictionaries; "
                                  "the loader reads lexicon, confusion and pinyin as separate assets");
        }
        const ortt::ModelPath lexiconPath = shellRequirePath(ht, "lexicon", "lexicon");
        const std::string lexiconBytes = ortt::readAssetBytes(lexiconPath, "lexicon");
        auto state = std::make_shared<CjkSpellState>();
        spellDatasetCheck(state->lexicon.load(lexiconBytes), "lexicon");

        bool hasConfusion = false;
        if (zval *conf = zend_hash_str_find(ht, "confusion", sizeof("confusion") - 1);
            conf != nullptr && !Z_ISUNDEF_P(conf)) {
            const ortt::ModelPath confusionPath = ortt::parseModelPath(conf, "confusion");
            const std::string confusionBytes = ortt::readAssetBytes(confusionPath, "confusion");
            spellDatasetCheck(state->confusion.load(confusionBytes), "confusion");
            hasConfusion = true;
        }

        if (zval *py = zend_hash_str_find(ht, "pinyin", sizeof("pinyin") - 1);
            py != nullptr && !Z_ISUNDEF_P(py)) {
            const ortt::ModelPath pinyinPath = ortt::parseModelPath(py, "pinyin");
            const std::string pinyinBytes = ortt::readAssetBytes(pinyinPath, "pinyin");
            spellDatasetCheck(state->pinyin.load(pinyinBytes), "pinyin");
            state->hasPinyin = true;
        }

        if (!hasConfusion && !state->hasPinyin) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "at least one of confusion or pinyin must be provided");
        }

        if (zval *v = zend_hash_str_find(ht, "maxCandidates", sizeof("maxCandidates") - 1);
            v != nullptr && !Z_ISUNDEF_P(v)) {
            if (Z_TYPE_P(v) != IS_LONG) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "maxCandidates must be an integer");
            }
            if (Z_LVAL_P(v) < 0) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "maxCandidates must be non-negative");
            }
            state->maxCandidates = static_cast<size_t>(Z_LVAL_P(v));
        }
        if (zval *v = zend_hash_str_find(ht, "unknownCharacterCandidates",
                                          sizeof("unknownCharacterCandidates") - 1);
            v != nullptr && !Z_ISUNDEF_P(v)) {
            if (Z_TYPE_P(v) != IS_TRUE && Z_TYPE_P(v) != IS_FALSE) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                      "unknownCharacterCandidates must be a boolean");
            }
            state->options.unknownCharacterCandidates = Z_TYPE_P(v) == IS_TRUE;
        }

        backend->setEngine(state);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
}

static void ZEND_FASTCALL zendCjkSpellCheck(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(text)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        shellCheckNotLoaded(backend);
        auto state = cjkSpellState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "check() needs a loaded checker");
        }
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        std::string textStr(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(textStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }

        size_t limit = state->maxCandidates;
        if (options != nullptr) {
            if (zval *v = zend_hash_str_find(Z_ARRVAL_P(options), "maxCandidates",
                                              sizeof("maxCandidates") - 1);
                v != nullptr && !Z_ISUNDEF_P(v)) {
                if (Z_TYPE_P(v) != IS_LONG) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "maxCandidates must be an integer");
                }
                if (Z_LVAL_P(v) < 0) {
                    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "maxCandidates must be non-negative");
                }
                limit = static_cast<size_t>(Z_LVAL_P(v));
            }
        }

        backend->state().admitRun();
        admitted = true;
        const ortt::SpellResult result = ortt::checkCjkSpell(
            state->lexicon, state->confusion, state->hasPinyin ? &state->pinyin : nullptr,
            textStr, limit, state->options);
        backend->state().releaseRun();
        admitted = false;

        if (result.status == ortt::SpellStatus::InvalidUtf8) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        if (result.status == ortt::SpellStatus::OffsetOverflow) {
            throw ortt::TextError(ortt::TextErrorCode::TokenizerOffsetUnavailable,
                                  "text exceeds the offset range");
        }

        array_init(return_value);
        if (result.status == ortt::SpellStatus::EmptyText) {
            return;
        }
        for (const ortt::CjkSpellSuggestion &suggestion : result.suggestions) {
            zval row;
            array_init(&row);
            add_assoc_long_ex(&row, "start", 5, suggestion.start);
            add_assoc_long_ex(&row, "end", 3, suggestion.end);
            add_assoc_stringl_ex(&row, "original", 8, suggestion.original.c_str(), suggestion.original.size());
            add_assoc_stringl_ex(&row, "errorType", 9, ortt::spellTypeName(suggestion.errorType),
                                 std::strlen(ortt::spellTypeName(suggestion.errorType)));
            add_assoc_double_ex(&row, "score", 5, suggestion.score);

            zval candidates;
            array_init(&candidates);
            for (const ortt::SpellCandidate &candidate : suggestion.candidates) {
                zval hit;
                array_init(&hit);
                add_assoc_stringl_ex(&hit, "text", 4, candidate.text.c_str(), candidate.text.size());
                add_assoc_double_ex(&hit, "score", 5, candidate.score);
                add_next_index_zval(&candidates, &hit);
            }
            add_assoc_zval(&row, "candidates", &candidates);
            add_next_index_zval(return_value, &row);
        }
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

/* ---- Inflector ----------------------------------------------------------- */

struct InflectorState {
    std::shared_ptr<morph::MorphEngine> engine;
    morph::InflectorIndexIdentity index;
};

static std::shared_ptr<InflectorState> inflectorState(ortt::ModelBackend *backend) {
    auto engine = backend->engine();
    if (!engine) return nullptr;
    return std::static_pointer_cast<InflectorState>(engine);
}

static const char *morphSourceName(bool fromDictionary) {
    return fromDictionary ? "dict" : "rule";
}

static morph::UdFeatureSet inflectorParseFeatures(zval *featuresZ) {
    if (featuresZ == nullptr || Z_ISUNDEF_P(featuresZ)) return {};
    if (Z_TYPE_P(featuresZ) != IS_ARRAY) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "features must be an array");
    }
    HashTable *ht = Z_ARRVAL_P(featuresZ);
    morph::UdFeatureSet out;
    zend_string *key = nullptr;
    zval *val = nullptr;
    ZEND_HASH_FOREACH_STR_KEY_VAL(ht, key, val) {
        if (key == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "feature name must be a string");
        }
        const std::string_view name(ZSTR_VAL(key), ZSTR_LEN(key));
        if (!morph::isUdFeatureName(name)) {
            throw ortt::TextError(ortt::TextErrorCode::FeatureUnavailable,
                                  std::string("unknown UD feature: ") + std::string(name));
        }
        if (Z_TYPE_P(val) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "feature value must be a string");
        }
        out.emplace_back(std::string(name),
                         morph::canonicalFeatureValue(std::string(Z_STRVAL_P(val), Z_STRLEN_P(val))));
    }
    ZEND_HASH_FOREACH_END();
    return out;
}

static void fillFeatures(zval *out, const std::vector<std::pair<std::string, std::string>> &features) {
    array_init(out);
    for (const auto &[name, value] : features) {
        add_assoc_stringl_ex(out, name.c_str(), static_cast<int>(name.size()), value.c_str(),
                             static_cast<int>(value.size()));
    }
}

static void ZEND_FASTCALL zendInflectorLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool claimed = false;
    try {
        backend = ruleBackend(getThis(), true);
        backend->state().claimLoad();
        claimed = true;

        HashTable *ht = Z_ARRVAL_P(config);
        zval *langZ = zend_hash_str_find(ht, "language", sizeof("language") - 1);
        std::string language = "en";
        if (langZ != nullptr && !Z_ISUNDEF_P(langZ)) {
            if (Z_TYPE_P(langZ) != IS_STRING) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "language must be a string");
            }
            language.assign(Z_STRVAL_P(langZ), Z_STRLEN_P(langZ));
        }
        if (language != "en") {
            throw ortt::TextError(ortt::TextErrorCode::LanguageUnavailable,
                                  "this build only supports inflector language 'en'");
        }

        zval *tableZ = zend_hash_str_find(ht, "paradigm", sizeof("paradigm") - 1);
        if (tableZ == nullptr || Z_ISUNDEF_P(tableZ)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "paradigm table path is required for this build");
        }
        const ortt::ModelPath mp = ortt::parseModelPath(tableZ, "paradigm");
        const std::string bytes = ortt::readAssetBytes(mp, "paradigm table");
        const std::string tableDigest = ortt::sha256Hex(bytes);
        checkExpectedDigest(tableDigest,
                            zend_hash_str_find(ht, "expectedDigest", sizeof("expectedDigest") - 1),
                            "paradigm table");
        auto table = morph::ParadigmTable::parse(bytes, "paradigm.bin");
        auto engine = std::make_shared<morph::MorphEngine>(std::move(table), nullptr);
        const auto index = morph::describeInflectorIndex(tableDigest, "");

        auto state = std::make_shared<InflectorState>();
        state->engine = engine;
        state->index = index;
        backend->setEngine(state);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
}

static void ZEND_FASTCALL zendInflectorIndexInfo(INTERNAL_FUNCTION_PARAMETERS) {
    try {
        ortt::ModelBackend *backend = ruleBackend(getThis(), false);
        auto state = backend == nullptr ? nullptr : inflectorState(backend);
        if (state == nullptr || state->engine == nullptr) {
            RETURN_NULL();
        }
        const auto &info = state->index;
        array_init(return_value);
        add_assoc_stringl_ex(return_value, "normalizationOrder", 18, info.normalizationOrder.c_str(),
                         static_cast<int>(info.normalizationOrder.size()));
        add_assoc_stringl_ex(return_value, "unicodeVersion", 14, info.unicodeVersion.c_str(),
                         static_cast<int>(info.unicodeVersion.size()));
        add_assoc_stringl_ex(return_value, "lowercaseMappingDigest", 22,
                         info.lowercaseMappingDigest.c_str(),
                         static_cast<int>(info.lowercaseMappingDigest.size()));
        add_assoc_stringl_ex(return_value, "dictionaryDigest", 16, info.dictionaryDigest.c_str(),
                         static_cast<int>(info.dictionaryDigest.size()));
        add_assoc_stringl_ex(return_value, "indexRevision", 13, info.indexRevision.c_str(),
                         static_cast<int>(info.indexRevision.size()));
        add_assoc_bool_ex(return_value, "headwordList", 12, info.headwordList);
    } catch (...) {
        convertCppException();
    }
}

static void ZEND_FASTCALL zendInflectorAnalyze(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(text)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto state = inflectorState(backend);
        if (state == nullptr || state->engine == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "analyze() needs a loaded object");
        }
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        const std::string textStr(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(textStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        if (textStr.empty() || readabilityWhitespaceOnly(textStr)) {
            throw ortt::TextError(ortt::TextErrorCode::EmptyText, "analyze() needs some text");
        }

        backend->state().admitRun();
        admitted = true;

        const auto split = ortt::splitWords(textStr);
        if (split.status == ortt::WordSplitStatus::InvalidUtf8) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        if (split.status == ortt::WordSplitStatus::OffsetOverflow) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "the text is too long");
        }

        array_init(return_value);
        for (const ortt::WordToken &token : split.tokens) {
            const auto analyses = state->engine->analyzeWord(token.text);
            zval row;
            array_init(&row);
            add_assoc_stringl_ex(&row, "text", 4, token.text.c_str(), static_cast<int>(token.text.size()));
            add_assoc_long_ex(&row, "start", 5, token.start);
            add_assoc_long_ex(&row, "end", 3, token.end);

            zval analysesZ;
            array_init(&analysesZ);
            for (const morph::MorphAnalysis &analysis : analyses) {
                zval a;
                array_init(&a);
                add_assoc_stringl_ex(&a, "lemma", 5, analysis.lemma.c_str(),
                                     static_cast<int>(analysis.lemma.size()));
                add_assoc_stringl_ex(&a, "upos", 4, analysis.upos.c_str(),
                                     static_cast<int>(analysis.upos.size()));
                zval featuresZ;
                fillFeatures(&featuresZ, analysis.features);
                add_assoc_zval_ex(&a, "features", 8, &featuresZ);
                add_assoc_stringl_ex(&a, "source", 6, morphSourceName(analysis.fromDictionary),
                                     static_cast<int>(std::strlen(morphSourceName(analysis.fromDictionary))));
                add_next_index_zval(&analysesZ, &a);
            }
            add_assoc_zval_ex(&row, "analyses", 8, &analysesZ);
            add_next_index_zval(return_value, &row);
        }
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendInflectorGenerate(INTERNAL_FUNCTION_PARAMETERS) {
    zval *lemmaZ;
    zval *featuresZ = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(lemmaZ)
        Z_PARAM_OPTIONAL
        Z_PARAM_ZVAL(featuresZ)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto state = inflectorState(backend);
        if (state == nullptr || state->engine == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "generate() needs a loaded object");
        }
        if (Z_TYPE_P(lemmaZ) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "lemma must be a string");
        }
        const std::string lemmaStr(Z_STRVAL_P(lemmaZ), Z_STRLEN_P(lemmaZ));
        if (ortt::validateUtf8(lemmaStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "lemma is not well-formed UTF-8");
        }

        const auto features = inflectorParseFeatures(featuresZ);
        const auto request = morph::requestForFeatures(features);
        if (!request.has_value()) {
            throw ortt::TextError(
                ortt::TextErrorCode::FeatureUnavailable,
                features.empty() ? "generate() needs a feature set that names an English slot"
                                 : "the feature combination names no English slot");
        }

        backend->state().admitRun();
        admitted = true;

        std::vector<std::string> forms;
        if (request->identity) {
            if (!morph::isRegularAlphabet(morph::asciiLower(lemmaStr))) {
                throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                      "lemma must be ASCII letters with optional internal hyphens, got \"" +
                                          lemmaStr + "\"");
            }
            forms.push_back(lemmaStr);
        } else {
            forms = state->engine->generate(lemmaStr, request->pos, request->slot);
        }

        array_init(return_value);
        for (const std::string &form : forms) {
            add_next_index_stringl(return_value, form.c_str(), static_cast<int>(form.size()));
        }
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendInflectorParadigm(INTERNAL_FUNCTION_PARAMETERS) {
    zval *lemmaZ;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(lemmaZ)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = ruleBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto state = inflectorState(backend);
        if (state == nullptr || state->engine == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "paradigm() needs a loaded object");
        }
        if (Z_TYPE_P(lemmaZ) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "lemma must be a string");
        }
        const std::string lemmaStr(Z_STRVAL_P(lemmaZ), Z_STRLEN_P(lemmaZ));
        if (ortt::validateUtf8(lemmaStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "lemma is not well-formed UTF-8");
        }

        backend->state().admitRun();
        admitted = true;

        const auto entries = state->engine->paradigm(lemmaStr);
        array_init(return_value);
        for (const morph::ParadigmEntry &entry : entries) {
            zval e;
            array_init(&e);
            add_assoc_stringl_ex(&e, "pos", 3, entry.upos.c_str(), static_cast<int>(entry.upos.size()));
            add_assoc_stringl_ex(&e, "basis", 5, morphSourceName(entry.fromDictionary),
                                 static_cast<int>(std::strlen(morphSourceName(entry.fromDictionary))));

            zval forms;
            array_init(&forms);
            for (const morph::ParadigmForm &form : entry.forms) {
                zval f;
                array_init(&f);
                add_assoc_stringl_ex(&f, "form", 4, form.form.c_str(),
                                     static_cast<int>(form.form.size()));
                zval featuresZ;
                fillFeatures(&featuresZ, form.features);
                add_assoc_zval_ex(&f, "features", 8, &featuresZ);
                add_assoc_stringl_ex(&f, "source", 6, morphSourceName(form.fromDictionary),
                                     static_cast<int>(std::strlen(morphSourceName(form.fromDictionary))));
                add_next_index_zval(&forms, &f);
            }
            add_assoc_zval_ex(&e, "forms", 5, &forms);
            add_next_index_zval(return_value, &e);
        }
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendInflectorUnload(INTERNAL_FUNCTION_PARAMETERS) {
    ortt::ModelBackend *backend = ruleBackend(getThis(), false);
    if (backend == nullptr) return;
    try {
        if (backend->state().beginUnload()) {
            backend->clearEngine();
            backend->state().finishUnload();
        }
    } catch (...) {
        backend->state().rollbackUnload();
        convertCppException();
    }
}

/* ---- Model *Ids() entry points ----------------------------------------
 * The batch is parsed and validated here (strict contract), then handed to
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
    zend_long n = Z_LVAL_P(v);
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

static std::string prefixForKind(const ortt::BackendContract &contract, const std::string &kind) {
    if (kind.empty()) return contract.prefixDefault;
    if (kind == "query") return contract.prefixQuery.empty() ? contract.prefixDefault : contract.prefixQuery;
    if (kind == "passage") return contract.prefixPassage.empty() ? contract.prefixDefault : contract.prefixPassage;
    throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "kind must be query or passage");
}

static std::string kindFromOptions(HashTable *options, const char *key) {
    if (options == nullptr) return {};
    zval *v = zend_hash_str_find(options, key, std::strlen(key));
    if (v == nullptr || Z_ISUNDEF_P(v) || Z_TYPE_P(v) != IS_STRING) return {};
    return std::string(Z_STRVAL_P(v), Z_STRLEN_P(v));
}

std::string optionPrefix(const ortt::BackendContract &contract, HashTable *options) {
    return prefixForKind(contract, kindFromOptions(options, "kind"));
}

void validateReferences(const std::vector<std::string> &references) {
    if (references.empty()) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "references must hold at least one candidate");
    }
    for (size_t i = 0; i < references.size(); ++i) {
        if (ortt::isBlankText(references[i])) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "references[" + std::to_string(i) + "] is empty or whitespace");
        }
    }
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

ortt::PairTruncationPolicy matchPolicyFromConfig(HashTable *ht) {
    zval *v = zend_hash_str_find(ht, "truncationPolicy", sizeof("truncationPolicy") - 1);
    if (v == nullptr || Z_ISUNDEF_P(v)) return ortt::PairTruncationPolicy::TruncateAnswer;
    if (Z_TYPE_P(v) != IS_STRING) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "truncationPolicy must be a string");
    }
    bool ok = false;
    const auto policy = ortt::policyFromString(std::string_view(Z_STRVAL_P(v), Z_STRLEN_P(v)), &ok);
    if (!ok) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                              "truncationPolicy must be one of truncate-answer, truncate-longest, error");
    }
    return policy;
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

void fillDependency(zval *returnValue, const std::vector<std::vector<ortt::DependencyTree>> &rows) {
    array_init(returnValue);
    for (const auto &sentences : rows) {
        zval sentencesZv;
        array_init(&sentencesZv);
        for (const auto &tree : sentences) {
            zval tokensZv;
            array_init(&tokensZv);
            for (const auto &tok : tree.tokens) {
                zval item;
                array_init(&item);
                add_assoc_long_ex(&item, "index", 5, tok.index);
                add_assoc_stringl_ex(&item, "text", 4, tok.text.c_str(), tok.text.size());
                add_assoc_long_ex(&item, "start", 5, tok.start);
                add_assoc_long_ex(&item, "end", 3, tok.end);
                add_assoc_long_ex(&item, "head", 4, tok.head);
                add_assoc_stringl_ex(&item, "deprel", 6, tok.deprel.c_str(), tok.deprel.size());
                if (tok.upos.has_value()) {
                    add_assoc_stringl_ex(&item, "upos", 4, tok.upos->c_str(), tok.upos->size());
                }
                add_next_index_zval(&tokensZv, &item);
            }
            add_next_index_zval(&sentencesZv, &tokensZv);
        }
        add_next_index_zval(returnValue, &sentencesZv);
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
                     const ortt::MatchThresholds &thresholds,
                     ortt::PairTruncationPolicy policy,
                     std::string_view nliDigest, std::string_view tokenizerDigest) {
    array_init(returnValue);
    add_assoc_stringl_ex(returnValue, "label", 5, decision.label.c_str(), decision.label.size());
    add_assoc_double_ex(returnValue, "score", 5, decision.score);
    add_assoc_stringl_ex(returnValue, "algorithm", 9, "match-v1", 8);
    if (decision.bestIndex >= 0) {
        add_assoc_long_ex(returnValue, "bestReferenceIndex", 18, decision.bestIndex);
    }

    zval truncationZv;
    array_init(&truncationZv);
    add_assoc_bool_ex(&truncationZv, "answer", 6, decision.answerTruncated);
    add_assoc_bool_ex(&truncationZv, "reference", 9, decision.referenceTruncated);
    add_assoc_zval_ex(returnValue, "truncation", 10, &truncationZv);
    const char *policyText = ortt::toString(policy);
    add_assoc_stringl_ex(returnValue, "truncationPolicy", 16, policyText, std::strlen(policyText));

    zval thresholdsZv;
    array_init(&thresholdsZv);
    add_assoc_double_ex(&thresholdsZv, "contradiction", 13, thresholds.contradiction);
    add_assoc_double_ex(&thresholdsZv, "equivalent", 10, thresholds.equivalent);
    add_assoc_double_ex(&thresholdsZv, "partial", 7, thresholds.partial);
    add_assoc_stringl_ex(&thresholdsZv, "source", 6, thresholds.source, std::strlen(thresholds.source));
    add_assoc_zval_ex(returnValue, "thresholds", 10, &thresholdsZv);

    zval provenanceZv;
    array_init(&provenanceZv);
    add_assoc_stringl_ex(&provenanceZv, "catalogId", 9, "", 0);
    add_assoc_stringl_ex(&provenanceZv, "catalogEntryDigest", 18, "", 0);
    add_assoc_long_ex(&provenanceZv, "catalogEntryDigestVersion", 25, 0);
    add_assoc_stringl_ex(&provenanceZv, "nliArtifactDigest", 17,
                         std::string(nliDigest).c_str(), nliDigest.size());
    add_assoc_stringl_ex(&provenanceZv, "tokenizerDigest", 15,
                         std::string(tokenizerDigest).c_str(), tokenizerDigest.size());
    add_assoc_zval_ex(returnValue, "provenance", 10, &provenanceZv);

    zval perReference;
    array_init(&perReference);
    for (const auto &verdict : decision.perReference) {
        zval item;
        array_init(&item);
        add_assoc_long_ex(&item, "index", 5, verdict.index);
        add_assoc_double_ex(&item, "entailment", 10, verdict.entailment);
        add_assoc_double_ex(&item, "contradiction", 13, verdict.contradiction);
        add_assoc_double_ex(&item, "score", 5, verdict.score);
        zval itemTrunc;
        array_init(&itemTrunc);
        add_assoc_bool_ex(&itemTrunc, "answer", 6, verdict.answerTruncated);
        add_assoc_bool_ex(&itemTrunc, "reference", 9, verdict.referenceTruncated);
        add_assoc_zval_ex(&item, "truncation", 10, &itemTrunc);
        add_next_index_zval(&perReference, &item);
    }
    add_assoc_zval_ex(returnValue, "perReference", 12, &perReference);
}

/* Shared admission + batch parse; `backend` is assigned before any batch
 * validation so the catch path can always release the in-flight reservation. */
static std::shared_ptr<TokenizerState> modelTokenizerState(ortt::ModelBackend *backend) {
    if (backend == nullptr) return nullptr;
    auto state = std::static_pointer_cast<TokenizerState>(backend->engine());
    if (state == nullptr || state->adapter == nullptr) return nullptr;
    return state;
}

// Encode `texts` with the injected tokenizer and pad the rows into a rectangle.
// Mask marks real tokens; word-level tasks keep wordIds, offsets and the original
// texts. A batch that needs padding but declares no pad token id is refused.
static ortt::IdBatch buildTextBatch(const ortt::TokenizerAdapter &adapter,
                                    const ortt::BackendContract &contract,
                                    const std::vector<std::string> &texts,
                                    const std::string &prefix, bool requireWordLevel) {
    if (texts.empty()) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "texts must hold at least one string");
    }
    if (texts.size() > contract.maxBatchSize) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "texts exceed maxBatchSize");
    }

    std::vector<ortt::TokenizedSequence> sequences;
    sequences.reserve(texts.size());
    size_t widest = 0;
    for (const std::string &text : texts) {
        ortt::TokenizedSequence seq;
        const std::string full = prefix.empty() ? text : prefix + text;
        throwTokenizerError(adapter.encode(full, true, seq));
        if (contract.maxSequenceLength != 0 && seq.ids.size() > contract.maxSequenceLength) {
            throw ortt::TextError(ortt::TextErrorCode::InputTooLong, "text exceeds maxSequenceLength");
        }
        widest = std::max(widest, seq.ids.size());
        sequences.push_back(std::move(seq));
    }

    ortt::IdBatch batch;
    batch.batchSize = sequences.size();
    batch.seqLength = widest;
    batch.hasMask = true;
    batch.hasTypeIds = false;

    const bool needsPad = widest > 0 &&
        std::any_of(sequences.begin(), sequences.end(),
                    [&](const ortt::TokenizedSequence &s) { return s.ids.size() < widest; });
    if (needsPad && !contract.hasPadToken) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                              "padding.tokenId is required to pad the batch");
    }

    batch.ids.resize(batch.batchSize, std::vector<int32_t>(widest, contract.padTokenId));
    batch.mask.resize(batch.batchSize, std::vector<uint8_t>(widest, 0));
    if (requireWordLevel) {
        batch.hasWordIds = true;
        batch.hasOffsets = true;
        batch.hasTexts = true;
        batch.texts = texts;
        batch.wordIds.resize(batch.batchSize, std::vector<int32_t>(widest, -1));
        batch.offsets.resize(batch.batchSize, std::vector<ortt::Utf16Span>(widest, {-1, -1}));
    }

    for (size_t row = 0; row < sequences.size(); ++row) {
        const auto &s = sequences[row];
        for (size_t i = 0; i < s.ids.size(); ++i) {
            batch.ids[row][i] = s.ids[i];
            batch.mask[row][i] = 1;
        }
        if (requireWordLevel) {
            for (size_t i = 0; i < s.wordIds.size(); ++i) {
                batch.wordIds[row][i] = s.wordIds[i];
                batch.offsets[row][i] = s.offsets[i];
            }
        }
    }
    return batch;
}

// Pair entry: encode each (left, right) pair and pad to the rectangle. typeIds
// come from the pair encoding; pad positions carry a 0 type id.
static ortt::IdBatch buildPairBatch(const ortt::TokenizerAdapter &adapter,
                                    const ortt::BackendContract &contract,
                                    const std::vector<std::pair<std::string, std::string>> &pairs) {
    if (pairs.empty()) {
        throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "pairs must hold at least one pair");
    }
    if (pairs.size() > contract.maxBatchSize) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "pairs exceed maxBatchSize");
    }

    std::vector<ortt::TokenizedPair> encoded;
    encoded.reserve(pairs.size());
    size_t widest = 0;
    for (const auto &pair : pairs) {
        ortt::TokenizedPair out;
        throwTokenizerError(adapter.encodePair(pair.first, pair.second, true, out));
        if (contract.maxSequenceLength != 0 && out.ids.size() > contract.maxSequenceLength) {
            throw ortt::TextError(ortt::TextErrorCode::InputTooLong, "pair exceeds maxSequenceLength");
        }
        widest = std::max(widest, out.ids.size());
        encoded.push_back(std::move(out));
    }

    ortt::IdBatch batch;
    batch.batchSize = encoded.size();
    batch.seqLength = widest;
    batch.hasMask = true;
    batch.hasTypeIds = true;

    const bool needsPad = widest > 0 &&
        std::any_of(encoded.begin(), encoded.end(),
                    [&](const ortt::TokenizedPair &p) { return p.ids.size() < widest; });
    if (needsPad && !contract.hasPadToken) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                              "padding.tokenId is required to pad the batch");
    }

    batch.ids.resize(batch.batchSize, std::vector<int32_t>(widest, contract.padTokenId));
    batch.mask.resize(batch.batchSize, std::vector<uint8_t>(widest, 0));
    batch.typeIds.resize(batch.batchSize, std::vector<int32_t>(widest, 0));

    for (size_t row = 0; row < encoded.size(); ++row) {
        const auto &p = encoded[row];
        for (size_t i = 0; i < p.ids.size(); ++i) {
            batch.ids[row][i] = p.ids[i];
            batch.mask[row][i] = 1;
            batch.typeIds[row][i] = p.typeIds[i];
        }
    }
    return batch;
}

struct EncodedSide {
    std::string text;
    ortt::TokenizedSequence sequence;
};

static EncodedSide encodeMatcherSide(const ortt::TokenizerAdapter &adapter, std::string_view text) {
    EncodedSide side;
    side.text.assign(text);
    throwTokenizerError(adapter.encodeProbe(text, false, side.sequence));
    return side;
}

// Cut on a token boundary without decoding: the last kept token's offset ends at
// a UTF-16 index, mapped back to a byte position against the original text.
static std::string sliceMatcherTokens(const EncodedSide &side, std::size_t tokens) {
    if (side.sequence.ids.size() <= tokens) return side.text;
    if (tokens == 0 || side.sequence.offsets.size() < tokens) {
        throw ortt::TextError(ortt::TextErrorCode::ModelContractMismatch,
                              "tokenizer offsets do not cover the tokens being kept");
    }
    const int32_t end = side.sequence.offsets[tokens - 1].end;
    if (end <= 0) {
        throw ortt::TextError(ortt::TextErrorCode::ModelContractMismatch,
                              "kept tokens carry no span");
    }
    ortt::Utf16ByteIndex index(side.text);
    return std::string(index.slice(0, end));
}

// Content budget = window minus the pair template's special tokens, measured
// from a probe rather than assumed, because the template differs per checkpoint.
static std::size_t matcherContentBudget(const ortt::TokenizerAdapter &adapter,
                                       const ortt::BackendContract &contract) {
    if (contract.maxSequenceLength == 0) return std::numeric_limits<std::size_t>::max() / 4;
    ortt::TokenizedSequence left, right;
    ortt::TokenizedPair probe;
    ortt::TokenizerAdapter::ProbeTruncationGuard guard(adapter);
    if (!guard.ok()) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                              "could not disable truncation for pair-budget probe");
    }
    throwTokenizerError(guard.encode("x", false, left));
    throwTokenizerError(guard.encode("y", false, right));
    throwTokenizerError(guard.encodePair("x", "y", true, probe));
    if (!guard.restore()) {
        throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                              "could not restore truncation after pair-budget probe");
    }
    const std::size_t content = left.ids.size() + right.ids.size();
    const std::size_t specials = probe.ids.size() > content ? probe.ids.size() - content : 0;
    return contract.maxSequenceLength > specials ? contract.maxSequenceLength - specials : 0;
}

// One budget per (reference, answer), used by both directions. Produces the cut
// forward/backward pair texts and the per-reference truncation flags.
static void prepareMatcherPairs(const ortt::TokenizerAdapter &adapter,
                                const ortt::BackendContract &contract,
                                ortt::PairTruncationPolicy policy,
                                const std::string &answer,
                                const std::vector<std::string> &references,
                                std::vector<std::pair<std::string, std::string>> &pairs,
                                std::vector<ortt::PairBudget> &budgets) {
    const std::size_t budget = matcherContentBudget(adapter, contract);
    const EncodedSide answerSide = encodeMatcherSide(adapter, answer);
    pairs.reserve(references.size() * 2);
    budgets.reserve(references.size());
    for (size_t i = 0; i < references.size(); ++i) {
        const EncodedSide refSide = encodeMatcherSide(adapter, references[i]);
        const auto allocated = ortt::allocatePair(policy, refSide.sequence.ids.size(),
                                                  answerSide.sequence.ids.size(), budget);
        if (!allocated.has_value()) {
            throw ortt::TextError(ortt::TextErrorCode::InputTooLong,
                                  "reference " + std::to_string(i) +
                                  " plus the pair template leaves no room under policy '" +
                                  ortt::toString(policy) + "'");
        }
        const ortt::PairBudget &b = *allocated;
        const std::string cutReference = sliceMatcherTokens(refSide, b.reference);
        const std::string cutAnswer = sliceMatcherTokens(answerSide, b.answer);
        pairs.emplace_back(cutReference, cutAnswer);
        pairs.emplace_back(cutAnswer, cutReference);
        budgets.push_back(b);
    }
}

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

static void ZEND_FASTCALL zendEncoderEncodeIds(INTERNAL_FUNCTION_PARAMETERS) {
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

static void ZEND_FASTCALL zendClassifierClassifyIds(INTERNAL_FUNCTION_PARAMETERS) {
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

static void ZEND_FASTCALL zendNerExtractIds(INTERNAL_FUNCTION_PARAMETERS) {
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

static void ZEND_FASTCALL zendPosTagIds(INTERNAL_FUNCTION_PARAMETERS) {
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

static void ZEND_FASTCALL zendRerankerRerankIds(INTERNAL_FUNCTION_PARAMETERS) {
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
static void ZEND_FASTCALL zendGrammarCheckIds(INTERNAL_FUNCTION_PARAMETERS) {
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
static void ZEND_FASTCALL zendMatcherMatchIds(INTERNAL_FUNCTION_PARAMETERS) {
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
        fillMatchResult(return_value, decision, thresholds, backend->matchPolicy(),
                        backend->nliArtifactDigest(), backend->tokenizerDigest());
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

/* ---- Text entries: encode through the injected tokenizer, then reuse the run
 * path that the *Ids() handlers feed. A model loaded without a tokenizer still
 * only exposes its *Ids() entry. */

static void ZEND_FASTCALL zendEncoderEncode(INTERNAL_FUNCTION_PARAMETERS) {
    zval *texts;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(texts)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto state = modelTokenizerState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "text entry needs a loaded tokenizer");
        }
        backend->state().admitRun();
        admitted = true;
        auto list = ortt::parseStringList(texts, "texts");
        const auto &contract = backend->contract();
        HashTable *opt = options != nullptr ? Z_ARRVAL_P(options) : nullptr;
        ortt::IdBatch b = buildTextBatch(*state->adapter, contract, list, optionPrefix(contract, opt), false);
        auto out = ortt::runEncoder(backend->sessionRef(), contract, b);
        fillEmbedding(return_value, out);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendEncoderSimilarity(INTERNAL_FUNCTION_PARAMETERS) {
    zval *a;
    zval *b;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(a)
        Z_PARAM_ZVAL(b)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto state = modelTokenizerState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "text entry needs a loaded tokenizer");
        }
        if (Z_TYPE_P(a) != IS_STRING || Z_TYPE_P(b) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "similarity() needs two strings");
        }
        std::string aStr(Z_STRVAL_P(a), Z_STRLEN_P(a));
        std::string bStr(Z_STRVAL_P(b), Z_STRLEN_P(b));
        if (ortt::validateUtf8(aStr) != ortt::OffsetMapStatus::Ok ||
            ortt::validateUtf8(bStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }

        const auto &contract = backend->contract();
        if (contract.maxBatchSize < 2) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "similarity() needs a model that accepts a batch of two");
        }
        HashTable *opt = options != nullptr ? Z_ARRVAL_P(options) : nullptr;
        const std::string prefixA = prefixForKind(contract, kindFromOptions(opt, "kindA"));
        const std::string prefixB = prefixForKind(contract, kindFromOptions(opt, "kindB"));
        const std::string rowA = prefixA.empty() ? aStr : prefixA + aStr;
        const std::string rowB = prefixB.empty() ? bStr : prefixB + bStr;

        backend->state().admitRun();
        admitted = true;
        ortt::IdBatch batch =
            buildTextBatch(*state->adapter, contract, {rowA, rowB}, std::string(), false);
        auto out = ortt::runEncoder(backend->sessionRef(), contract, batch);
        if (out.rows.size() < 2) {
            throw ortt::TextError(ortt::TextErrorCode::InferenceFailed,
                                  "the model did not return both rows");
        }
        const double score =
            ortt::cosineSimilarity(out.rows[0].data(), out.rows[1].data(), out.dimension);
        backend->state().releaseRun();
        admitted = false;
        RETURN_DOUBLE(score);
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendClassifierClassify(INTERNAL_FUNCTION_PARAMETERS) {
    zval *texts;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(texts)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto state = modelTokenizerState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "text entry needs a loaded tokenizer");
        }
        backend->state().admitRun();
        admitted = true;
        auto list = ortt::parseStringList(texts, "texts");
        const auto &contract = backend->contract();
        HashTable *opt = options != nullptr ? Z_ARRVAL_P(options) : nullptr;
        const size_t topK = optionTopK(opt, 1);
        const bool all = optionAll(opt);
        ortt::IdBatch b = buildTextBatch(*state->adapter, contract, list, optionPrefix(contract, opt), false);
        auto rows = ortt::runClassifier(backend->sessionRef(), contract, b, topK, all);
        fillClassify(return_value, rows);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendNerExtractEntities(INTERNAL_FUNCTION_PARAMETERS) {
    zval *texts;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ARRAY(texts)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto state = modelTokenizerState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "text entry needs a loaded tokenizer");
        }
        backend->state().admitRun();
        admitted = true;
        auto list = ortt::parseStringList(texts, "texts");
        const auto &contract = backend->contract();
        HashTable *opt = options != nullptr ? Z_ARRVAL_P(options) : nullptr;
        ortt::BackendContract mutableContract = contract;
        mutableContract.aggregation = optionAggregation(opt, mutableContract.aggregation);
        ortt::IdBatch b = buildTextBatch(*state->adapter, mutableContract, list, optionPrefix(contract, opt), true);
        auto rows = ortt::runNer(backend->sessionRef(), mutableContract, b);
        fillNer(return_value, rows);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendPosTag(INTERNAL_FUNCTION_PARAMETERS) {
    zval *texts;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(texts)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto state = modelTokenizerState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "text entry needs a loaded tokenizer");
        }
        backend->state().admitRun();
        admitted = true;
        auto list = ortt::parseStringList(texts, "texts");
        const auto &contract = backend->contract();
        ortt::IdBatch b = buildTextBatch(*state->adapter, contract, list, contract.prefixDefault, true);
        auto rows = ortt::runPos(backend->sessionRef(), contract, b);
        const char *tagset = contract.tagset == ortt::PosScheme::Penn ? "penn" : "ud";
        fillPos(return_value, rows, tagset);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendParserParse(INTERNAL_FUNCTION_PARAMETERS) {
    zval *texts;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(texts)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto state = modelTokenizerState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "parse entry needs a loaded tokenizer");
        }
        backend->state().admitRun();
        admitted = true;
        auto list = ortt::parseStringList(texts, "texts");
        const auto &contract = backend->contract();
        ortt::DependencyLabelSet labels;
        labels.deprel = contract.id2deprel;
        labels.upos = contract.id2upos;
        auto trees = ortt::runDependencyParser(backend->sessionRef(), contract, labels,
                                              *state->adapter, list);
        fillDependency(return_value, trees);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

namespace {
const char *kPunctMark[] = {"", ",", ".", "?", "!"};

struct PunctEdit {
    int32_t position = 0;   // mark insertion point (word end), UTF-16 units
    int32_t start = 0;      // word start, UTF-16 units, capitalize anchor
    std::string mark;
    std::string label;
    bool capitalize = false;
};
}  // namespace

void fillPunctuation(zval *returnValue,
                     const std::vector<std::vector<ortt::WordPrediction>> &rows,
                     const std::string &source, bool compound) {
    std::vector<PunctEdit> edits;
    std::vector<ortt::PunctAssemblyEdit> assemblyEdits;
    if (!rows.empty()) {
        for (const auto &word : rows[0]) {
            PunctEdit edit;
            edit.start = word.start;
            edit.position = word.end;
            edit.label = word.label;
            if (compound) {
                edit.mark = word.mark;
                edit.capitalize = word.capitalize;
                if (edit.mark.empty() && !edit.capitalize) continue;
            } else {
                if (word.labelId <= 0) continue;  // none carries no punctuation
                edit.mark = kPunctMark[word.labelId];
            }
            ortt::PunctAssemblyEdit assembly;
            assembly.start = edit.start;
            assembly.position = edit.position;
            assembly.mark = edit.mark;
            assembly.capitalize = edit.capitalize;
            assemblyEdits.push_back(assembly);
            edits.push_back(std::move(edit));
        }
    }
    std::stable_sort(edits.begin(), edits.end(),
                     [](const PunctEdit &a, const PunctEdit &b) { return a.position < b.position; });

    const std::string text = ortt::assemblePunctuationText(source, assemblyEdits);

    array_init(returnValue);
    add_assoc_stringl_ex(returnValue, "text", 4, text.c_str(), text.size());
    zval editArr;
    array_init(&editArr);
    for (const auto &edit : edits) {
        zval item;
        array_init(&item);
        add_assoc_long_ex(&item, "position", 8, edit.position);
        add_assoc_stringl_ex(&item, "text", 4, edit.mark.c_str(), edit.mark.size());
        add_assoc_stringl_ex(&item, "label", 5, edit.label.c_str(), edit.label.size());
        if (compound) {
            add_assoc_bool_ex(&item, "capitalize", 10, edit.capitalize ? 1 : 0);
        }
        add_next_index_zval(&editArr, &item);
    }
    add_assoc_zval_ex(returnValue, "edits", 5, &editArr);
}

static void ZEND_FASTCALL zendPunctuatorRestore(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(text)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto state = modelTokenizerState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "restore entry needs a loaded tokenizer");
        }
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        const std::string source(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(source) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        backend->state().admitRun();
        admitted = true;
        const auto &contract = backend->contract();
        std::vector<std::string> list{source};
        ortt::IdBatch batch =
            buildTextBatch(*state->adapter, contract, list, contract.prefixDefault, true);
        auto rows = ortt::runPunctuator(backend->sessionRef(), contract, batch);
        fillPunctuation(return_value, rows, source, contract.punctLabelMap.empty());
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static zend_result rewriterLoad(zval *object, HashTable *config) {
    ortt::ModelBackend *backend = modelBackend(object, true);
    bool claimed = false;
    try {
        backend->state().claimLoad();
        claimed = true;
        backend->setTask("rewrite");

        zval configZv;
        ZVAL_ARR(&configZv, config);
        ortt::BackendContract contract =
            ortt::parseBackendContract(&configZv, ortt::TaskKind::Rewrite);

        zval *encZ = zend_hash_str_find(config, "encoder", sizeof("encoder") - 1);
        zval *decZ = zend_hash_str_find(config, "decoder", sizeof("decoder") - 1);
        if (encZ == nullptr || Z_ISUNDEF_P(encZ)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "encoder session is required: the caller supplies a valid core Session");
        }
        if (decZ == nullptr || Z_ISUNDEF_P(decZ)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "decoder session is required: the caller supplies a valid core Session");
        }
        std::string encErr, decErr;
        if (ortt::resolveSession(encZ, encErr) == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed,
                                  "encoder session is not a valid core session: " +
                                      (encErr.empty() ? "unresolvable" : encErr));
        }
        if (ortt::resolveSession(decZ, decErr) == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::ModelLoadFailed,
                                  "decoder session is not a valid core session: " +
                                      (decErr.empty() ? "unresolvable" : decErr));
        }

        zval *tokZ = zend_hash_str_find(config, "tokenizer", sizeof("tokenizer") - 1);
        if (tokZ == nullptr || Z_ISUNDEF_P(tokZ) || Z_TYPE_P(tokZ) != IS_OBJECT ||
            !instanceof_function(Z_OBJCE_P(tokZ), tokenizer_ce)) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid,
                                  "tokenizer must be a loaded Tokenizer instance");
        }
        ortt::ModelBackend *tokBackend = ruleBackend(tokZ, false);
        auto tokState = modelTokenizerState(tokBackend);
        if (tokState == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "tokenizer is not loaded");
        }

        ortt::Seq2SeqLimits limits;
        limits.ids.decoderStart = contract.decoderStart;
        limits.ids.eos = contract.eos;
        limits.ids.pad = contract.pad;
        limits.vocabSize = contract.vocabSize;
        limits.maxSourceTokens = contract.maxSequenceLength;
        limits.maxNewTokens = contract.maxNewTokens;
        limits.memoryBudgetBytes = contract.memoryBudgetBytes;
        limits.encoderHiddenName = contract.encoderHiddenOutput;
        limits.decoderLogitsName = contract.decoderLogitsOutput;
        auto engine = std::make_shared<ortt::Seq2SeqEngine>(encZ, decZ, limits);

        auto session = std::make_shared<RewriteSession>();
        session->tokenizer = tokState;
        session->engine = engine;
        session->config.promptPrefix = contract.promptPrefix;
        session->config.appendSourceEos = true;
        session->config.sourceEosId = contract.eos;

        backend->setContract(std::move(contract));
        backend->setEngine(session);

        const char *detail = "rewriter";
        if (zval *model = zend_hash_str_find(config, "model", sizeof("model") - 1);
            model != nullptr && Z_TYPE_P(model) == IS_STRING) {
            detail = Z_STRVAL_P(model);
        }
        backend->registry().setCore(ortt::coreApiValid() ? ortt::CoreDimension::Available
                                                         : ortt::CoreDimension::Missing);
        backend->registry().setSessionLoaded(true);
        backend->registry().setAsset(ortt::AssetState::Provided, detail);
        backend->registry().setContract(ortt::ContractDimension::Matched);
        backend->state().finishLoad();
    } catch (...) {
        if (claimed) {
            backend->state().failLoad();
            backend->clearEngine();
        }
        convertCppException();
    }
    return SUCCESS;
}

static void ZEND_FASTCALL zendRewriterLoad(INTERNAL_FUNCTION_PARAMETERS) {
    zval *config;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(config)
    ZEND_PARSE_PARAMETERS_END();
    rewriterLoad(getThis(), Z_ARRVAL_P(config));
}

static void ZEND_FASTCALL zendRewriterRewrite(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(text)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto session = backend == nullptr ? nullptr
                                          : std::static_pointer_cast<RewriteSession>(backend->engine());
        if (session == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "load() has not completed");
        }
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        const std::string source(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(source) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        backend->state().admitRun();
        admitted = true;

        auto result = ortt::rewriteSentence(*session->engine, *session->tokenizer->adapter,
                                            session->config, source);
        const char *guard = result.guard == ortt::RewriteOutputGuard::TrailingEllipsis
                                ? "trailing-ellipsis"
                                : "none";
        array_init(return_value);
        add_assoc_stringl_ex(return_value, "text", 4, result.text.c_str(), result.text.size());
        add_assoc_bool(return_value, "truncated", result.truncated);
        add_assoc_bool(return_value, "decodeFailed", result.decodeFailed);
        add_assoc_string(return_value, "guard", guard);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendGrammarCheck(INTERNAL_FUNCTION_PARAMETERS) {
    zval *text;    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(text)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto state = modelTokenizerState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "text entry needs a loaded tokenizer");
        }
        if (Z_TYPE_P(text) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "text must be a string");
        }
        const std::string textStr(Z_STRVAL_P(text), Z_STRLEN_P(text));
        if (ortt::validateUtf8(textStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        backend->state().admitRun();
        admitted = true;
        const auto &contract = backend->contract();
        ortt::IdBatch b = buildTextBatch(*state->adapter, contract, {textStr}, contract.prefixDefault, false);
        auto rows = ortt::runClassifier(backend->sessionRef(), contract, b, 1, false);
        fillClassify(return_value, rows);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendRerankerRerank(INTERNAL_FUNCTION_PARAMETERS) {
    zval *query;
    zval *documents;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(query)
        Z_PARAM_ARRAY(documents)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto state = modelTokenizerState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "text entry needs a loaded tokenizer");
        }
        if (Z_TYPE_P(query) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "query must be a string");
        }
        const std::string queryStr(Z_STRVAL_P(query), Z_STRLEN_P(query));
        auto docs = ortt::parseStringList(documents, "documents");
        const auto &contract = backend->contract();
        HashTable *opt = options != nullptr ? Z_ARRVAL_P(options) : nullptr;
        const size_t topK = optionTopK(opt, SIZE_MAX);
        const bool isProbability = contract.scoreMode != ortt::ScoreMode::Logit;

        if (docs.empty()) {
            fillRerank(return_value, {}, isProbability);
            return;
        }

        backend->state().admitRun();
        admitted = true;
        std::vector<std::pair<std::string, std::string>> pairs;
        pairs.reserve(docs.size());
        for (const auto &doc : docs) {
            pairs.emplace_back(queryStr, doc);
        }
        ortt::IdBatch b = buildPairBatch(*state->adapter, contract, pairs);
        auto ranked = ortt::runReranker(backend->sessionRef(), contract, b, topK);
        fillRerank(return_value, ranked, isProbability);
        backend->state().releaseRun();
    } catch (...) {
        if (backend != nullptr && admitted) backend->state().releaseRun();
        convertCppException();
    }
}

static void ZEND_FASTCALL zendMatcherSetReferences(INTERNAL_FUNCTION_PARAMETERS) {
    zval *references;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(references)
    ZEND_PARSE_PARAMETERS_END();

    try {
        ortt::ModelBackend *backend = modelBackend(getThis(), false);
        if (backend == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "the object is not loaded");
        }
        auto list = ortt::parseStringList(references, "references");
        validateReferences(list);
        for (const auto &reference : list) {
            if (ortt::validateUtf8(reference) != ortt::OffsetMapStatus::Ok) {
                throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput,
                                      "references is not well-formed UTF-8");
            }
        }
        backend->setReferences(std::move(list));
    } catch (...) {
        convertCppException();
    }
}

static void ZEND_FASTCALL zendMatcherMatch(INTERNAL_FUNCTION_PARAMETERS) {
    zval *answer;
    zval *options = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_ZVAL(answer)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY(options)
    ZEND_PARSE_PARAMETERS_END();

    ortt::ModelBackend *backend = nullptr;
    bool admitted = false;
    try {
        backend = modelBackend(getThis(), false);
        auto state = modelTokenizerState(backend);
        if (state == nullptr) {
            throw ortt::TextError(ortt::TextErrorCode::NotLoaded, "text entry needs a loaded tokenizer");
        }
        if (Z_TYPE_P(answer) != IS_STRING) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidInput, "answer must be a string");
        }
        const std::string answerStr(Z_STRVAL_P(answer), Z_STRLEN_P(answer));
        if (ortt::validateUtf8(answerStr) != ortt::OffsetMapStatus::Ok) {
            throw ortt::TextError(ortt::TextErrorCode::InvalidUnicodeInput, "answer is not well-formed UTF-8");
        }
        const auto &contract = backend->contract();
        HashTable *opt = options != nullptr ? Z_ARRVAL_P(options) : nullptr;
        const ortt::MatchThresholds thresholds = optionMatchThresholds(opt);

        const auto references = backend->references();
        if (references.empty()) {
            throw ortt::TextError(ortt::TextErrorCode::ConfigInvalid, "references are required for match()");
        }

        backend->state().admitRun();
        admitted = true;

        if (ortt::isBlankText(answerStr)) {
            ortt::MatchDecision decision;
            decision.label = "unrelated";
            fillMatchResult(return_value, decision, thresholds, backend->matchPolicy(),
                            backend->nliArtifactDigest(), backend->tokenizerDigest());
            backend->state().releaseRun();
            return;
        }

        std::vector<std::pair<std::string, std::string>> pairs;
        std::vector<ortt::PairBudget> budgets;
        prepareMatcherPairs(*state->adapter, contract, backend->matchPolicy(), answerStr,
                            references, pairs, budgets);

        ortt::IdBatch b = buildPairBatch(*state->adapter, contract, pairs);
        const ortt::MatchDecision decision =
            ortt::runNliMatcher(backend->sessionRef(), contract, b, thresholds, &budgets);
        fillMatchResult(return_value, decision, thresholds, backend->matchPolicy(),
                        backend->nliArtifactDigest(), backend->tokenizerDigest());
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

ZEND_BEGIN_ARG_INFO_EX(arginfo_text_segments_options, 0, 0, 2)
    ZEND_ARG_INFO(0, text)
    ZEND_ARG_INFO(0, segments)
    ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_text, 0, 0, 1)
    ZEND_ARG_INFO(0, text)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_texts, 0, 0, 1)
    ZEND_ARG_INFO(0, texts)
    ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_references, 0, 0, 1)
    ZEND_ARG_INFO(0, references)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_rerank, 0, 0, 2)
    ZEND_ARG_INFO(0, query)
    ZEND_ARG_INFO(0, documents)
    ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_generate, 0, 0, 1)
    ZEND_ARG_INFO(0, lemma)
    ZEND_ARG_INFO(0, features)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_similarity, 0, 0, 2)
    ZEND_ARG_INFO(0, a)
    ZEND_ARG_INFO(0, b)
    ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

/* ---- Capability report (static entry) ---------------------------------- */

static void capAddStr(zval *arr, const char *key, const std::string &value) {
    add_assoc_stringl_ex(arr, key, std::strlen(key), const_cast<char *>(value.c_str()), value.size());
}

static void capAddStrList(zval *arr, const char *key, const std::vector<std::string> &items) {
    zval list;
    array_init(&list);
    for (const std::string &item : items) add_next_index_stringl(&list, item.c_str(), item.size());
    add_assoc_zval_ex(arr, key, std::strlen(key), &list);
}

static void capAddFailure(zval *arr, const char *key,
                          const std::optional<ortt::capability::VerificationFailure> &failure) {
    if (!failure) {
        add_assoc_null_ex(arr, key, std::strlen(key));
        return;
    }
    zval fz;
    array_init(&fz);
    capAddStr(&fz, "code", failure->code);
    capAddStr(&fz, "assetUnit", failure->assetUnit);
    capAddStr(&fz, "message", failure->message);
    add_assoc_zval_ex(arr, key, std::strlen(key), &fz);
}

static void serializeCapabilities(zval *returnValue) {
    using namespace ortt::capability;
    array_init(returnValue);
    for (const ComponentState &component : describeCapabilities()) {
        zval cz;
        array_init(&cz);
        capAddStr(&cz, "component", component.component);
        add_assoc_stringl_ex(&cz, "status", 6,
                            const_cast<char *>(component.full() ? "full" : "partial"),
                            component.full() ? 4 : 7);
        if (component.indexRevision) {
            capAddStr(&cz, "indexRevision", *component.indexRevision);
        } else {
            add_assoc_null_ex(&cz, "indexRevision", 13);
        }

        zval langs;
        array_init(&langs);
        for (const LanguageState &lang : component.languages) {
            zval lz;
            array_init(&lz);
            capAddStr(&lz, "language", lang.language);

            zval assets;
            array_init(&assets);
            for (const UnitState &unit : lang.assets) {
                zval uz;
                array_init(&uz);
                capAddStr(&uz, "unit", unit.unit);
                capAddStrList(&uz, "serves", unit.serves);
                const char *avail = availabilityName(unit.availability);
                add_assoc_stringl_ex(&uz, "availability", 12, const_cast<char *>(avail), std::strlen(avail));
                const char *verif = verificationName(unit.verification);
                add_assoc_stringl_ex(&uz, "verification", 12, const_cast<char *>(verif), std::strlen(verif));
                capAddFailure(&uz, "verificationError", unit.failure);
                capAddStrList(&uz, "attributes", unit.attributes);
                add_next_index_zval(&assets, &uz);
            }
            add_assoc_zval_ex(&lz, "assets", 6, &assets);

            zval dims;
            array_init(&dims);
            for (const DimensionState &dim : lang.dimensions) {
                zval dz;
                array_init(&dz);
                capAddStr(&dz, "dimension", dim.dimension);
                const char *avail = availabilityName(dim.availability);
                add_assoc_stringl_ex(&dz, "availability", 12, const_cast<char *>(avail), std::strlen(avail));
                const char *verif = verificationName(dim.verification);
                add_assoc_stringl_ex(&dz, "verification", 12, const_cast<char *>(verif), std::strlen(verif));
                capAddFailure(&dz, "verificationError", dim.failure);
                add_next_index_zval(&dims, &dz);
            }
            add_assoc_zval_ex(&lz, "dimensions", 10, &dims);

            zval pending;
            array_init(&pending);
            for (const PendingDimension &p : lang.pending) {
                zval pz;
                array_init(&pz);
                capAddStr(&pz, "dimension", p.dimension);
                capAddStr(&pz, "kind", p.kind);
                capAddStr(&pz, "reason", p.reason);
                add_next_index_zval(&pending, &pz);
            }
            add_assoc_zval_ex(&lz, "pending", 7, &pending);

            capAddStrList(&lz, "analyzeFeatures", lang.analyzeFeatures);
            capAddStrList(&lz, "generateFeatures", lang.generateFeatures);
            capAddStrList(&lz, "paradigmFeatures", lang.paradigmFeatures);
            add_next_index_zval(&langs, &lz);
        }
        add_assoc_zval_ex(&cz, "languages", 9, &langs);
        add_next_index_zval(returnValue, &cz);
    }
}

static void ZEND_FASTCALL zendAvailableComponents(INTERNAL_FUNCTION_PARAMETERS) {
    try {
        array_init(return_value);
        for (const std::string &name : ortt::capability::availableComponents()) {
            add_next_index_stringl(return_value, name.c_str(), name.size());
        }
    } catch (...) {
        convertCppException();
    }
}

static void ZEND_FASTCALL zendCapabilities(INTERNAL_FUNCTION_PARAMETERS) {
    try {
        serializeCapabilities(return_value);
    } catch (...) {
        convertCppException();
    }
}

/* ---- Method tables ----------------------------------------------------- */

#define ARGC(arginfo) ((uint32_t)(sizeof(arginfo) / sizeof(zend_internal_arg_info) - 1))

#define MODEL_METHODS(load_handler, ids_handler, ids_name)                \
    {"load", load_handler, arginfo_load, ARGC(arginfo_load), 0},          \
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0}, \
    {"unload", zendModelUnload, arginfo_noargs, ARGC(arginfo_noargs), 0}, \
    {ids_name, ids_handler, arginfo_ids, ARGC(arginfo_ids), 0},

const zend_function_entry encoder_methods[] = {
    MODEL_METHODS(zendEncoderLoad, zendEncoderEncodeIds, "encodeIds")
    {"encode", zendEncoderEncode, arginfo_texts, ARGC(arginfo_texts), 0},
    {"similarity", zendEncoderSimilarity, arginfo_similarity, ARGC(arginfo_similarity), 0},
    PHP_FE_END
};
const zend_function_entry classifier_methods[] = {
    MODEL_METHODS(zendClassifierLoad, zendClassifierClassifyIds, "classifyIds")
    {"classify", zendClassifierClassify, arginfo_texts, ARGC(arginfo_texts), 0},
    PHP_FE_END
};
const zend_function_entry ner_methods[] = {
    MODEL_METHODS(zendNerLoad, zendNerExtractIds, "extractEntitiesIds")
    {"extractEntities", zendNerExtractEntities, arginfo_texts, ARGC(arginfo_texts), 0},
    PHP_FE_END
};
const zend_function_entry pos_methods[] = {
    MODEL_METHODS(zendPosLoad, zendPosTagIds, "tagIds")
    {"tag", zendPosTag, arginfo_texts, ARGC(arginfo_texts), 0},
    PHP_FE_END
};
const zend_function_entry reranker_methods[] = {
    {"load", zendRerankerLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendModelUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"rerankIds", zendRerankerRerankIds, arginfo_ids, ARGC(arginfo_ids), 0},
    {"rerank", zendRerankerRerank, arginfo_rerank, ARGC(arginfo_rerank), 0},
    PHP_FE_END
};
const zend_function_entry grammar_methods[] = {
    {"load", zendGrammarLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendModelUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"checkIds", zendGrammarCheckIds, arginfo_ids, ARGC(arginfo_ids), 0},
    {"check", zendGrammarCheck, arginfo_text, ARGC(arginfo_text), 0},
    PHP_FE_END
};
const zend_function_entry matcher_methods[] = {
    {"load", zendMatcherLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendModelUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"matchIds", zendMatcherMatchIds, arginfo_ids, ARGC(arginfo_ids), 0},
    {"setReferences", zendMatcherSetReferences, arginfo_references, ARGC(arginfo_references), 0},
    {"match", zendMatcherMatch, arginfo_text_options, ARGC(arginfo_text_options), 0},
    PHP_FE_END
};

const zend_function_entry parser_methods[] = {
    {"load", zendParserLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendModelUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"parse", zendParserParse, arginfo_texts, ARGC(arginfo_texts), 0},
    PHP_FE_END
};
const zend_function_entry punctuator_methods[] = {
    {"load", zendPunctuatorLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendModelUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"restore", zendPunctuatorRestore, arginfo_text, ARGC(arginfo_text), 0},
    PHP_FE_END
};

const zend_function_entry rewriter_methods[] = {
    {"load", zendRewriterLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendModelIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendModelUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"rewrite", zendRewriterRewrite, arginfo_text, ARGC(arginfo_text), 0},
    PHP_FE_END
};

const zend_function_entry segmenter_methods[] = {
    {"load", zendRuleLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendRuleUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"segment", zendSegment, arginfo_segment, ARGC(arginfo_segment), 0},
    {"availableBuiltinLanguages", zendSegmenterBuiltinLanguages, arginfo_noargs, ARGC(arginfo_noargs), 0},
    PHP_FE_END
};
const zend_function_entry keyword_methods[] = {
    {"load", zendKeywordLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendRuleUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"extract", zendExtractKeywords, arginfo_text_options, ARGC(arginfo_text_options), 0},
    {"extractMany", zendExtractMany, arginfo_texts, ARGC(arginfo_texts), 0},
    PHP_FE_END
};
const zend_function_entry summarizer_methods[] = {
    {"load", zendRuleLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendRuleUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"summarize", zendSummarize, arginfo_text_options, ARGC(arginfo_text_options), 0},
    PHP_FE_END
};
const zend_function_entry completer_methods[] = {
    {"load", zendCompleterLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendCompleterUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"complete", zendCompleterComplete, arginfo_text_options, ARGC(arginfo_text_options), 0},
    PHP_FE_END
};
const zend_function_entry readability_methods[] = {
    {"load", zendReadabilityLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendReadabilityUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"analyze", zendReadabilityAnalyze, arginfo_text, ARGC(arginfo_text), 0},
    PHP_FE_END
};
const zend_function_entry lemmatizer_methods[] = {
    {"load", zendLemmatizerLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendLemmatizerUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"lemmatize", zendLemmatizerLemmatize, arginfo_text, ARGC(arginfo_text), 0},
    {"indexInfo", zendLemmatizerIndexInfo, arginfo_noargs, ARGC(arginfo_noargs), 0},
    PHP_FE_END
};

const zend_function_entry inflector_methods[] = {
    {"load", zendInflectorLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendInflectorUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"indexInfo", zendInflectorIndexInfo, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"analyze", zendInflectorAnalyze, arginfo_text, ARGC(arginfo_text), 0},
    {"generate", zendInflectorGenerate, arginfo_generate, ARGC(arginfo_generate), 0},
    {"paradigm", zendInflectorParadigm, arginfo_text, ARGC(arginfo_text), 0},
    PHP_FE_END
};

const zend_function_entry tokenizer_methods[] = {
    {"load", zendTokenizerLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendTokenizerUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"encode", zendTokenizerEncode, arginfo_text_options, ARGC(arginfo_text_options), 0},
    {"decode", zendTokenizerDecode, arginfo_ids, ARGC(arginfo_ids), 0},
    {"vocabSize", zendTokenizerVocabSize, arginfo_noargs, ARGC(arginfo_noargs), 0},
    PHP_FE_END
};

const zend_function_entry spell_methods[] = {
    {"load", zendSpellLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendRuleUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"check", zendSpellCheck, arginfo_text_options, ARGC(arginfo_text_options), 0},
    PHP_FE_END
};
const zend_function_entry lid_methods[] = {
    {"load", zendLidLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendRuleUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"detect", zendLidDetect, arginfo_text_options, ARGC(arginfo_text_options), 0},
    {"detectSentences", zendLidDetectSentences, arginfo_text_segments_options, ARGC(arginfo_text_segments_options), 0},
    PHP_FE_END
};
const zend_function_entry cjk_methods[] = {
    {"load", zendCjkLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendRuleUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"segment", zendCjkSegment, arginfo_text_options, ARGC(arginfo_text_options), 0},
    PHP_FE_END
};
const zend_function_entry cjk_spell_methods[] = {
    {"load", zendCjkSpellLoad, arginfo_load, ARGC(arginfo_load), 0},
    {"isLoaded", zendRuleIsLoaded, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"unload", zendRuleUnload, arginfo_noargs, ARGC(arginfo_noargs), 0},
    {"check", zendCjkSpellCheck, arginfo_text_options, ARGC(arginfo_text_options), 0},
    PHP_FE_END
};

const zend_function_entry onnxtext_methods[] = {
    {"availableComponents", zendAvailableComponents, arginfo_noargs, ARGC(arginfo_noargs), ZEND_ACC_PUBLIC | ZEND_ACC_STATIC},
    {"capabilities", zendCapabilities, arginfo_noargs, ARGC(arginfo_noargs), ZEND_ACC_PUBLIC | ZEND_ACC_STATIC},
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

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "DependencyParser", parser_methods);
    parser_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Punctuator", punctuator_methods);
    punctuator_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Rewriter", rewriter_methods);
    rewriter_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "SemanticMatcher", matcher_methods);
    matcher_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "SentenceSegmenter", segmenter_methods);
    segmenter_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "KeywordExtractor", keyword_methods);
    keyword_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Summarizer", summarizer_methods);
    summarizer_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Completer", completer_methods);
    completer_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "ReadabilityAnalyzer", readability_methods);
    readability_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Lemmatizer", lemmatizer_methods);
    lemmatizer_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Inflector", inflector_methods);
    inflector_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "Tokenizer", tokenizer_methods);
    tokenizer_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "SpellChecker", spell_methods);
    spell_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "LanguageDetector", lid_methods);
    lid_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "CjkSegmenter", cjk_methods);
    cjk_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "CjkSpellChecker", cjk_spell_methods);
    cjk_spell_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Text", "OnnxText", onnxtext_methods);
    onnxtext_ce = registerClassWithFlags(&ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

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
    parser_ce->create_object = modelCreateObject;
    punctuator_ce->create_object = modelCreateObject;
    rewriter_ce->create_object = modelCreateObject;
    matcher_ce->create_object = modelCreateObject;

    std::memcpy(&rule_handlers, zend_get_std_object_handlers(), sizeof(rule_handlers));
    rule_handlers.offset = offsetof(ortt::zend::RuleObject, std);
    rule_handlers.free_obj = ruleFreeObject;
    rule_handlers.clone_obj = ruleCloneObject;
    segmenter_ce->create_object = ruleCreateObject;
    keyword_ce->create_object = ruleCreateObject;
    summarizer_ce->create_object = ruleCreateObject;
    completer_ce->create_object = ruleCreateObject;
    readability_ce->create_object = ruleCreateObject;
    lemmatizer_ce->create_object = ruleCreateObject;
    inflector_ce->create_object = ruleCreateObject;
    tokenizer_ce->create_object = ruleCreateObject;
    spell_ce->create_object = ruleCreateObject;
    lid_ce->create_object = ruleCreateObject;
    cjk_ce->create_object = ruleCreateObject;
    cjk_spell_ce->create_object = ruleCreateObject;
#if defined(HAVE_ORT_TEXT_HUNSPELL)
    REGISTER_LONG_CONSTANT("ORT_TEXT_WITH_HUNSPELL", 1, CONST_PERSISTENT);
#else
    REGISTER_LONG_CONSTANT("ORT_TEXT_WITH_HUNSPELL", 0, CONST_PERSISTENT);
#endif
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
#if defined(HAVE_ORT_TEXT_HUNSPELL)
    php_info_print_table_row(2, "hunspell", "enabled");
#else
    php_info_print_table_row(2, "hunspell", "disabled");
#endif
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
