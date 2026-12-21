#include "text_error.h"

namespace ortt {

namespace {

struct CodeName {
    TextErrorCode code;
    const char *name;
};

const CodeName kNames[] = {
    {TextErrorCode::InvalidUnicodeInput, "INVALID_UNICODE_INPUT"},
    {TextErrorCode::EmptyText, "EMPTY_TEXT"},
    {TextErrorCode::InvalidInput, "INVALID_INPUT"},
    {TextErrorCode::NotLoaded, "NOT_LOADED"},
    {TextErrorCode::AlreadyLoaded, "ALREADY_LOADED"},
    {TextErrorCode::LoadInProgress, "LOAD_IN_PROGRESS"},
    {TextErrorCode::RunInProgress, "RUN_IN_PROGRESS"},
    {TextErrorCode::UnloadInFlight, "UNLOAD_IN_FLIGHT"},
    {TextErrorCode::ConfigInvalid, "CONFIG_INVALID"},
    {TextErrorCode::ModelLoadFailed, "MODEL_LOAD_FAILED"},
    {TextErrorCode::ModelContractMismatch, "MODEL_CONTRACT_MISMATCH"},
    {TextErrorCode::InputTooLong, "INPUT_TOO_LONG"},
    {TextErrorCode::BatchTooLarge, "BATCH_TOO_LARGE"},
    {TextErrorCode::PrefixBoundaryUnresolved, "PREFIX_BOUNDARY_UNRESOLVED"},
    {TextErrorCode::PrefixUnsupported, "PREFIX_UNSUPPORTED"},
    {TextErrorCode::TokenizerOffsetUnavailable, "TOKENIZER_OFFSET_UNAVAILABLE"},
    {TextErrorCode::TokenizerAbiMismatch, "TOKENIZER_ABI_MISMATCH"},
    {TextErrorCode::UnsupportedTask, "UNSUPPORTED_TASK"},
    {TextErrorCode::FeatureUnavailable, "FEATURE_UNAVAILABLE"},
    {TextErrorCode::InferenceFailed, "INFERENCE_FAILED"},
    {TextErrorCode::AssetNotFound, "ASSET_NOT_FOUND"},
    {TextErrorCode::AssetIntegrityMismatch, "ASSET_INTEGRITY_MISMATCH"},
    {TextErrorCode::AssetExtractFailed, "ASSET_EXTRACT_FAILED"},
    {TextErrorCode::ComponentUnavailable, "COMPONENT_UNAVAILABLE"},
    {TextErrorCode::LanguageUnavailable, "LANGUAGE_UNAVAILABLE"},
    {TextErrorCode::ModelSemanticMismatch, "MODEL_SEMANTIC_MISMATCH"},
    {TextErrorCode::TokenizerLayoutUnsupported, "TOKENIZER_LAYOUT_UNSUPPORTED"},
    {TextErrorCode::LemmaNotFound, "LEMMA_NOT_FOUND"},
    {TextErrorCode::RequestCancelled, "REQUEST_CANCELLED"},
    {TextErrorCode::MemoryLimitExceeded, "MEMORY_LIMIT_EXCEEDED"},
};

}  // namespace

const char *textErrorCodeName(TextErrorCode code) {
    for (const auto &entry : kNames) {
        if (entry.code == code) return entry.name;
    }
    return "INTERNAL";
}

}  // namespace ortt
