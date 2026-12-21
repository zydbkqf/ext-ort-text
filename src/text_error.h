/*
 * Text extension wire error codes.  Names align with the RN contract
 * (OnnxText.nitro.ts / TextErrors.def); the name travels, not the index.
 * Adding a code means one entry here; keep the PHP exception mapping in step.
 */

#ifndef PHP_ORT_TEXT_ERROR_H
#define PHP_ORT_TEXT_ERROR_H

#include <stdexcept>
#include <string>
#include <vector>

namespace ortt {

enum class TextErrorCode {
    InvalidUnicodeInput,
    EmptyText,
    InvalidInput,
    NotLoaded,
    AlreadyLoaded,
    LoadInProgress,
    RunInProgress,
    UnloadInFlight,
    ConfigInvalid,
    ModelLoadFailed,
    ModelContractMismatch,
    InputTooLong,
    BatchTooLarge,
    PrefixBoundaryUnresolved,
    PrefixUnsupported,
    TokenizerOffsetUnavailable,
    TokenizerAbiMismatch,
    UnsupportedTask,
    FeatureUnavailable,
    InferenceFailed,
    AssetNotFound,
    AssetIntegrityMismatch,
    AssetExtractFailed,
    ComponentUnavailable,
    LanguageUnavailable,
    ModelSemanticMismatch,
    TokenizerLayoutUnsupported,
    LemmaNotFound,
    RequestCancelled,
    MemoryLimitExceeded,
};

const char *textErrorCodeName(TextErrorCode code);

class TextError : public std::runtime_error {
public:
    TextError(TextErrorCode code, const std::string &detail)
        : std::runtime_error(std::string(textErrorCodeName(code)) + ": " + detail),
          code_(code) {}

    TextErrorCode code() const noexcept { return code_; }

private:
    TextErrorCode code_;
};

}  // namespace ortt

#endif  // PHP_ORT_TEXT_ERROR_H
