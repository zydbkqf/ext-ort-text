#include "tokenizer/tokenizer_adapter.hpp"

namespace ortt {

const char *toString(TokenizerError error) {
    switch (error) {
        case TokenizerError::None: return "none";
        case TokenizerError::InvalidJson: return "invalid_json";
        case TokenizerError::InvalidUtf8Input: return "invalid_utf8_input";
        case TokenizerError::EncodeFailed: return "encode_failed";
        case TokenizerError::OffsetUnavailable: return "offset_unavailable";
        case TokenizerError::DecodeFailed: return "decode_failed";
        case TokenizerError::AbiMismatch: return "abi_mismatch";
        case TokenizerError::InputTooLong: return "input_too_long";
    }
    return "unknown";
}

}  // namespace ortt
