/*
 * Controllable C ABI stub for the tokenizer adapter in the Zend-free harness.
 * The guard tests drive the truncation entry points; the encode/decode slots
 * return a failure without touching memory, since the guard path never encodes.
 */
#include "tokenizer/nitro_tokenizers_abi.h"

extern "C" {

// Number of leading restore (guard) v2 calls that report failure; later calls
// succeed. The adapter's own install via setTruncation is always the first v2
// call and succeeds; it is excluded from this failure sequence.
int g_abi_stub_v2_fail_first = 0;
int g_abi_stub_v2_calls = 0;
int g_abi_stub_v2_restore_calls = 0;
size_t g_abi_stub_v2_max_length = 0;
int32_t g_abi_stub_v2_strategy = -1;
int g_abi_stub_set_calls = 0;
int g_abi_stub_v2_installed = 0;
// When set, encode/encode_pair report a successful zero-length result with all
// array pointers null, mirroring the Rust side's empty-output contract.
int g_abi_stub_return_empty = 0;

uint32_t nt_tokenizer_abi_version(void) { return 2u; }

NtTokenizerHandle nt_tokenizer_create(const uint8_t *, size_t) {
    return reinterpret_cast<void *>(static_cast<uintptr_t>(1));
}

void nt_tokenizer_free(NtTokenizerHandle) {}

size_t nt_tokenizer_vocab_size(const NtTokenizerHandle) { return 0; }

int32_t nt_tokenizer_set_truncation(NtTokenizerHandle, size_t) {
    ++g_abi_stub_set_calls;
    return 0;
}

int32_t nt_tokenizer_set_truncation_v2(NtTokenizerHandle, size_t max_length,
                                       int32_t strategy) {
    ++g_abi_stub_v2_calls;
    g_abi_stub_v2_max_length = max_length;
    g_abi_stub_v2_strategy = strategy;
    if (!g_abi_stub_v2_installed) {
        g_abi_stub_v2_installed = 1;
        return 0;
    }
    ++g_abi_stub_v2_restore_calls;
    return g_abi_stub_v2_restore_calls <= g_abi_stub_v2_fail_first ? 1 : 0;
}

int32_t nt_tokenizer_encode(const NtTokenizerHandle, const char *, size_t,
                            int32_t, NtEncodeResult *out) {
    if (g_abi_stub_return_empty) {
        *out = NtEncodeResult{};
        return 0;
    }
    return 1;
}

void nt_encode_result_free(NtEncodeResult *) {}

int32_t nt_tokenizer_encode_pair(const NtTokenizerHandle, const char *, size_t,
                                 const char *, size_t, int32_t,
                                 NtEncodePairResult *out) {
    if (g_abi_stub_return_empty) {
        *out = NtEncodePairResult{};
        return 0;
    }
    return 1;
}

void nt_encode_pair_result_free(NtEncodePairResult *) {}

int32_t nt_tokenizer_decode(const NtTokenizerHandle, const uint32_t *, size_t,
                            int32_t, NtDecodeResult *) {
    return 1;
}

void nt_decode_result_free(NtDecodeResult *) {}

}  // extern "C"
