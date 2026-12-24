#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "base/utf8_offset.h"

namespace ortt {

// One encoded sequence in the shape of a single-row EncodedBatch.
struct TokenizedSequence {
    std::vector<int32_t> ids;
    std::vector<Utf16Span> offsets;  // UTF-16 code units; [-1,-1] for special / prefix
    std::vector<int32_t> wordIds;
    std::vector<uint8_t> specialMask;
    std::vector<std::string> tokens;
};

// Pair encoding. `offsets` are relative to the side named by `sequenceIds`;
// specials keep the {-1,-1} sentinel.
struct TokenizedPair {
    std::vector<int32_t> ids;
    std::vector<Utf16Span> offsets;
    std::vector<int32_t> typeIds;
    std::vector<int32_t> wordIds;
    std::vector<int8_t> sequenceIds;
    std::vector<uint8_t> specialMask;
    std::vector<std::string> tokens;
};

enum class TokenizerError {
    None,
    InvalidJson,
    InvalidUtf8Input,
    EncodeFailed,
    OffsetUnavailable,
    DecodeFailed,
    /** Prebuilt library ABI does not match the header we compiled against. */
    AbiMismatch,
    /** Range too large for the ABI's u32 fields. */
    InputTooLong,
};

/** `pairTruncation`; `maxLength == 0` still disables truncation. */
enum class PairTruncationStrategy {
    LongestFirst = 0,
    OnlySecond = 1,
};

// Encode/decode capability the Rewriter depends on.  Abstracted so a test
// double can force a decode failure without the Rust-backed adapter.
class TokenizerSink {
public:
    virtual ~TokenizerSink() = default;
    virtual TokenizerError encode(std::string_view text, bool addSpecialTokens,
                                  TokenizedSequence &out) const = 0;
    virtual TokenizerError decode(const std::vector<int32_t> &ids, bool skipSpecialTokens,
                                  std::string &out) const = 0;
};

// Owns a Rust-backed tokenizer. Offsets are converted to UTF-16 here, so the
// Rust side never has to know about surrogate pairs.
class TokenizerAdapter : public TokenizerSink {
public:
    /**
     * `error` receives AbiMismatch / InvalidJson so `load()` can tell a stale
     * prebuilt archive from a bad tokenizer.json.
     */
    static std::unique_ptr<TokenizerAdapter> fromJson(std::string_view json,
                                                      TokenizerError *error = nullptr);

    /* RAII scope that disables any configured truncation for probe encoding and
     * restores the prior state on leave, including when an exception unwinds.
     * The lock is held for the whole guard lifetime, so probe encodes run in one
     * atomic transaction on the shared handle; encode/encodePair go through the
     * guard while it is engaged. */
    class ProbeTruncationGuard {
    public:
        explicit ProbeTruncationGuard(const TokenizerAdapter &owner);
        ~ProbeTruncationGuard();
        ProbeTruncationGuard(const ProbeTruncationGuard &) = delete;
        ProbeTruncationGuard &operator=(const ProbeTruncationGuard &) = delete;

        /* False only if disabling truncation failed; the probe must not run in
         * that case, because the handle state could not be trusted. */
        bool ok() const { return ok_; }

        /* Encode while the guard holds the lock and truncation is disabled. */
        TokenizerError encode(std::string_view text, bool addSpecialTokens,
                              TokenizedSequence &out);
        TokenizerError encodePair(std::string_view textA, std::string_view textB,
                                  bool addSpecialTokens, TokenizedPair &out);

        /* Attempt to restore the prior truncation state. Returns false when the
         * ABI restore call failed; the destructor re-runs this as a fallback for
         * the exception path. Callers that can surface a failure should invoke
         * this explicitly instead of relying on the destructor. */
        bool restore();

    private:
        const TokenizerAdapter &owner_;
        std::unique_lock<std::recursive_mutex> lock_;
        bool ok_ = true;
        bool engaged_ = false;
        bool restored_ = false;
        size_t savedMaxLength_ = 0;
        PairTruncationStrategy savedStrategy_ = PairTruncationStrategy::LongestFirst;
    };

    TokenizerAdapter(const TokenizerAdapter &) = delete;
    TokenizerAdapter &operator=(const TokenizerAdapter &) = delete;
    ~TokenizerAdapter();

    /** Runtime probe behind the link-time ABI reference. */
    static uint32_t abiVersion();

    // Single-sequence truncation keeps longest-first semantics.
    TokenizerError setTruncation(size_t maxLength);
    // Strategy-carrying truncation; strategy is instance level and only set while loading.
    TokenizerError setTruncation(size_t maxLength, PairTruncationStrategy strategy);

    TokenizerError encode(std::string_view text, bool addSpecialTokens,
                          TokenizedSequence &out) const override;

    /* Probe encoding for pair-budget sizing: any configured single-sequence
     * truncation is temporarily disabled so the full token count is visible,
     * and the prior truncation state is restored before returning. */
    TokenizerError encodeProbe(std::string_view text, bool addSpecialTokens,
                               TokenizedSequence &out) const;

    /** Pair entry. On success `out` is validated for template shape and offsets. */
    TokenizerError encodePair(std::string_view textA, std::string_view textB,
                              bool addSpecialTokens, TokenizedPair &out) const;

    TokenizerError decode(const std::vector<int32_t> &ids, bool skipSpecialTokens,
                          std::string &out) const override;

    size_t vocabSize() const;

    bool hasTruncation() const {
        std::unique_lock lock(mutex_);
        return hasTruncation_;
    }
    PairTruncationStrategy activeStrategy() const {
        std::unique_lock lock(mutex_);
        return activeStrategy_;
    }

private:
    friend class ProbeTruncationGuard;

    explicit TokenizerAdapter(void *handle) : handle_(handle) {}

    /** Rejects a pair whose template shape or offsets do not hold. */
    static bool validatePairLayout(const TokenizedPair &pair);

    /** The pair path may sit on `only_second`, but a single-sequence encode must never inherit it. */
    bool useStrategy(bool forPair) const;

    /** Locked-path encoders; the caller must already hold `mutex_`. */
    TokenizerError encodeLocked(std::string_view text, bool addSpecialTokens,
                                TokenizedSequence &out) const;
    TokenizerError encodePairLocked(std::string_view textA, std::string_view textB,
                                    bool addSpecialTokens, TokenizedPair &out) const;
    TokenizerError decodeLocked(const std::vector<int32_t> &ids, bool skipSpecialTokens,
                                std::string &out) const;

    void *handle_ = nullptr;
    size_t maxLength_ = 0;
    PairTruncationStrategy pairStrategy_ = PairTruncationStrategy::OnlySecond;
    mutable PairTruncationStrategy activeStrategy_ = PairTruncationStrategy::LongestFirst;
    mutable bool hasTruncation_ = false;
    // Recursive: the probe guard holds this lock across its lifetime, and its
    // locked path may call public getters that re-take the same mutex.
    mutable std::recursive_mutex mutex_;
};

const char *toString(TokenizerError error);

}  // namespace ortt
