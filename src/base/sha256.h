/*
 * SHA-256 (FIPS 180-4) as lowercase hex. Shared by the lemmatizer/inflector
 * index digests; one implementation so the bytes hashed at load time and the
 * recorded revision produce the same string.
 */

#ifndef ORTT_SHA256_H
#define ORTT_SHA256_H

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace ortt {

// One-shot digest of the given bytes.
std::string sha256Hex(std::string_view bytes);

// Incremental form for callers that must not hold a whole file in memory.
class Sha256 {
public:
    Sha256();

    // Throws std::overflow_error once the total would pass the 2^64-1 byte
    // limit SHA-256 is defined for.
    void update(std::string_view bytes);
    // Finalises and returns lowercase hex; the object is spent afterwards.
    std::string hexDigest();

private:
    std::array<std::uint32_t, 8> state_;
    std::array<unsigned char, 64> buffer_{};
    std::size_t buffered_ = 0;
    std::uint64_t totalBytes_ = 0;
    bool finalised_ = false;
    std::string digest_;
};

}  // namespace ortt

#endif  // ORTT_SHA256_H
