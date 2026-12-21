#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ortt {

// `code` is a BCP-47 primary subtag, `score` the model's own probability; both
// are passed through unchanged so a caller can threshold on its own terms.
struct LanguagePrediction {
    std::string code;
    double score = 0.0;
};

// FastText supervised classifier wrapper. A .ftz model is a quantised
// supervised model, so loading it only needs the bytes already in memory; the
// vocabulary never leaves the model file.
class FasttextLidAdapter {
public:
    // Parses `modelBytes` as a fastText model. Throws TextError on failure.
    static std::unique_ptr<FasttextLidAdapter> create(const std::string &modelBytes);

    ~FasttextLidAdapter();

    // At most `topK` predictions, highest probability first. The call is
    // serial: fastText's dictionary reader is not documented as reentrant.
    std::vector<LanguagePrediction> predict(const std::string &text, size_t topK) const;

private:
    FasttextLidAdapter() = default;

    struct Impl;
    std::unique_ptr<Impl> impl_;
    mutable std::mutex mutex_;
};

}  // namespace ortt
