#include "model/engine_score.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ortt {

double combineScore(const float *row, size_t classes, ScoreMode mode, int32_t positiveClass) {
    switch (mode) {
        case ScoreMode::Logit:
            return classes == 1 ? static_cast<double>(row[0]) : std::nan("");
        case ScoreMode::Sigmoid: {
            if (classes != 1) return std::nan("");
            const double value = static_cast<double>(row[0]);
            if (value >= 0.0) return 1.0 / (1.0 + std::exp(-value));
            const double e = std::exp(value);
            return e / (1.0 + e);
        }
        case ScoreMode::Softmax1: {
            if (classes != 2) return std::nan("");
            if (positiveClass < 0 || static_cast<size_t>(positiveClass) >= classes) return std::nan("");
            const double a = static_cast<double>(row[0]);
            const double b = static_cast<double>(row[1]);
            const double max = std::max(a, b);
            const double ea = std::exp(a - max);
            const double eb = std::exp(b - max);
            const double positive = positiveClass == 1 ? eb : ea;
            return positive / (ea + eb);
        }
    }
    return std::nan("");
}

void sortAndTruncate(std::vector<RankedScore> &ranked, size_t topK) {
    std::sort(ranked.begin(), ranked.end(),
              [](const RankedScore &left, const RankedScore &right) {
                  if (left.score != right.score) return left.score > right.score;
                  return left.index < right.index;
              });
    if (topK < ranked.size()) ranked.resize(topK);
}

std::optional<NliProbabilities> summarizeNliRow(
    const float *logits, size_t classes, int entailment, int neutral,
    int contradiction, std::string *error) {
    const auto fail = [](const char *message, std::string *sink) -> std::optional<NliProbabilities> {
        if (sink != nullptr) *sink = message;
        return std::nullopt;
    };

    if (logits == nullptr) return fail("logits are null", error);
    if (classes != 3) return fail("nli needs exactly three columns", error);
    auto inRange = [&](int i) { return i >= 0 && static_cast<size_t>(i) < classes; };
    if (!inRange(entailment) || !inRange(neutral) || !inRange(contradiction)) {
        return fail("nli columns must be three distinct indices", error);
    }
    if (entailment == neutral || entailment == contradiction || neutral == contradiction) {
        return fail("nli columns must be three distinct indices", error);
    }

    float peak = logits[0];
    for (size_t i = 1; i < classes; ++i) {
        if (logits[i] > peak) peak = logits[i];
    }
    if (!std::isfinite(peak)) return fail("logits are not finite", error);

    double sum = 0.0;
    double exps[3] = {0.0, 0.0, 0.0};
    for (size_t i = 0; i < classes; ++i) {
        if (!std::isfinite(logits[i])) return fail("logits are not finite", error);
        exps[i] = std::exp(static_cast<double>(logits[i] - peak));
        sum += exps[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return fail("softmax denominator is degenerate", error);

    NliProbabilities probabilities;
    probabilities.entailment = exps[static_cast<size_t>(entailment)] / sum;
    probabilities.neutral = exps[static_cast<size_t>(neutral)] / sum;
    probabilities.contradiction = exps[static_cast<size_t>(contradiction)] / sum;
    return probabilities;
}

}  // namespace ortt
