/*
 * Score transforms for cross-encoder rerank and NLI head decoding.  Pure
 * C++, mirrors the RN RerankScoring / NliScoring.
 */

#ifndef ORTT_ENGINE_SCORE_H
#define ORTT_ENGINE_SCORE_H

#include <cstddef>
#include <optional>
#include <string>

#include "model/backend_contract.h"

namespace ortt {

/* One ranked document; `index` is the caller's original position. */
struct RankedScore {
    int32_t index = 0;
    double score = 0.0;
};

/*
 * §3.4 score transform. `C == 1` covers `logit` / `sigmoid`, `C == 2` covers
 * `softmax1`; a NaN result means the width and scoreMode disagree, which the
 * runner turns into MODEL_CONTRACT_MISMATCH.  For `softmax1`, `positiveClass`
 * is the positive-class index (the runner resolves the default of 1).
 */
double combineScore(const float *row, size_t classes, ScoreMode mode, int32_t positiveClass);

/* Score descending, ties by original index.  Total order; `topK` keeps the
 * prefix (0 means keep everything here). */
void sortAndTruncate(std::vector<RankedScore> &ranked, size_t topK);

struct NliProbabilities {
    double entailment = 0.0;
    double neutral = 0.0;
    double contradiction = 0.0;
};

/* Softmax over a three-column NLI row; returns nullopt (with `error` filled)
 * when the layout, columns or values are degenerate. */
std::optional<NliProbabilities> summarizeNliRow(
    const float *logits, size_t classes, int entailment, int neutral,
    int contradiction, std::string *error);

}  // namespace ortt

#endif  // ORTT_ENGINE_SCORE_H
