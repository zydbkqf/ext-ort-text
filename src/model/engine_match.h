/*
 * Semantic matcher decision layer.  Pure C++: bidirectional NLI probabilities
 * are aggregated per reference, then the label is computed from the resolved
 * thresholds (never a model head output).
 *
 * Truncation flags are supplied by the prepare-stage budget and aggregated here
 * per reference; this layer has no tokenizer of its own.
 */

#ifndef ORTT_ENGINE_MATCH_H
#define ORTT_ENGINE_MATCH_H

#include <string>
#include <vector>

#include "model/backend_contract.h"
#include "model/pair_budget.h"

namespace ortt {

struct MatchThresholds {
    double contradiction = 0.90;
    double equivalent = 0.75;
    double partial = 0.40;
    const char *source = "builtin";  // call | catalog | builtin
};

/* Raw model output for one (reference, answer) pair, both directions.  The
 * truncation flags come from the prepare-stage budget, not the head output. */
struct PairJudgement {
    double fwdEntailment = 0.0;
    double bwdEntailment = 0.0;
    double fwdContradiction = 0.0;
    double bwdContradiction = 0.0;
    bool answerTruncated = false;
    bool referenceTruncated = false;
};

struct ReferenceVerdict {
    int index = 0;
    double entailment = 0.0;
    double contradiction = 0.0;
    double score = 0.0;
    bool answerTruncated = false;
    bool referenceTruncated = false;
};

struct MatchDecision {
    std::string label;  // equivalent | partial | contradiction | unrelated
    double score = 0.0;
    int bestIndex = -1;  // -1 when nothing was judged
    bool answerTruncated = false;
    bool referenceTruncated = false;
    std::vector<ReferenceVerdict> perReference;
};

/* `0 <= contradiction <= 1`, `0 <= partial <= equivalent <= 1`; fills the first
 * violation into `error` and returns false when invalid. */
bool validateMatchThresholds(const MatchThresholds &thresholds, std::string *error);

/* `Both` entails = min(fwd, bwd), contradiction = max(fwd, bwd);
 * `Forward` reads only the forward (reference -> answer) direction.  Argmax
 * keeps the lowest index on ties; the contradiction gate binds to the best
 * reference only.  An empty pair list yields unrelated / score 0 / bestIndex
 * -1. */
MatchDecision decideMatch(const std::vector<PairJudgement> &pairs,
                         const MatchThresholds &thresholds, MatchDirection direction);

}  // namespace ortt

#endif  // ORTT_ENGINE_MATCH_H
