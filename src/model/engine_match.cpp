#include "model/engine_match.h"

#include <algorithm>
#include <cmath>

namespace ortt {

bool validateMatchThresholds(const MatchThresholds &t, std::string *error) {
    auto inRange = [](double v) { return v >= 0.0 && v <= 1.0; };
    if (!inRange(t.contradiction)) {
        if (error != nullptr) *error = "contradiction must be within [0, 1]";
        return false;
    }
    if (!inRange(t.equivalent)) {
        if (error != nullptr) *error = "equivalent must be within [0, 1]";
        return false;
    }
    if (!inRange(t.partial)) {
        if (error != nullptr) *error = "partial must be within [0, 1]";
        return false;
    }
    if (t.partial > t.equivalent) {
        if (error != nullptr) *error = "partial must not exceed equivalent; the partial band would be unreachable";
        return false;
    }
    return true;
}

MatchDecision decideMatch(const std::vector<PairJudgement> &pairs,
                          const MatchThresholds &t, MatchDirection direction) {
    MatchDecision decision;
    decision.perReference.reserve(pairs.size());

    for (size_t i = 0; i < pairs.size(); ++i) {
        const PairJudgement &pair = pairs[i];
        ReferenceVerdict verdict;
        verdict.index = static_cast<int>(i);
        if (direction == MatchDirection::Forward) {
            verdict.entailment = pair.fwdEntailment;
            verdict.contradiction = pair.fwdContradiction;
        } else {
            verdict.entailment = std::min(pair.fwdEntailment, pair.bwdEntailment);
            verdict.contradiction = std::max(pair.fwdContradiction, pair.bwdContradiction);
        }
        verdict.score = verdict.entailment;
        verdict.answerTruncated = pair.answerTruncated;
        verdict.referenceTruncated = pair.referenceTruncated;
        decision.answerTruncated |= verdict.answerTruncated;
        decision.referenceTruncated |= verdict.referenceTruncated;
        decision.perReference.push_back(verdict);
    }

    if (decision.perReference.empty()) {
        decision.label = "unrelated";
        decision.score = 0.0;
        decision.bestIndex = -1;
        return decision;
    }

    size_t best = 0;
    for (size_t i = 1; i < decision.perReference.size(); ++i) {
        // Strictly greater only: a tie keeps the earlier index.
        if (decision.perReference[i].entailment > decision.perReference[best].entailment) best = i;
    }

    const ReferenceVerdict &winner = decision.perReference[best];
    decision.bestIndex = winner.index;
    decision.score = winner.entailment;

    // Order is fixed: a reference that both entails and contradicts is a
    // conflict, gated on contradiction before the entailment bands.
    if (winner.contradiction >= t.contradiction) {
        decision.label = "contradiction";
    } else if (decision.score >= t.equivalent) {
        decision.label = "equivalent";
    } else if (decision.score >= t.partial) {
        decision.label = "partial";
    } else {
        decision.label = "unrelated";
    }
    return decision;
}

}  // namespace ortt
