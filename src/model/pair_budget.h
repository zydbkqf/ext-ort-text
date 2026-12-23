/*
 * Pair token budget for the NLI matcher.  The policy is expressed in semantic
 * roles (reference / answer), never in tokenizer positions, so a reference is
 * never silently cut under the answer-protecting policy.
 */

#ifndef ORTT_PAIR_BUDGET_H
#define ORTT_PAIR_BUDGET_H

#include <cstddef>
#include <optional>
#include <string_view>

namespace ortt {

enum class PairTruncationPolicy { TruncateAnswer, TruncateLongest, Error };

struct PairBudget {
    std::size_t reference = 0;  // content tokens kept on the reference side
    std::size_t answer = 0;
    bool referenceTruncated = false;
    bool answerTruncated = false;
};

/* `contentBudget` is the window minus the pair template's special tokens. */
std::optional<PairBudget> allocatePair(PairTruncationPolicy policy,
                                       std::size_t referenceTokens,
                                       std::size_t answerTokens,
                                       std::size_t contentBudget);

const char *toString(PairTruncationPolicy policy);
PairTruncationPolicy policyFromString(std::string_view text, bool *ok);

}  // namespace ortt

#endif  // ORTT_PAIR_BUDGET_H
