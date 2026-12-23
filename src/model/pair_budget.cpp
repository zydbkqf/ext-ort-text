#include "model/pair_budget.h"

#include <algorithm>

namespace ortt {

namespace {

PairBudget keepAll(std::size_t referenceTokens, std::size_t answerTokens) {
    PairBudget budget;
    budget.reference = referenceTokens;
    budget.answer = answerTokens;
    return budget;
}

std::optional<PairBudget> allocateTruncateAnswer(std::size_t referenceTokens,
                                                std::size_t answerTokens,
                                                std::size_t contentBudget) {
    if (referenceTokens <= contentBudget && answerTokens <= contentBudget - referenceTokens) {
        return keepAll(referenceTokens, answerTokens);
    }
    // The reference is never cut under this policy. If it does not leave a single
    // token for the answer, the call cannot be made at all.
    if (referenceTokens >= contentBudget) return std::nullopt;

    PairBudget budget;
    budget.reference = referenceTokens;
    budget.answer = contentBudget - referenceTokens;
    budget.referenceTruncated = false;
    budget.answerTruncated = true;
    return budget;
}

std::optional<PairBudget> allocateTruncateLongest(std::size_t referenceTokens,
                                                  std::size_t answerTokens,
                                                  std::size_t contentBudget) {
    // Two content tokens are the floor: with one slot only, one side would enter
    // the model with zero content tokens, and a pair template with an empty side
    // has no defined behaviour.
    if (contentBudget < 2) return std::nullopt;
    if (referenceTokens <= contentBudget && answerTokens <= contentBudget - referenceTokens) {
        return keepAll(referenceTokens, answerTokens);
    }

    const bool protectAnswer = referenceTokens > answerTokens;

    PairBudget budget;
    if (protectAnswer) {
        const std::size_t room = contentBudget > answerTokens ? contentBudget - answerTokens : 0;
        budget.reference = std::min(referenceTokens, std::max<std::size_t>(1, room));
        const std::size_t left = contentBudget > budget.reference ? contentBudget - budget.reference : 0;
        budget.answer = std::min(answerTokens, left);
    } else {
        const std::size_t room = contentBudget > referenceTokens ? contentBudget - referenceTokens : 0;
        budget.answer = std::min(answerTokens, std::max<std::size_t>(1, room));
        const std::size_t left = contentBudget > budget.answer ? contentBudget - budget.answer : 0;
        budget.reference = std::min(referenceTokens, left);
    }
    if (budget.reference < 1 || budget.answer < 1) return std::nullopt;

    budget.referenceTruncated = budget.reference < referenceTokens;
    budget.answerTruncated = budget.answer < answerTokens;
    return budget;
}

}  // namespace

std::optional<PairBudget> allocatePair(PairTruncationPolicy policy,
                                       std::size_t referenceTokens,
                                       std::size_t answerTokens,
                                       std::size_t contentBudget) {
    switch (policy) {
        case PairTruncationPolicy::TruncateAnswer:
            return allocateTruncateAnswer(referenceTokens, answerTokens, contentBudget);
        case PairTruncationPolicy::TruncateLongest:
            return allocateTruncateLongest(referenceTokens, answerTokens, contentBudget);
        case PairTruncationPolicy::Error:
            if (referenceTokens > contentBudget ||
                answerTokens > contentBudget - referenceTokens) {
                return std::nullopt;
            }
            return keepAll(referenceTokens, answerTokens);
    }
    return std::nullopt;
}

const char *toString(PairTruncationPolicy policy) {
    switch (policy) {
        case PairTruncationPolicy::TruncateAnswer: return "truncate-answer";
        case PairTruncationPolicy::TruncateLongest: return "truncate-longest";
        case PairTruncationPolicy::Error: return "error";
    }
    return "truncate-answer";
}

PairTruncationPolicy policyFromString(std::string_view text, bool *ok) {
    *ok = true;
    if (text == "truncate-answer") return PairTruncationPolicy::TruncateAnswer;
    if (text == "truncate-longest") return PairTruncationPolicy::TruncateLongest;
    if (text == "error") return PairTruncationPolicy::Error;
    *ok = false;
    return PairTruncationPolicy::TruncateAnswer;
}

}  // namespace ortt
