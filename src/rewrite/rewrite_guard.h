/*
 * Output guard for a Rewriter decode.  One rule, and only one, because it is the
 * only output defect this package has measured across the GEC seq2seq builds:
 * the t5-efficient family ends a corrected sentence with a stray `...` where
 * the source had none.  Why strip rather than reject: the rest of those
 * sentences is correct, so falling back would discard a right correction over
 * punctuation.  Why only when the source had none: a source that already ends
 * in an ellipsis is a deliberate choice by the author, and removing it would
 * be the package editing their text.
 *
 * What is deliberately absent: anything meant to catch over-correction.  No
 * lexical rule distinguishes a real fix from a rewrite that changed the
 * meaning; a length or similarity threshold would fire on legitimate rewrites,
 * trading a visible wrong answer for an invisible missing one.  That judgement
 * stays with the caller.
 */

#ifndef ORTT_REWRITE_GUARD_H
#define ORTT_REWRITE_GUARD_H

#include <string>
#include <string_view>

namespace ortt {

enum class RewriteOutputGuard {
    None,
    TrailingEllipsis,
};

struct GuardedSentence {
    std::string text;
    RewriteOutputGuard guard = RewriteOutputGuard::None;
};

GuardedSentence guardRewriteOutput(std::string_view source, std::string candidate);

}  // namespace ortt

#endif  // ORTT_REWRITE_GUARD_H
