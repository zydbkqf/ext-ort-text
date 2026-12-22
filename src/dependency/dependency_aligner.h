#pragma once

#include <string_view>
#include <vector>

#include "base/sentence_break.h"
#include "dependency/dependency_types.h"

namespace ortt {

/**
 * Dependency nodes come from the sentence segmenter's output with whitespace
 * and pure-punctuation tokens removed. There is no re-tokenisation or fuzzy
 * alignment: every node keeps the exact UTF-16 span it came from, so slicing
 * the input at [start, end) reproduces `text`.
 *
 * `spans` is what `splitSentences()` returned for the same `utf8`; sentences
 * whose token list ends up empty are dropped.
 */
DependencyAlignResult alignDependencyTokens(std::string_view utf8,
                                            const std::vector<SentenceSpan> &spans);

/** True when every code point in `utf8` is punctuation (utf8proc category P*). */
bool isPurePunctuation(std::string_view utf8);

}  // namespace ortt
