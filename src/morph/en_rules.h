/*
 * Regular English inflection. Deliberately narrow: the productive patterns and
 * nothing else. Anything the rules cannot derive lives in the paradigm table,
 * so a form that is spelled two ways in practice ("travelled"/"traveled") is
 * data, not a guess made here.
 *
 * Inputs are lowercase ASCII with an optional internal hyphen; callers stop at
 * the first character outside that set, because a rule applied to "run's" or to
 * a non-Latin word produces something nobody should see.
 */

#ifndef ORTT_EN_RULES_H
#define ORTT_EN_RULES_H

#include <string>
#include <string_view>

namespace ortt::morph {

bool isRegularAlphabet(std::string_view lemma);

// s/x/z/ch/sh take -es; consonant + y becomes -ies; everything else takes -s.
std::string pluralize(std::string_view lemma);

// The same shape as the plural, plus -o ("goes") and the same -y rule.
std::string thirdPerson(std::string_view lemma);

std::string pastTense(std::string_view lemma);
std::string presentParticiple(std::string_view lemma);
std::string comparative(std::string_view lemma);
std::string superlative(std::string_view lemma);

// CVC doubling for the doubling slots: "run" -> "running", "visit" -> "visiting".
// Exposed because the paradigm table is checked against it: a stored form equal
// to the rule output would be a second copy of the same answer.
bool doublesFinal(std::string_view lemma);

}  // namespace ortt::morph

#endif  // ORTT_EN_RULES_H
