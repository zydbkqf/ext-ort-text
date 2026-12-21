/*
 * dict/en/paradigm.bin, read-only.
 *
 * The table is a flat list sorted by (lemma, pos): `forms()` binary-searches it.
 * It is small and fully validated at parse time, because the alternative -
 * trusting offsets as it goes - turns a corrupt file into a crash somewhere
 * unrelated.
 *
 * What this class does *not* do: compose a full paradigm. Callers ask for one
 * slot and get the irregular forms for it, or nothing; whether a missing slot
 * should fall back to the rules is a decision the caller makes, not the table.
 */

#ifndef ORTT_PARADIGM_TABLE_H
#define ORTT_PARADIGM_TABLE_H

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ortt::morph {

// Part of speech as the paradigm file records it. Three values, not the UD tag
// set: the table only stores nouns, verbs and adjectives, because those are the
// classes English inflects. The mapping to UD UPOS happens one layer up.
enum class MorphPos : std::uint8_t { Noun = 0, Verb = 1, Adjective = 2 };

// Slots are named after the grammatical category they fill, not after the file's
// per-pos numbering: the file numbers slots from zero inside each pos, and
// carrying that numbering into the API would make "slot 1" mean two things.
enum class MorphSlot : std::uint8_t {
    Plural = 0,
    Past,
    PastPart,
    PresPart,
    ThirdSg,
    Cmp,
    Sup,
};

std::string_view morphPosName(MorphPos pos);
std::string_view morphSlotName(MorphSlot slot);

// The slots a pos can have, in the file's order.
bool posHasSlot(MorphPos pos, MorphSlot slot);

class ParadigmTable {
public:
    // False for the empty table, i.e. "no data was installed".
    bool loaded() const { return !records_.empty(); }
    std::size_t size() const { return records_.size(); }

    // Throws TextError(ConfigInvalid, ...) naming the offset on any structural
    // problem: bad magic, truncated sections, out-of-range offsets, unsorted
    // entries, a slot number that does not exist for the entry's pos, a duplicate
    // slot, empty form lists, or trailing bytes.
    static ParadigmTable parse(std::string_view bytes, std::string_view what = "paradigm.bin");

    // Stored forms for one (lemma, pos, slot), in file order. Empty when the entry
    // is absent or the slot is not recorded for it, which means "the rules apply".
    std::vector<std::string_view> forms(std::string_view lemma, MorphPos pos, MorphSlot slot) const;

    // True when some entry has this lemma, whatever its pos.
    bool hasLemma(std::string_view lemma) const;

    // Reverse lookup: every (lemma, pos) whose stored forms equal `form`.
    // Sorting is by (lemma, pos) so callers get a stable order without re-sorting.
    std::vector<std::pair<std::string, MorphPos>> lemmasOf(std::string_view form) const;

    // Every entry in file order, for tests and diagnostics.
    struct EntryView {
        std::string_view lemma;
        MorphPos pos;
        std::vector<std::pair<MorphSlot, std::vector<std::string_view>>> slots;
    };
    std::vector<EntryView> entries() const;

private:
    struct FormRef {
        std::uint32_t offset = 0;
        std::uint16_t length = 0;
    };
    struct Record {
        std::uint32_t lemmaOffset = 0;
        std::uint16_t lemmaLength = 0;
        MorphPos pos = MorphPos::Noun;
        // Indexed by the pos-local slot number, i.e. what the file stores.
        std::array<std::vector<FormRef>, 4> slots;
    };

    std::string_view slotAt(const FormRef &ref) const;

    std::string bytes_;  // owns the pool every FormRef points into
    std::vector<Record> records_;
    // form -> indices into records_, built once at parse so analyze() does not
    // pay a linear scan per token.
    std::vector<std::pair<std::string, std::vector<std::uint32_t>>> reverse_;
};

}  // namespace ortt::morph

#endif  // ORTT_PARADIGM_TABLE_H
