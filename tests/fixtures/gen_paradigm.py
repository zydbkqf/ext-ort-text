"""Generate the synthetic English paradigm table fixture for the Inflector.

The binary format is the one `src/morph/paradigm_table.cpp` parses:

  header (12 bytes): magic ``NPD1``, entry count (u32 LE), pool size (u32 LE)
  pool:              every lemma and form byte string, concatenated
  records:           one record per (lemma, pos), strictly sorted by
                     (lemma, pos):
                       lemma offset (u32), lemma length (u16), pos (u8),
                       slot group count (u8)
                       per slot group: slot id (u8), form count (u8)
                       per form: form offset (u32), form length (u16)

The entries are a small irregular set: go (verb), good (adjective), mouse and
sheep (nouns). Regular forms are produced by the rules, not stored here.
"""

import pathlib
import struct

# (lemma, pos, [(pos-local slot id, [forms])])
# pos: 0 noun, 1 verb, 2 adjective
ENTRIES = [
    ("go", 1, [(0, ["went"]), (1, ["gone"]), (2, ["going"]), (3, ["goes"])]),
    ("good", 2, [(0, ["better"]), (1, ["best"])]),
    ("mouse", 0, [(0, ["mice"])]),
    ("sheep", 0, [(0, ["sheep"])]),
]

pool = bytearray()
offsets = {}


def alloc(text: str) -> int:
    if text in offsets:
        return offsets[text]
    off = len(pool)
    pool.extend(text.encode("utf-8"))
    offsets[text] = off
    return off


records = bytearray()
for lemma, pos, slots in ENTRIES:
    lemma_off = alloc(lemma)
    records += struct.pack("<IHBB", lemma_off, len(lemma), pos, len(slots))
    for slot_id, forms in slots:
        records += struct.pack("<BB", slot_id, len(forms))
        for form in forms:
            form_off = alloc(form)
            records += struct.pack("<IH", form_off, len(form))

out = bytearray()
out += b"NPD1"
out += struct.pack("<II", len(ENTRIES), len(pool))
out += pool
out += records

target = pathlib.Path(__file__).with_name("paradigm.bin")
target.write_bytes(out)
print(f"wrote {target.name}: {len(out)} bytes, {len(ENTRIES)} entries")
