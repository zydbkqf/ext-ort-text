# PHP ONNX Runtime Text Extension (`ort_text`)

A Zend C++ satellite extension that sits on top of the
[`ext-onnxruntime`](https://github.com/zydbkqf/ext-onnxruntime) core extension. It
provides text-side rule engines (sentence and word segmentation, keyword
extraction, extractive summarization, completion, readability, lemmatization,
English inflection, spelling, language detection and CJK segmentation/spell-check)
and model backends for encoder, classifier, NER, POS, reranker, NLI, dependency
parsing, punctuation restoration and seq2seq rewrite tasks driven through
caller-supplied token ids (`*Ids()`). It does
not link against ORT or the core extension directly: the versioned core C ABI is
resolved at runtime, so a missing or incompatible core degrades to a clear
error instead of failing at load time.

> **Status.** The extension registers its components, exposes a capability
> registry, and keeps a single-flight load/run/unload state machine. The strict
> `*Ids()` batch validator and the UTF-8/UTF-16 offset base layer underpin every
> rule engine and model runner. Batches are split into `maxBatchSize` chunks
> internally, and the load-time contract rejects task/field combinations that do
> not belong together. Model weights, tokenizer vocabularies and dictionaries are
> caller-supplied at runtime; real-model fixtures are not packaged, and the PHPTs
> skip when the extension or a required asset is absent.

## Requirements

- PHP **8.0 – 8.6**; PHP 8.7 and newer are not claimed until their Zend ABI is
  verified. The extension builds against both ZTS and NTS headers; its adapter
  caches are per-thread (`thread_local`). The push/PR CI matrix runs an Ubuntu
  24.04 NTS 8.6 smoke (full PHPT against the released core ABI baseline 0.5.18),
  a build-only 8.0–8.5 compat matrix, and a core-HEAD advisory job. The
  `release-windows` workflow builds NTS and ZTS x64 PIE zips for PHP 8.0–8.6 when
  a release is published.
- `phpize` / `php-config` from the same PHP installation that will load the
  module.
- A C++17 compiler (Apple clang on macOS; g++/clang++ on Linux; MSVC on
  Windows).
- The Rust-backed tokenizer staticlib.  The build links a prebuilt archive when
  one matches the current platform, so a Rust toolchain is **not** required in
  that case.  Lookup order: an explicit `--with-rust-staticlib=PATH`, the
  platform-matched archive under `rust/tokenizers/prebuilt/<os>-<arch>/`, then
  the matching `tokenizers-staticlib-<os>-<arch>.tar.gz` fetched from the fixed
  `tokenizers-prebuild` release (separate from the versioned extension release).
  Only when none of those is present does configure fall back
  to a Rust toolchain (`cargo` / `rustc` on `PATH` or in `~/.cargo/bin`),
  building the staticlib from `rust/tokenizers/` at configure time and
  rebuilding it by `make` when its source or manifest changes.  A release
  download that fails (offline, or the asset is absent) falls through to the
  cargo build rather than aborting configure.  The prebuilt archive is a
  read-only link dependency; no Rust binary or system Rust library is loaded at
  runtime.
- The `ext-onnxruntime` core extension **≥ 0.5.18** (ABI v1 C table) loaded in
  the same PHP process. The text module consumes its public ABI header at build
  time but does not link its binary. Older core releases without the C table are
  rejected by the runtime ABI check.
- The rule engines need no third-party system library. utf8proc, fastText and
  cppjieba are vendored under `thirdparty/` and compiled into the module; their
  dictionaries and models stay external (resolved by absolute path at load).
  Hunspell is an optional dynamic link to the system library (`--with-hunspell`);
  its dictionaries stay external. Without it the SpellChecker shell degrades to
  `FEATURE_UNAVAILABLE`.

## Build

```sh
phpize
./configure
make -j"$(nproc)"
# The module lands in modules/ort_text.so (or ort_text.dll on Windows).
```

On Windows the optional Hunspell backend is enabled with
`--with-hunspell=<vcpkg installed root>` (e.g. `C:\vcpkg\installed\x64-windows`);
vcpkg lays the headers out under `include\hunspell\` and ships the import library
`hunspell-1.7.lib` under `lib\`. This is a dynamic link, so the released module
must ship the matching Hunspell/iconv/charset DLLs from the vcpkg `bin\`
directory alongside the module. A build without the backend degrades to
`FEATURE_UNAVAILABLE`.

## Usage

A model head such as `Classifier` wraps a core `Session` and a shared
`Tokenizer`. Load the tokenizer first, then construct the head with its model and
I/O contract:

```php
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Classifier;

$tokenizer = new Tokenizer();
$tokenizer->load(['tokenizer' => '/path/to/tokenizer.json']);

$classifier = new Classifier();
$classifier->load([
    'model' => '/path/to/sst2.onnx',
    'session' => new Session('/path/to/sst2.onnx'),
    'tokenizer' => $tokenizer,
    'inputs' => ['inputIds' => 'input_ids', 'attentionMask' => 'attention_mask'],
    'outputs' => ['logits' => 'logits'],
    'id2label' => ['NEGATIVE', 'POSITIVE'],
    'activation' => 'softmax',
    'maxBatchSize' => 2,
    'padding' => ['tokenId' => 0],
]);

$rows = $classifier->classify([
    'This movie was absolutely wonderful.',
    'Terrible and boring from start to finish.',
], ['all' => true]);

foreach ($rows as $row) {
    $top = $row['labels'][0];
    printf("%s score=%.3f\n", $top['label'], $top['score']);
}
```

Rule-only heads (`Tokenizer`, `SentenceSegmenter`, `KeywordExtractor`, ...) load
without a `Session`: pass their dictionary/model asset to `load()` and call the
entry point directly. The remaining heads and their I/O contracts are listed
under [Namespace and classes](#namespace-and-classes).

## Namespace and classes

All public classes live in `OnnxRuntime\Text`; the exception is
`OnnxRuntime\Text\TextException extends \RuntimeException`.

| Class | Kind | Entry points |
| --- | --- | --- |
| `Encoder` | model | `load`, `isLoaded`, `unload`, `encodeIds`, `encode`, `similarity` |
| `Classifier` | model | `load`, `isLoaded`, `unload`, `classifyIds`, `classify` |
| `Ner` | model | `load`, `isLoaded`, `unload`, `extractEntitiesIds`, `extractEntities` |
| `Pos` | model | `load`, `isLoaded`, `unload`, `tagIds`, `tag` |
| `Reranker` | model | `load`, `isLoaded`, `unload`, `rerankIds`, `rerank` |
| `GrammarChecker` | model | `load`, `isLoaded`, `unload`, `checkIds`, `check` |
| `SemanticMatcher` | model | `load`, `isLoaded`, `unload`, `matchIds`, `setReferences`, `match` |
| `DependencyParser` | model | `load`, `isLoaded`, `unload`, `parse` |
| `Punctuator` | model | `load`, `isLoaded`, `unload`, `restore` |
| `Rewriter` | model | `load`, `isLoaded`, `unload`, `rewrite` |
| `SentenceSegmenter` | rule | `load`, `isLoaded`, `unload`, `segment`, `availableBuiltinLanguages` |
| `KeywordExtractor` | rule | `load`, `isLoaded`, `unload`, `extract`, `extractMany` |
| `Summarizer` | rule | `load`, `isLoaded`, `unload`, `summarize` |
| `Completer` | rule | `load`, `isLoaded`, `unload`, `complete` |
| `ReadabilityAnalyzer` | rule | `load`, `isLoaded`, `unload`, `analyze` |
| `Lemmatizer` | rule | `load`, `isLoaded`, `unload`, `lemmatize`, `indexInfo` |
| `Inflector` | rule | `load`, `isLoaded`, `unload`, `indexInfo`, `analyze`, `generate`, `paradigm` |
| `Tokenizer` | rule | `load`, `isLoaded`, `unload`, `encode`, `decode`, `vocabSize` |
| `SpellChecker` | rule | `load`, `isLoaded`, `unload`, `check` |
| `LanguageDetector` | rule | `load`, `isLoaded`, `unload`, `detect`, `detectSentences` |
| `CjkSegmenter` | rule | `load`, `isLoaded`, `unload`, `segment` |
| `CjkSpellChecker` | rule | `load`, `isLoaded`, `unload`, `check` |
| `OnnxText` | static | `availableComponents`, `capabilities` |

## Capability report

The two methods report two different layers; do not read one as the other's
list.

`OnnxText::availableComponents()` lists the **compile-time backends this build
linked in** — build/library switches, not callable PHP classes or user-facing
features: `runtime`, `completion`, `textrank`, the vendored `tokenizers`,
`jieba`, `fasttext`, and `hunspell` only when the optional Hunspell build flag
was enabled. `runtime` denotes the Core ABI v1 entry that model tasks resolve at
runtime; its presence does **not** mean the Core extension is loaded or the ABI
is usable in this process.

`OnnxText::capabilities()` reports the **callable functional areas** the build
declares, grouped by component/language. Each entry carries `component`,
`status` (`full` / `partial`), `indexRevision` (currently `null`; PHP ships no
bundled table, per-object revision lives on that object's `indexInfo()`), and
`languages[]`. A language entry carries `assets[]` (dependency units; one record
per unit, with `serves` listing every dimension it backs), `dimensions[]`
(aggregated states), `pending[]` (declared but not yet available dimensions),
and the feature lists `analyzeFeatures` / `generateFeatures` /
`paradigmFeatures`.

State fields:

- `availability`: `enabled` / `disabled` (disabled when a build backend or
  dependency unit was compiled out).
- `verification`: `verified` / `unverified` / `failed-retryable` /
  `failed-permanent`. Pure in-memory rules are `verified`; external dictionary
  and model units stay `unverified` until the caller loads and checks its asset
  — an unloaded asset is never reported as verified.
- `pending[].kind`: `unit-absent`, `data-undecided`, `not-implemented`, or
  `host-supplied`.
- `analyzeFeatures` / `generateFeatures` / `paradigmFeatures` list the UD
  features that dimension can answer. The English inflector reports
  `Degree, Number, Person, Tense, VerbForm` on both analyze and generate; the
  paradigm list is empty. A component/language with no applicable feature set
  returns an empty list.

Aggregation mirrors the reference: a dimension is `disabled` if any dependency
unit is disabled, and its verification takes the most severe unit state
(`failed-permanent` > `failed-retryable` > `unverified` > `verified`). A
component is `full` only when every language dimension is enabled and verified
and there are no pending dimensions; `unverified` is not `full`.

This report is a static compile-time declaration. It does not track per-instance
state, and it does not mean the corresponding resource has been successfully
loaded in the current PHP process. `unverified` only means "this external asset
has not been confirmed by this report"; it is not the current load state of any
specific object. Instance-level loaded and verified state for a particular
object follows that object's methods and error codes.

## Rule engines

- **`SentenceSegmenter`** splits on sentence-ending punctuation (ASCII and
  full-width). Spans are UTF-16 code-unit half-open ranges against the original
  text; inter-sentence whitespace is excluded from every span. Whitespace is the
  full Unicode `White_Space` property via utf8proc: ASCII separator controls,
  NEL (U+0085), and every `Zs`/`ZL`/`ZP` separator category.
  `availableBuiltinLanguages()` lists the built-in supported languages without
  requiring a loaded model. Abbreviation periods fall into two rules: title /
  connector abbreviations (`Mr.`, `e.g.`, `U.S.`, `St.`) never close a
  sentence; discourse abbreviations (`etc.`, `Inc.`, `Ph.D.`, `Ave.`) close
  only when the next word starts with a capital letter (Unicode `Lu`/`Lt`).
  U.S./U.K. and St. are kept on the title side for v1, so a trailing standalone
  mention can be merged rather than split.
- **`KeywordExtractor`** ranks rule-split words. A built-in English stopword
  list filters English function words by default; it does not cover Chinese,
  Japanese or other languages, whose stopwords must be supplied via
  `load(['stopwords' => [...]])`. `filterStopwords => false` disables filtering,
  and `useDefaultStopwords => false` keeps only the caller list. Terms are
  grouped after NFC composition and Unicode case folding (case-insensitive
  across Latin, Cyrillic, Greek and other scripts; precomposed and decomposed
  forms such as é U+00E9 vs e + U+0301 merge). An optional `documents` corpus
  supplies IDF weights: with a corpus each candidate reports `tf`, `idf` and a
  `tf*idf` `score`, where `tf` is the term count over the words left after
  stopword filtering; without a corpus the score falls back to normalised
  within-call frequency. It splits on the full Unicode letter, mark and number
  categories (utf8proc) as words; CJK ideographs (Unified, Compatibility and
  Ext A–J) stay single-character tokens and never join an adjacent
  Latin/digit run. The bundled utf8proc 2.12.0 data is Unicode 18.0.0;
  unassigned code points (category Cn, including block holes) are rejected
  rather than treated as words. `extractMany(documents, options?)` scores a
  whole document set in one call: IDF is computed over that set and each
  document returns its own ranked group; `topK => 0` yields an empty group per
  document.
- **`Summarizer`** runs TextRank over sentence-to-sentence term overlap. The
  algorithm is frozen to the reference implementation: uniform teleport,
  damping `0.85`, `30` fixed iterations (no convergence threshold), initial
  rank `1/n`. The best sentence is normalized to `1.0`; when every node scores
  zero, `best` is set to `1.0` and all scores stay zero (no divide-by-zero).
  Results are returned in document order; ties break by document position.
  Empty or unsegmentable input returns an empty sentence list.
- **`Completer`** ranks prefix matches from a frequency dictionary (`word [freq
  [tag]]` per line; blank lines and `#` comments skipped) over a code-point
  trie. The frequency is a non-negative finite decimal: a sign, scientific
  notation, a second decimal point or a non-finite value rejects the line.
  Candidates are sorted by frequency descending, then by source-dictionary
  position; `score` normalises each frequency against the dictionary maximum to
  `[0, 1]`. The default `frequency` scorer ignores the optional context; the
  `ngram` scorer and its jieba tokenisation are not built in this slice and
  reject with `FEATURE_UNAVAILABLE` / `CONFIG_INVALID`.
- **`ReadabilityAnalyzer`** counts characters, letters, rule-split words and
  sentences for English, applies a frozen vowel-group syllable rule (overridable
  by an optional `word<TAB>count` table), and reports Flesch Reading Ease,
  Flesch–Kincaid Grade, Coleman–Liau and ARI alongside the raw counts.
  `characterCount` counts every code point except CR/LF (spaces, punctuation and
  digits included); `letterCount` counts ASCII letters only and is the
  Coleman–Liau `L`; `avgWordLength` averages in-word code points. This analyzer
  is English-only: Chinese segmentation and `auto` language detection are not part
  of it and reject with `LANGUAGE_UNAVAILABLE`; `wordSegmentation: "jieba"` rejects
  with `FEATURE_UNAVAILABLE`.
- **`Lemmatizer`** lemmatizes English words through a fixed chain: dictionary
  lookup first, then a conservative suffix-restoration rule, then identity. The
  dictionary is a UTF-8 `word<TAB>lemma` list (`#` comments and blank lines
  skipped); irregular forms are ordinary entries (`went → go`). Lookup keys are
  normalized NFC then simple lowercase; the stored lemma keeps the dictionary's
  original spelling verbatim and is neither composed nor lowercased.
  `indexInfo()` reports the normalization order, Unicode version, mapping
  digest, dictionary-byte digest and a 16-character revision; it is `null`
  before a successful load. Only `language: "en"` is accepted; any other value
  rejects with `LANGUAGE_UNAVAILABLE`. No POS tag and no full stemming promise:
  `running → run` is a target, `runner → runn` is not.
- **`Inflector`** does English morphology over a binary paradigm table
  (`paradigm.bin`, NPD1) plus the regular suffix rules. `analyze()` returns zero
  or more readings per word (lemma, UPOS, UD features, `dict`/`rule` source);
  `generate(lemma, features)` produces one slot's forms from a whole-set feature
  request (`VerbForm=Inf` echoes the lemma); `paradigm(lemma)` merges stored and
  rule forms per POS. With no headword list the tie-break runs table-only: a plain
  regular word has no analysis, and an inflected regular form gets a rule reading.
  Adjective comparative/superlative outside the table rejects with
  `FEATURE_UNAVAILABLE` (they need syllable and stress data the spelling does
  not carry). Non-word input (digits, non-ASCII, leading/trailing hyphen) rejects
  with `CONFIG_INVALID`; only `language: "en"` is accepted. `indexInfo()` shares
  the lemmatizer's six-field identity, with `headwordList: false` for the
  table-only build.
- **`Tokenizer`** wraps the HuggingFace [`tokenizers`](https://github.com/huggingface/tokenizers)
  Rust backend, loaded from a `tokenizer.json` asset supplied by the caller.
  `load(['tokenizer' => <path>, 'maxLength' => 0])` builds the tokenizer;
  `maxLength` of `0` disables truncation. `encode(text, ['addSpecialTokens' => true])`
  returns `ids`, `tokens`, UTF-16 code-unit `offsets` (special/prefix tokens keep
  the `[-1, -1]` sentinel), `wordIds` and `specialMask`. `decode(ids, ['skipSpecialTokens' => true])`
  restores the decoded text; `vocabSize()` returns the vocabulary size or `null`
  before a successful load. The optional `expectedDigest` is a SHA-256 lowercase
  hex of the `tokenizer.json` bytes; when supplied it is compared against the
  loaded asset and a mismatch rejects the load as `ASSET_INTEGRITY_MISMATCH`.
  The tokenizer config and vocabulary are caller-supplied
  assets: load `tokenizer.json` only from a trusted source, and verify the tokenizer
  on real hardware before deployment. A malformed `tokenizer.json` rejects with
  `MODEL_LOAD_FAILED`; an invalid-UTF-8 input rejects with `INVALID_UNICODE_INPUT`.
  The Rust backend pins `tokenizers` 0.23.2; CVE-2026-85670 affects versions
  ≤0.23.2 and is fixed only in 1.0.0, with no stable fix release in between, so
  the only mitigation is to load tokenizer assets from a trusted source. Moving
  to 1.0.0 needs an ABI/API compatibility and regression pass (some 0.23
  features, e.g. windowing and byte offsets, were not ported).
- **`SpellChecker`** wraps a Hunspell spelling checker. `load` accepts one primary
  `.aff`/`.dic` pair plus extra `.dic` dictionaries appended to the same aff
  rules: either a single `{dic, aff}` map at the top level, or a
  `dictionaries: [{dic, aff}, {dic}, ...]` list. The first entry carries both
  `dic` and `aff`; later entries carry only `dic` (an extra `aff` is rejected,
  as multiple aff rules are not supported here). A word is correct when it
  matches any dictionary (OR); suggestions are merged across dictionaries,
  de-duplicated, then capped by `options.maxCandidates`. `check(word, options?)`
  returns candidates with `word`, `distance` and `score`. The Hunspell backend
  is an optional dynamic link to the system library, enabled with
  `--with-hunspell[=DIR]` at configure time; Hunspell source is not vendored. A
  build without it rejects with `FEATURE_UNAVAILABLE`; `ORT_TEXT_WITH_HUNSPELL`
  exposes whether the backend was compiled in.
- **`LanguageDetector`** wraps a fastText supervised language model. `load`
  takes an absolute `.ftz` (or `.bin`) `model` path and an optional `minLength`
  gate (defaults to 10); `detect(text, options?)` returns
  `{results: [{code, score}]}` (`options.topK` defaults to 1).
  `detectSentences(text, segments, options?)` labels caller-supplied
  half-open UTF-16 spans (`[{start, end}]`); `options.minLength` overrides the
  loaded gate. It returns `{sentences: [{text, start, end, status, language,
  confidence}], provenance: {modelArtifactDigest, minLength, graphemeRevision,
  algorithm}}`. Each `status` is `predicted`, `below-min-length` or
  `no-prediction`; `language` and `confidence` are `null` unless the sentence
  is predicted. The fastText backend is compiled into the module; only the
  model file is external.
- **`CjkSegmenter`** wraps a cppjieba Chinese segmenter. `load` takes an absolute
  main dictionary `dict` and HMM model `hmm`, with an optional `userDict`;
  `segment(text, options?)` returns tokens with `text`, a UTF-16 `span`
  (`{start, end}`) and a `tag`. The cppjieba backend is compiled into the module;
  only the dictionaries are external.
- **`CjkSpellChecker`** is a self-contained Chinese spelling checker
  (homophone / shape / word confusion). `load` takes absolute dictionary paths:
  `lexicon` (`word<ws>freq[<ws>tag]`, required), `confusion`
  (`type<TAB>from<TAB>to<TAB>weight`, type = homophone/shape/word) and optional
  `pinyin` (`char<TAB>syllable`); at least one of `confusion` and `pinyin` must
  be supplied. Options: `maxCandidates` (defaults to 5),
  `unknownCharacterCandidates` (defaults to false). `check(text, options?)`
  returns suggestions with a UTF-16 `start`/`end`, the `original` span,
  `candidates: [{text, score}]`, an `errorType` (`homophone`/`shape`/`word`) and
  the span `score`. Ranking is lexicon-only; no n-gram context backend is bound.
  All dictionaries are caller-supplied through absolute paths.

### Rule language boundary

The bundled rule engines have no jieba segmentation. The splitter treats ASCII
letters/digits as one word and CJK ideographs as single-character tokens. This is
ASCII/English basic word-level extraction; Chinese word-level extraction is not a
complete jieba segmentation, and other languages are not claimed as fully supported.
The `Tokenizer` class delegates real subword segmentation to the Rust `tokenizers`
backend, so its coverage follows the loaded `tokenizer.json` rather than this rule
splitter. Rule-engine text that is not valid UTF-8 (overlong encodings, surrogates,
out-of-range code points) is rejected as `INVALID_UNICODE_INPUT`; an empty text
and an encoding error are not conflated.

## Model backends

Each `*Ids()` handler admits a single-flight run, packs the validated batch into
core raw-buffer descriptors (int32/int64 ids and mask, resolved from session
metadata), runs one synchronous inference through the core ABI, copies the
output tensors out, and releases the whole output set through `outputs_release`.
No ABI handle or borrowed pointer survives the call.

- **Encoder** pools token states (`cls` / `mean` / `max`) or reads a supplied
  pooled vector, then L2-normalises per row when the contract asks for it.
- **Classifier** applies the contract activation (`none` / `softmax` /
  `sigmoid`) over the `[batch, classes]` logits, ranks per row, and keeps the
  top-`K` (or every class with `all`).
- **NER / POS** aggregate subword logits per real word (`simple` mean, `first`
  opening subword, `max`), then NER merges the word labels into BIO/BIOES
  entities; POS returns one tag per real word.
- **Reranker** turns one per-row logit into a score (`logit` / `sigmoid` /
  `softmax1`), sorts descending with ties broken by original index, and keeps the
  top-`K`; an absent `topK` keeps every document, an explicit `0` returns an
  empty set.
- **GrammarChecker** reuses the classification head over already-encoded
  sentences: one top label per row. The `check(text)` entry encodes through the
  injected tokenizer; sentence splitting and rule suggestions remain out of
  scope.
- **SemanticMatcher** runs NLI over an interleaved batch of `2N` rows (row `2i`
  forward, row `2i+1` backward for reference `i`). Per reference, entailment is
  `min(fwd, bwd)` and contradiction is `max(fwd, bwd)` under the default
  `matchDirection: both`; `matchDirection: forward` reads only the forward
  (reference → answer) direction. The label
  (`equivalent` / `partial` / `contradiction` / `unrelated`) is decided from the
  NLI result and the resolved thresholds, never read from a model head. Thresholds
  are supplied in the call (`thresholds: {contradiction, equivalent, partial}`)
  or fall back to the built-in triple; a supplied triple must be complete and
  satisfy `partial <= equivalent`.
  The result carries `algorithm` (`"match-v1"`, a result-shape version, not a
  model name), `truncation` (`{answer, reference}`, true when any reference was
  cut), `truncationPolicy` (`"truncate-answer"` | `"truncate-longest"` |
  `"error"`, default `"truncate-answer"`), and `provenance` (`catalogId`,
  `catalogEntryDigest`, `catalogEntryDigestVersion`, `nliArtifactDigest`,
  `tokenizerDigest`). Each `perReference` entry repeats its own
  `truncation: {answer, reference}`. A blank answer short-circuits to an
  `unrelated` result without running the Session.
- **DependencyParser** splits the input into sentences, drops whitespace and
  pure-punctuation tokens, and packs one 3D `subwords` grid `[batch, words, 20]`
  (int64): the ROOT slot is filled with token id 1 (`[CLS]`), every real word is
  encoded without special tokens into its 20 slots, and the rest pad with id 0
  (`[PAD]`). The biaffine heads are `s_arc` `[batch, words, words]`, `s_rel`
  `[batch, words, words, R]`, and the optional `s_pos` `[batch, words, U]`, all
  float32. The decoder picks a legal head per word, forces a single ROOT, and
  repairs cycles; the relation is argmax over the selected head's `s_rel` row, and
  UPOS argmax over `s_pos` when present. Labels come from `labels.deprel` and
  `labels.upos` (dense 0..n-1 id→label tables); `maxTokens` caps words per
  sentence. Each result token carries `index`, `text`, `start`, `end`, `head`
  (0 = ROOT, otherwise a 1-based in-sentence index), `deprel`, and optional
  `upos`; offsets are UTF-16 code units against the input text.

- **Punctuator** runs a WordPiece token-classification head and aggregates
  subword logits per real word (`simple` mean, `first` opening subword, `max`)
  the same way NER/POS do. The winner over the raw checkpoint classes is
  remapped through `labelMap` (raw class id → frozen contract id) before the
  label name is read; `labels` must list the five frozen contract tags
  `none`, `comma`, `period`, `question`, `exclamation` in exactly this order,
  and `labelMap` maps the five raw checkpoint classes to these contract ids.
  On this checkpoint the raw classes are `QUESTIONMARK`, `EXLAMATIONMARK`,
  `COMMA`, `O`, `PERIOD`; `EXLAMATIONMARK` remaps to `exclamation`, so `!` is
  restored. This checkpoint does not predict `EXLAMATIONMARK` on natural input,
  so the real-model PHPT does not cover that class's prediction ability; the
  raw-to-contract mapping and the `labelId → '!'` assembly are covered by the
  engine harness with synthetic logits.

  A second Punctuator label set is the 15-way joint punctuation + capitalization
  head (`felflare/bert-restore-punctuation`). Its `labels` are the 15 compound
  tags in order `OU, OO, .O, !O, ,O, .U, !U, ,U, :O, ;O, :U, 'O, -O, ?O, ?U`,
  and no `labelMap` is supplied: the raw winner passes through directly. The
  first character is the mark (`O` = none), the trailing `O` keeps the case and
  `U` capitalizes the word's first letter. A compound tag may carry a mark and a
  capitalize action together.

  Pure-punctuation and whitespace tokens are existing text structure, not words
  to recover a mark after: they are skipped, so a punctuation already present in
  the input is never doubled by a new insertion. `restore(text)` returns
  `{text, edits: [{position, text, label, capitalize?}]}`; each edit's `position`
  is the word end as a UTF-16 code-unit offset, `text` is the inserted mark (`,`,
  `.`, `?`, `!`, `:`, `;`, `'`, `-`), and `label` is the tag. The 15-way head
  additionally emits `capitalize` (boolean), which upper-cases that word's first
  letter; the five-label path omits the field. Existing spaces, line breaks and
  punctuation are preserved verbatim — only new marks are inserted. This is a
  word-level WordPiece aggregation; it is not a universal punctuation-recovery
  contract.

- **Rewriter** is an encoder-decoder seq2seq engine for sentence-level GEC. It
  takes **two** core Sessions (encoder + decoder) and the artifact tokenizer;
  the encoder runs once to produce the hidden states, then the decoder loops
  autoregressively over the whole prefix (no past-KV cache: each step re-runs
  the whole prefix, so decoding is O(T²) in generated length). Decoding is
  greedy, ties go to the lowest token id so the result does not depend on the
  execution provider. This is a bounded sentence-level GEC first pass, not a
  general-purpose seq2seq runtime: the O(T²) prefix re-run does not scale to
  long generation or large models. The caller passes a sentence, not a prompt;
  `promptPrefix` is prepended verbatim when the catalog entry needs a task
  prefix. The source is encoded without special tokens and the source eos id is
  appended before the encoder runs. A source that is empty or whitespace-only —
  the full Unicode `White_Space` property (ASCII separator controls, NEL and
  Zs/ZL/ZP separators) — is rejected before the encoder runs with `EMPTY_TEXT`.

  The decoder stops on `eos` or when `maxNewTokens` is reached. A budget cut
  (`truncated`) returns the source verbatim without a decode pass over the
  incomplete prefix; an untokenizable decode (`decodeFailed`) returns the
  original sentence rather than a half-decoded string: a partial correction
  shown as a fix is worse than no correction. The only output guard strips a
  stray trailing ellipsis the source did not have (restoring the source's
  terminal punctuation); it does not judge over-correction — that stays with
  the caller. `rewrite(text)` returns `{text, truncated, decodeFailed, guard}`
  where `guard` is `none` or `trailing-ellipsis`.

  Load contract: `specialTokens.decoderStart/eos/pad` are non-negative ids
  inside `vocabSize`, and `decoderStart` must differ from `eos`; the encoder
  must declare `input_ids`/`attention_mask` (int64) and the decoder
  `decoder_input_ids` (int64) + `encoder_hidden_states` (float32). Inputs and
  outputs are resolved by name against the session metadata at load time, not
  by graph order; `outputs.encoderHidden` (default `encoder_hidden_states`) and
  `outputs.decoderLogits` (default `logits`) name the two bound tensors, and the
  decoder logits are checked as `[1, positions, vocabSize]` float32.
  `maxSequenceLength` caps encoder source tokens, `maxNewTokens` caps generated
  tokens, and `memoryBudgetBytes` (bytes; `0` = no cap) rejects a run whose
  estimated activation buffers exceed the cap with `MEMORY_LIMIT_EXCEEDED`.
  The estimate covers the encoder hidden state and decoder logits only; it
  does not count model weights, ORT intermediate activations or scratch
  buffers, so it is not a hard peak-memory ceiling.

The word splitter here is a general rule-based tokenizer, not the UD/EWT
training tokenizer: contractions, hyphenated compounds, possessives and mixed
digit/punctuation expressions may segment differently from what the parser was
trained on, which can affect parse quality. Pure-punctuation tokens are dropped,
so the tree cannot express a dependency on a punctuation mark itself; this is
the current model-adaptation strategy, not a universal parser contract.

`parse()` is atomic: if any sentence in the call fails to decode, the whole
call rejects rather than returning partial trees for the other inputs.

Batches are chunked to `maxBatchSize` inside each runner; `BATCH_TOO_LARGE` does
not escape the method. A declared `maxSequenceLength` rejects rows whose
sequence length exceeds it as `INPUT_TOO_LONG`; when the session exposes a
static sequence dimension, a configured cap above it is refused at load. The
NLI pair chunk keeps both directions in one inference so a chunk boundary never
splits a forward/backward pair.

Each token input resolves its own ONNX dtype from session metadata (ids, mask,
and typeIds may differ); the packed buffer and its descriptor carry that
per-input dtype. Before the first Core inference, every planned chunk's shape
is matched against the session metadata: a dynamic dimension (`-1`) may vary,
while a static dimension must equal the model's declared value, otherwise the
whole call is rejected as `MODEL_CONTRACT_MISMATCH` before any chunk runs. The
request total may exceed a static batch dimension as long as each chunk matches
it (e.g. static batch 2, batch 4, chunk 2 runs two chunks); only the per-chunk
batch shape is checked, not the request total. `maxSequenceLength` is a length
cap only and does not substitute for this static-shape check.

### Output head contract

The task head is read by the declared name, never by position or output count:
`outputs.outputName` wins, otherwise `outputs.logits`. An output declared in the
config that does not exist on the model, or whose rank/width/dtype disagrees with
the task, is rejected at load as `MODEL_CONTRACT_MISMATCH`; extra undeclared
outputs (hidden states, auxiliary logits) are ignored and do not error.

- **dtype:** every task head is expected to be a float32 logits tensor. A
  float16, double, integer class-id, or bool head is a different output contract
  and is rejected at load; this extension does not downcast per decoder.
- **rank/width:** Encoder pooled embedding is `[batch, hidden]`, token
  embeddings `[batch, sequence, hidden]`; Classifier / Grammar / Reranker / NLI
  heads are `[batch, classes]`, NER / POS heads are `[batch, sequence, classes]`.
  A Reranker head has 1 or 2 classes; an NLI head has exactly 3 columns. When the
  class axis is static, `id2label` length must equal it.
- **id2label:** NER, POS, Grammar and NLI must declare a non-empty `id2label`;
  NLI needs exactly three unique labels (`entailment`, `neutral`,
  `contradiction`). A Classifier may omit labels, in which case class ids and
  scores are still returned.
- **Reranker mode:** a 1-class head uses `logit` or `sigmoid`; a 2-class head
  must use `softmax1`, and `positiveClass` (default `1`) selects the relevant
  column index in range `[0, classes)`.
- **NER scheme:** `labelScheme` is `bio` (default) or `bioes`; it drives entity
  merging, it is not inferred from label spelling.
- **NLI direction:** `matchDirection` is `both` (default) or `forward` (see the
  SemanticMatcher bullet above).

The NLI three columns map by label name (`entailment` / `neutral` /
`contradiction`) rather than by a fixed column order.

### Decoder contract

- **Classifier width:** a `C=1` head is a single logit with one positive-class
  label: sigmoid yields that label's probability, `id2label` length is 1, and
  the negative class name is not derived automatically. A `C=N` head has N
  logits, each index mapping directly to `id2label[i]`. A two-label name pair
  for a single logit is not introduced. A `C=1` head must use `sigmoid`;
  `softmax` or `none` on one logit is rejected at load (and re-checked on a
  dynamic width at inference), not silently converted.
- **Subword aggregation:** for one real word, the valid subword logits are
  averaged per class (`Simple`), kept from the opening subword (`First`), or
  element-wise maxed (`Max`), then argmax over the class scores. Positions with
  no word mapping (special tokens, padding) are excluded by the tokenizer's
  word mapping; the decoder does not keep a separate special-token blocklist.
- **Aggregation numerics:** the mean accumulates in double and divides by the
  valid subword count; a non-finite score is rejected as `InferenceFailed`; an
  exact score tie keeps the smallest class id.
- **Entity decoding:** BIO/BIOES merging runs after word-level labels are
  formed, never during subword aggregation. Transitions are repaired
  tolerantly: a dangling `I-X` opens a new entity; `I-Y` after `B-X` with
  `X != Y` closes the prior entity and opens a new one; an unclosed B/I run
  finishes at the sequence end; entities never span padding or unmapped
  special positions.
- **Punctuator labels:** two accepted label sets. The five-label contract tags are
  frozen and must match by name and order: `none`, `comma`, `period`, `question`,
  `exclamation`; renaming or reordering them is rejected at load. The raw 5-class
  winner is remapped through `labelMap` before the label name is read, so a raw
  class can collapse to `none`. A `none` prediction produces no edit; other tags
  insert one mark (`,` `.` `?` `!`) at the word's end offset. The 15-way compound
  set uses the 15 tags `OU, OO, .O, !O, ,O, .U, !U, ,U, :O, ;O, :U, 'O, -O, ?O,
  ?U` with no `labelMap`; the compound tag is parsed into a mark and an optional
  `capitalize` action, and an unknown compound tag is rejected at load.

## Load contract

`load()` requires a valid core `Session` supplied by the caller. The text
extension neither opens a model file nor constructs a session: a missing or
unresolved session fails the load (`CONFIG_INVALID` when absent,
`MODEL_LOAD_FAILED` when the value is not a usable session), and session
metadata that cannot be read, or a contract that does not match the session's
inputs, is rejected at load as `MODEL_CONTRACT_MISMATCH` rather than deferred to
inference. `isLoaded()` is true only when the object actually holds a
ready-to-run session; a configuration that parses but has no session is not a
loaded model.

The `model` config field is an asset identifier / provenance label only. Text
does not read the file at that path, verify its existence, or open it; it is
recorded alongside the contract. The callable session passed under `session`
is what makes the backend executable.

### Text entries

Besides the `*Ids()` batch entry, each model exposes a text entry that encodes
through the injected tokenizer and reuses the same run path:

- `Encoder::encode(texts, options?)`, `Classifier::classify(texts, options?)`,
  `Ner::extractEntities(texts, options?)`, `Pos::tag(texts)` take a single
  sequence per row.
- `Reranker::rerank(query, documents, options?)` encodes one `(query, document)`
  pair per document; an empty `documents` list returns an empty ranked result
  without running the Session. `SemanticMatcher::match(answer, options?)` encodes
  both directions for every configured reference.
- `GrammarChecker::check(text)` runs one classification row.
- `DependencyParser::parse(texts)` splits and aligns each input, then returns one
  tree per sentence; results align 1:1 with the input texts.
- `Punctuator::restore(text)` encodes the text, recovers marks per real word, and
  returns the restored text plus the ordered insertions.
- `Rewriter::rewrite(text)` encodes the sentence, runs the encoder-decoder loop,
  and returns the rewritten sentence with the `truncated` / `decodeFailed` /
  `guard` flags described above.
- `Encoder::similarity(a, b, options?)` encodes two rows in a single batch run
  and returns their cosine; it requires a model whose `maxBatchSize` is at
  least 2. `options.kindA` / `options.kindB` select the row prefix for each
  text.

Single-sequence entries accept `options.kind` (`"query"` or `"passage"`); it
selects the matching role prefix, falling back to `common` when that prefix is
omitted. An unknown `kind` is rejected as `CONFIG_INVALID`.

The text entry requires a loaded tokenizer supplied at `load` under
`tokenizer` as a `Tokenizer` instance; the model reuses that adapter instead of
parsing its own `tokenizer.json`. The config also accepts:

- `prefix`: `{common, query, passage}` role prefixes, prepended per call;
  empty when omitted.
- `padding.tokenId`: the id used to pad rows to the rectangle. A batch that
  needs padding but declares no pad id is rejected as `CONFIG_INVALID`; the
  mask is derived internally, it is not passed by the caller here.
- `references`: candidate reference strings for the matcher, stored at load;
  `setReferences(references)` replaces them after load. An empty list and any
  empty or whitespace-only entry are rejected as `CONFIG_INVALID`.
- `truncationPolicy`: how a pair that exceeds the sequence window is cut:
  `"truncate-answer"` (protect the reference, cut the answer),
  `"truncate-longest"` (cut the longer side), or `"error"` (reject the pair);
  defaults to `"truncate-answer"`.
- `expectedDigest`: optional SHA-256 lowercase hex for a readable asset. It is
  verified against the loaded bytes for the NLI model, tokenizer, language
  detector, and the lemmatizer, completer, readability and inflector
  dictionaries; a mismatch rejects the load as `ASSET_INTEGRITY_MISMATCH`. Text
  does not verify session-supplied models, hunspell dictionaries, or the CJK
  lexicon/confusion/pinyin assets here; passing `expectedDigest` to those
  loaders rejects the load as `CONFIG_INVALID`.

The text entry pads rows to the widest encoded sequence (or the declared cap),
so unlike the `*Ids()` contract the caller does not pad themselves.

## Execution provider boundary

The text extension receives a Session that has already been constructed; it
does not build or rebuild one.

- **EP configuration is the caller's responsibility.** The caller chooses which
  execution providers are appended while building the `SessionOptions` /
  `Session`. Text does not alter the EP list, remove a registered provider, or
  rebuild the session behind the caller's back.
- **The v1 ABI exposes neither an EP-constitution query nor an EP-list edit.**
  Text cannot inspect which providers the Session actually uses. Any such
  capability state is marked unverified rather than claimed: this extension does
  not assert that any particular provider has been excluded or avoided.
- The providers available in this PHP build follow the core extension: CPU,
  OpenVINO, CoreML, CUDA / TensorRT, DirectML, and DNNL / oneDNN. Whether one
  suits a given text transformer or quantized graph is assessed on the target
  device; Text does not pre-judge provider compatibility.
- **Non-CPU providers must be verified on a real device before deployment.** For
  CoreML / CUDA / TensorRT / DirectML / OpenVINO, load a real
  token/model/configuration, warm up once, align the output against the CPU
  baseline, and cycle
  load → inference → unload repeatedly; otherwise stay on CPU. Quantized text
  graphs can reach dynamic-shape branches that an accelerator rejects as a native
  fatal error, which cannot be surfaced as a PHP exception, so device testing is
  mandatory rather than optional.

## `*Ids()` batch contract

- `ids` is required: int32 `[batch, sequence]`, all rows equal length. The
  caller pads; the module does not pad or infer a mask from a pad token id.
- `attentionMask` is optional and defaults to all ones; it accepts only `0`/`1`.
  A caller that pads must pass the mask explicitly.
- `wordIds`, `offsets`, `texts` are required for NER/POS. Missing or
  mismatched fields are rejected as `INVALID_INPUT`; a subword is never
  silently treated as a word.
- Offsets are UTF-16 code-unit `[start, end)` ranges against the row's original
  text: one pair per token, `0 <= start <= end <=` the UTF-16 length of the
  text. `start` and `end` must fit `int32`; out-of-range values are rejected
  rather than truncated. A `wordIds = -1` position carries an empty span.
  Byte-level BPE prefixes and nested/overlapping spans are not rejected on their
  own; only invalid or out-of-range ranges are.
- `wordIds` reset per row; real words number from `0`, subwords of one word
  share its id, non-negative ids are consecutive without gaps, and an id never
  reappears after a larger one.
- PHP input is strict: only packed arrays and PHP integers are accepted.
  Floats, numeric strings, booleans and null are rejected; out-of-range ids are
  rejected rather than truncated. The whole structure is validated before any
  tensor storage is allocated, and sizing products use checked arithmetic.

## State machine and concurrency

Each object is single-flight: one `load`/`run`/`unload` at a time. A competing
operation gets a state error (`LOAD_IN_PROGRESS`, `RUN_IN_PROGRESS`,
`UNLOAD_IN_FLIGHT`, `ALREADY_LOADED`, `NOT_LOADED`); operations are not queued
implicitly. A run failure keeps the object `Loaded`; an unload failure restores
the prior state. The destructor does not wait for an in-flight operation.
Thread-safety of a shared core Session depends on the core's own guarantees;
the text layer does not assume them.

## Assets

All model weights, tokenizer vocabularies and rule dictionaries are supplied by
the caller at runtime; the source package bundles no data files. A dictionary
entry may be a bare absolute path or a `{path, base}` map; this slice accepts
only `base: "absolute"`. Relative paths and automatic directory search are not
supported: a path is opened as an explicit filesystem location, and any other
base is rejected at load. Paths containing `..` segments or NUL bytes are
rejected, and the final file component must not be a symbolic link. Ancestor
directory links are not checked against an allow-listed asset root, so assets
should be placed under a controlled directory. Each
asset is size-capped at 16 MiB; an oversized file fails with
`MEMORY_LIMIT_EXCEEDED` instead of driving an unbounded read. A missing asset
resolves to the corresponding unavailable/asset error through the internal
capability registry, which keeps compile-time, runtime-asset, session,
core-capability and contract dimensions separate instead of collapsing them
into one boolean.

### Third-party backends and external assets

The three rule shells above are backed by upstream libraries that are **not**
compiled into this build; their dictionaries and models stay caller-supplied
external assets resolved by absolute path at load time. The extension package
does not redistribute their source or data.

| Shell | Backend | Upstream | Backend license | External asset |
| --- | --- | --- | --- | --- |
| `SpellChecker` | Hunspell | [hunspell/hunspell](https://github.com/hunspell/hunspell) | MPL-1.1 / GPL-2.0 / LGPL-2.1 | `.aff` / `.dic` dictionary pair |
| `LanguageDetector` | fastText | [facebookresearch/fastText](https://github.com/facebookresearch/fastText) | MIT | `.ftz` / `.bin` supervised model (e.g. `lid.176.ftz`) |
| `CjkSegmenter` | cppjieba | [yanyiwu/cppjieba](https://github.com/yanyiwu/cppjieba) | MIT (limonp MIT) | main dict, HMM model, optional user dict |
| `Tokenizer` | HF `tokenizers` | [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 (compiled in; see `NOTICE`) | `tokenizer.json` |

The dictionary/model assets carry their own licenses, which are independent of
the backend library license. Confirm redistribution terms before shipping a
specific `.aff`/`.dic` pair, language model or jieba dictionary with an
application. fastText and cppjieba are compiled into the module; the Hunspell
backend is an optional dynamic link to the system library, and a build without
it rejects SpellChecker with `FEATURE_UNAVAILABLE`.

## Platforms

| Platform | Status |
| --- | --- |
| Linux x86_64 / arm64 | Source build supported; links a prebuilt Rust archive from `prebuilt/<os>-<arch>/` when present (published as a GitHub Release asset), otherwise builds one with cargo. An optional system Hunspell is required only to enable SpellChecker |
| macOS arm64 | Source build supported; links a prebuilt Rust archive from `prebuilt/<os>-<arch>/` when present, otherwise builds one with cargo; optional system Hunspell via Homebrew or system library |
| macOS x86_64 (Intel) | No prebuilt Rust archive; configure always builds from cargo; optional system Hunspell via Homebrew or system library |
| Windows x64 | Source build via `config.w32` under the php-sdk / nmake toolchain; same prebuilt `tokenizers.lib` / cargo fallback, optional Hunspell through vcpkg. The advisory push/PR job compiles and links on windows-2025 (NTS); the `release-windows` workflow uploads NTS and ZTS x64 PIE zips per PHP 8.0–8.6 to the GitHub release. |
| Windows arm64 / BSD | No prebuilt Rust archive; build falls back to a local cargo build (Rust toolchain required). |

## Distribution and runtime dependencies

The module loads alongside the sibling `ext-onnxruntime` core extension (≥
0.5.18), which in turn links the ONNX Runtime runtime; the text module does not
load ONNX Runtime on its own. On a source install the core extension and its
runtime library must be present at runtime.

When built with the matching flag, SpellChecker links **dynamically** against the
system Hunspell library; that shared library must be present alongside the module.
A build without Hunspell still loads, and SpellChecker reports
`FEATURE_UNAVAILABLE` instead of failing at load time. The release binary
packages compile the optional Hunspell backend out, so no Hunspell DLL has to
ship with them.

The module itself does not embed or redistribute the upstream `tokenizers`
sources, fastText, cppjieba, utf8proc, ONNX Runtime, or any model weights,
vocabularies, dictionaries or tokenizer files. The prebuilt Rust staticlib is a
platform-specific build input; its binaries are git-ignored and described under
`rust/tokenizers/prebuilt/README.md`.

## What is not packaged

- Real model weights, fastText language models, jieba dictionaries, Hunspell
  `.aff`/`.dic` pairs, `tokenizer.json` files, and the locally exported CoLA
  Grammar ONNX are caller-supplied runtime assets, not release tarball contents.
  The end-to-end PHPTs skip when they are absent.
- Development scratch files, benchmarks and local tooling are not part of the
  PECL package.

## Tests

```sh
# Zend PHPT suite: segmenter, keyword extractor, summarizer degradation, the
# strict batch validator, the state-machine admission paths, and the session
# contract / mixed-dtype / static-shape round-trips. The runner loads both the
# core extension and this module through a `-n` wrapper.
bash tests/run-tests.sh

# The compiled-in Hunspell PHPT (025) needs a dictionary via ORTT_HUNSPELL_DIC /
# ORTT_HUNSPELL_AFF; otherwise it skips.
# Zend-free engine harness: pooling/activation, L2/cosine, subword aggregation,
# BIO merge, rerank scoring, NLI softmax, match adjudication, the rule
# segmentation/splitting/TextRank degradation paths, the capability report
# aggregation rules, the rewriter fallback paths, and the classifier input/output
# slot binding and values through a fake session, against synthetic inputs.
bash tests/run-engine-tests.sh
```

The PHPTs use synthetic, weight-free ONNX fixtures (small Cast/ReduceMean/Add
graphs), not trained models. They exercise the load contract, name-based input
mapping, per-input dtype, static-shape matching and batch validation against a
real core ABI session, plus the six task-head decode paths (multi-class and
single-logit classifier, softmax1 reranker, NLI, NER and POS) and load-time
head-output rejection for a missing, rank-mismatched, wrong-dtype or width-mismatched
head; they do not validate model accuracy or a real text/tokenizer pipeline.

The optional real-model PHPTs load quantized third-party weights from
`tests/fixtures/real-backlog/` (git-ignored, not packaged) and run the injected
tokenizer, name-based input contract and decode path end to end. Each PHPT SKIPs
when its model or config is absent, so CI and clean installs do not download
weights:

| PHPT | Head | Model | Contract covered |
| --- | --- | --- | --- |
| `027-ner-bert-real.phpt` | NER | `Xenova/bert-base-NER` | three-input BERT (`input_ids` / `attention_mask` / `token_type_ids`, int64, zero type ids), BIO decoding |
| `032-pos-esperberto-real.phpt` | POS | `Xenova/EsperBERTo-small-pos` | UD six-class token tags, ids + mask (no type ids), word-level offsets |
| `033-pos-zh-bert-real.phpt` | POS | `Xenova/bert-base-chinese-pos` | ckiplab 60-class tags, three-input BERT with zero type ids, single-char offsets |
| `028-cls-sst2-real.phpt` | Classifier | `Xenova/distilbert-base-uncased-finetuned-sst-2-english` | two-class softmax, ids + mask (no type ids) |
| `031-cls-sentiment-real.phpt` | Classifier | `Xenova/bert-base-multilingual-uncased-sentiment` | five-class softmax, three-input BERT with zero type ids |
| `029-rerank-msmarco-real.phpt` | Reranker | `Xenova/ms-marco-MiniLM-L-6-v2` | cross-encoder query/document pairs, pair type ids, raw logit scores |
| `030-nli-deberta-real.phpt` | NLI | `Xenova/nli-deberta-v3-small` | three-class pair adjudication, label-order mapped by name, both directions |
| `035-nli-deberta-multiref-real.phpt` | NLI | `Xenova/nli-deberta-v3-small` | multi-reference aggregation: per-reference order alignment and `bestReferenceIndex` |
| `034-grammar-cola-real.phpt` | Grammar | `09panesara/distilbert-base-uncased-finetuned-cola` (ONNX exported locally) | binary acceptable/unacceptable softmax, ids + mask (no type ids), top-1 verdict |
| `039-parser-dep-ewt-real.phpt` | Parser | `ghotriw/deberta-v3-xsmall-biaffine-dep-pos-en-ewt` | biaffine head `subwords [B,W,20]` int64 → `s_arc` / `s_rel`(53) / `s_pos`(19), single-root decoder, dense `rel_vocab`/`pos_vocab` id→label tables and ROOT-slot `[CLS]`/`[PAD]` token mapping |
| `040-punct-distilbert-en-real.phpt` | Punctuator | `ldenoue/distilbert-punctuator` | WordPiece word-level aggregation over `logits [B,W,5]`, raw 5 classes remapped through `labelMap` to the frozen five tags (`none`/`comma`/`period`/`question`/`exclamation`); `EXLAMATIONMARK` remaps to `exclamation` and restores `!` (that class's prediction is not exercised by this real fixture; the mapping and assembly are harness-covered). Restore round-trips: insertions are UTF-16 word-end offsets, original text is preserved verbatim |
| `041-rewriter-gec-t5-real.phpt` | Rewriter | `Unbabel/gec-t5_small` (int8) | two graphs: encoder `input_ids`/`attention_mask` int64 → hidden, decoder `decoder_input_ids` int64 + `encoder_hidden_states` fp32 → `logits [1,D,32128]`. Greedy autoregressive decode, eos/maxNewTokens stop, trailing-ellipsis guard, truncated/decodeFailed fall back to the source |

The real-model PHPTs above exercise the injected tokenizer, name-based input
contract and decode path end to end; they verify the real-model contract and
decode path, not a precision threshold.

The Punctuator word-level adaptation settles these points as follows:
- one word split into several subwords is aggregated with the same `simple`
  mean / `first` opening subword / `max` policy as NER/POS; a word is not
  decided by its last subword alone.
- spaces, line breaks and punctuation already present in the input are kept
  verbatim; punctuation/whitespace-only tokens are skipped instead of being
  re-predicted, so an existing mark is never doubled by a new insertion.
- edit offsets keep the UTF-16 code-unit contract against the original text.
- a sequence longer than the declared `maxSequenceLength` is rejected with
  `INPUT_TOO_LONG`; it is not decoded on a truncated window.

The punctuator label table freezes five contract tags (`none`/`comma`/
`period`/`question`/`exclamation`); the raw `EXLAMATIONMARK` class remaps to
`exclamation` and restores `!` instead of collapsing to `none`.

The decoded-path models above verify the real-model contract and decode path
only; they do not assert a precision threshold. A periodic CPU-path real-model
CI job is a P2 engineering follow-up, not a runtime contract item.

The tracked `fixtures/real-model-manifest.json` pins each model, config and
tokenizer asset by sha256. A missing model weight means the whole optional
fixture is absent and the PHPT SKIPs (so CI and clean installs do not download
weights); when the weight is present, a missing tokenizer or config, a missing
or corrupt manifest, a missing model entry, an unknown role, a malformed or
traversing asset path, a malformed sha256, or a present asset whose hash does
not match are test-infrastructure or model-drift failures that FAIL loudly, so
a broken manifest or a swapped/re-exported model cannot silently skip the whole
batch or reuse stale expectations. The assertions keep the deterministic semantic facts — labels,
entities, spans, tags and ranking order — and check probabilities only for
finite, in-range values and the expected label/score relationship; they do not
pin scores to four decimals, since ORT version, CPU instruction set, quantized
kernels and execution provider can move the last digits. Exact-score baselines
belong in a benchmark fixed to one ORT/CPU environment, not in this suite.

The Chinese POS model tokenizes per character, so its PHPT exercises single-
char offsets and tags rather than word-level Chinese POS quality. The
multi-reference NLI case (`035`) verifies per-reference scores stay aligned
with the reference order and `bestReferenceIndex` points at the winning
reference, and that the result carries the `algorithm`, `truncationPolicy`,
`truncation` and `provenance` contract fields.

P2 / out-of-contract follow-ups (no decode path in this slice): GECToR-style
edit-tag prediction (`$KEEP`/`$DELETE`/`$REPLACE`). It needs a new task kind and
a dedicated decoder, and is rejected by the current load-time contract. The
Rewriter seq2seq path (encoder-decoder greedy GEC, fixture `Unbabel/gec-t5_small`,
int8 encoder/decoder graphs + tokenizer, manifest `rewriter_gec_t5`) is
implemented and covered by `041-rewriter-gec-t5-real.phpt` (#350).

CI (`.github/workflows/ci.yml`) runs:

- an Ubuntu 24.04 NTS 8.6 smoke against the released core baseline 0.5.18: it
  builds both the core and this extension, runs the Zend-free engine harness
  (ASan/UBSan), and then the PHPT suite;
- a build-only compat matrix on PHP 8.0–8.5 that compiles and loads the module
  against the baseline core ABI header without the real-model gates;
- a core-HEAD advisory job that repeats the full build + PHPT pipeline against
  core `main` (forward-compat only, not a release blocker).

A separate advisory Windows 2025 job (PHP 8.6, NTS) links the release-fetched
prebuilt Rust staticlib and the module; it installs Hunspell through vcpkg
(`hunspell:x64-windows`, dynamic import library) and configures with
`--with-hunspell=<vcpkg installed root>` to exercise the MSVC Hunspell backend
linkage. It is not a release blocker. The `release-windows` workflow
(`.github/workflows/release-windows.yml`) rebuilds the extension for every PHP
8.0–8.6 NTS/ZTS x64 combination and uploads the PIE zips to the GitHub release;
those release artifacts compile the optional Hunspell backend out, so
SpellChecker degrades to `FEATURE_UNAVAILABLE` there.

The real-model PHPTs run only when their local weights are present; the CoLA
Grammar ONNX is exported locally from a PyTorch checkpoint and dynamically
quantized to uint8 (no pre-exported ONNX was published), and it stays out of the
package. PHPTs skip when the extension or a required asset is absent.
