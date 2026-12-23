#!/usr/bin/env bash
# Build and run the Zend-free engine harness (pooling/activation, subword
# aggregation, BIO merge, rerank scoring, NLI softmax) against synthetic
# tensors.  No core extension, ORT or PHP module is required.
#
#   CXX            C++ compiler (default c++)
#   SANITIZE       set to "1" to build with ASan/UBSan for the sanitizer job
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

cxx="${CXX:-c++}"
cc="${CC:-cc}"
sanitize="${SANITIZE:-0}"
out="/tmp/ort_text_engine_tests"
utf8proc_obj="/tmp/ort_text_utf8proc.o"

flags="-std=c++17 -g -O1 -fno-common"
if [[ "$sanitize" == "1" ]]; then
  flags="$flags -fsanitize=address,undefined -fno-omit-frame-pointer"
fi

# Zend-free pure sources: numeric/decode/score/match engines, the rule engines,
# the UTF-16 offset base, the lemma-key digest base and the error-code table.
# No core bridge, Zend parser or runner source.
sources="src/model/engine_numeric.cpp \
src/model/engine_decode.cpp \
src/model/engine_score.cpp \
src/model/engine_match.cpp \
src/model/pair_budget.cpp \
src/model/model_runner.cpp \
src/model/session_io.cpp \
src/id_batch.cpp \
src/rule/graph_rank.cpp \
src/rule/text_rank_engine.cpp \
src/rule/keyword_extractor.cpp \
src/rule/sentence_segmenter.cpp \
src/base/utf8_offset.cpp \
src/base/word_splitter.cpp \
src/base/sentence_break.cpp \
src/base/sha256.cpp \
src/base/lemma_key.cpp \
src/base/grapheme.cpp \
src/base/sentence_spans.cpp \
src/dependency/dependency_aligner.cpp \
src/dependency/dependency_decoder.cpp \
src/rewrite/rewrite_decode.cpp \
src/rewrite/rewrite_guard.cpp \
src/rewrite/rewrite_profile.cpp \
src/tokenizer/tokenizer_error.cpp \
src/tokenizer/tokenizer_adapter.cpp \
tests/tokenizer_abi_stub.cpp \
src/capability_report.cpp \
src/text_error.cpp"

# utf8proc is a C source: compile it with the C compiler so it never receives
# the C++ standard flag, then link the object into the harness binary.
"$cc" -std=gnu99 -g -O1 -fno-common -Isrc \
  -Ithirdparty/utf8proc/include \
  -c thirdparty/utf8proc/utf8proc.c -o "$utf8proc_obj"

"$cxx" $flags -Isrc -Ithirdparty/utf8proc/include -I../ext-onnxruntime/include \
  tests/native_engine_stress.cpp $sources "$utf8proc_obj" \
  -o "$out"

if [[ "$sanitize" == "1" ]]; then
  if [[ "$(uname -s)" == "Linux" ]]; then
    ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1 \
    "$out"
  else
    ASAN_OPTIONS=detect_leaks=0:abort_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1 \
    "$out"
  fi
else
  "$out"
fi

echo "engine harness: clean"
