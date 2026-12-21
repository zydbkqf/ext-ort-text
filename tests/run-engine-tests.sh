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
sanitize="${SANITIZE:-0}"
out="/tmp/ort_text_engine_tests"

flags="-std=c++17 -g -O1 -fno-common"
if [[ "$sanitize" == "1" ]]; then
  flags="$flags -fsanitize=address,undefined -fno-omit-frame-pointer"
fi

# Zend-free pure sources: numeric/decode/score/match engines, the rule engines,
# the UTF-16 offset base and the error-code table.  No core bridge, Zend parser
# or runner source.
sources="src/model/engine_numeric.cpp \
src/model/engine_decode.cpp \
src/model/engine_score.cpp \
src/model/engine_match.cpp \
src/id_batch.cpp \
src/rule/graph_rank.cpp \
src/rule/text_rank_engine.cpp \
src/rule/keyword_extractor.cpp \
src/rule/sentence_segmenter.cpp \
src/base/utf8_offset.cpp \
src/base/word_splitter.cpp \
src/base/sentence_break.cpp \
src/text_error.cpp"

"$cxx" $flags -Isrc \
  tests/native_engine_stress.cpp $sources \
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
