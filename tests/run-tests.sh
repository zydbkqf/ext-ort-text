#!/usr/bin/env bash
# Build the text module against the sibling core checkout and run the PHPT
# suite with both modules loaded through a `-n` wrapper (so the environment's
# conf.d cannot preload another copy of the core extension and pollute EXPECT).
#
# The Zend-free engine harness (tests/run-engine-tests.sh) needs no core and
# runs separately.
#
# Environment:
#   CORE_ROOT   sibling core checkout (default ../ext-onnxruntime)
#   JOBS        make parallelism (default 8)
#
# Usage: bash tests/run-tests.sh [extra run-tests.php args]

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${CORE_ROOT:-}" ]]; then
  for cand in "$ROOT/../ext-onnxruntime" "$ROOT/ext-onnxruntime"; do
    if [[ -f "$cand/modules/onnxruntime.so" ]]; then
      CORE_ROOT="$cand"
      break
    fi
  done
  CORE_ROOT="${CORE_ROOT:-$ROOT/../ext-onnxruntime}"
fi
JOBS="${JOBS:-8}"

PHP_BIN="${PHP_BIN:-php}"
if ! PHP_BIN_PATH="$(command -v "$PHP_BIN")"; then
    echo "run-tests: PHP executable not found: $PHP_BIN" >&2
    exit 2
fi
PHP_BIN="$PHP_BIN_PATH"

CORE_MOD="$CORE_ROOT/modules/onnxruntime.so"
if [[ ! -f "$CORE_MOD" ]]; then
    ext_dir="$(php-config --extension-dir 2>/dev/null || true)"
    if [[ -n "$ext_dir" && -f "$ext_dir/onnxruntime.so" ]]; then
        CORE_MOD="$ext_dir/onnxruntime.so"
    fi
fi
if [[ ! -f "$CORE_MOD" ]]; then
    echo "run-tests: core module not found: $CORE_MOD" >&2
    echo "run-tests: build the sibling core extension first" >&2
    exit 2
fi

TEXT_MOD="$ROOT/modules/ort_text.so"
if [[ ! -f "$TEXT_MOD" ]]; then
    echo "run-tests: text module not found: $TEXT_MOD" >&2
    echo "run-tests: build the text extension first" >&2
    exit 2
fi

WRAP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ort-text-tests.XXXXXX")"
trap 'rm -rf "$WRAP_DIR"' EXIT
WRAP="$WRAP_DIR/php-n"
cat > "$WRAP" <<EOF
#!/bin/sh
exec "$PHP_BIN" -n \\
  -d extension="$CORE_MOD" \\
  -d extension="$TEXT_MOD" \\
  "\$@"
EOF
chmod +x "$WRAP"

# Sanity load: both modules resolve.
"$WRAP" --ri onnxruntime >/dev/null
"$WRAP" -r '
if (!extension_loaded("ort_text")) { fwrite(STDERR, "ort_text not loaded\n"); exit(1); }
'

RUNTEST="$(php-config --prefix)/lib/php/build/run-tests.php"
if [[ ! -f "$RUNTEST" ]]; then
    RUNTEST="$ROOT/run-tests.php"
fi

cd "$ROOT"
TEST_PHP_EXECUTABLE="$WRAP" \
TEST_PHP_ARGS="" \
"$PHP_BIN" "$RUNTEST" -q tests/ "$@"
