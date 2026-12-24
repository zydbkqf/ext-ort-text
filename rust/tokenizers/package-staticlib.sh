#!/usr/bin/env bash
# Package the compiled Rust tokenizer staticlib into a release asset tarball.
#
# Usage: package-staticlib.sh <os>-<arch> [output-dir]
#
# The tarball keeps the rust/tokenizers/prebuilt/<os>-<arch>/ relative layout,
# so it unpacks straight into the extension source tree before building.
# Assets are published to the fixed `tokenizers-prebuild` release; re-uploading
# the same target overwrites its previous tarball (use --clobber below).
set -euo pipefail

target="${1:?target required, e.g. linux-x86_64}"
outdir="${2:-$PWD/dist}"

case "$target" in
  linux-x86_64|linux-aarch64|darwin-aarch64)
    archive=libtokenizers.a
    ;;
  windows-x64)
    archive=tokenizers.lib
    ;;
  *)
    echo "unsupported target: $target" >&2
    exit 2
    ;;
esac

crate_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$crate_dir/prebuilt/$target/$archive"
test -f "$src" || src="$crate_dir/target/release/$archive"
test -f "$src" || { echo "release archive not found: $src" >&2; exit 1; }

name="tokenizers-staticlib-$target"
stage="$(mktemp -d)"
rel="rust/tokenizers/prebuilt/$target"
mkdir -p "$stage/$rel"
cp "$src" "$stage/$rel/$archive"

mkdir -p "$outdir"
tarball="$outdir/$name.tar.gz"
tar -czf "$tarball" -C "$stage" rust

if command -v sha256sum >/dev/null 2>&1; then
  ( cd "$outdir" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256" )
else
  ( cd "$outdir" && shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256" )
fi

rm -rf "$stage"

echo "$tarball"
echo "Upload with: gh release upload tokenizers-prebuild $tarball $outdir/$name.tar.gz.sha256 --clobber"
