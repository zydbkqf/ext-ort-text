# Prebuilt Rust tokenizer staticlib

The `tokenizers` crate compiles to a static archive that is linked straight
into the `ort_text` module.  Supplying a prebuilt archive here lets the
extension be built on a machine that has no Rust toolchain.

## Layout

```
prebuilt/
  <os>-<arch>/
    libtokenizers.a        # Linux / macOS
    tokenizers.lib          # Windows (MSVC import archive)
```

| Directory | OS | Arch | Prebuilt archive |
| --- | --- | --- | --- |
| `linux-x86_64` | Linux | x86_64 | yes |
| `linux-aarch64` | Linux | arm64 | yes |
| `darwin-aarch64` | macOS | arm64 | yes |
| `windows-x64` | Windows | x64 | yes |

No prebuilt archive is shipped for the following targets; configure/build falls
back to a local cargo build, so a Rust toolchain is required:

- `darwin-x86_64` (macOS Intel)
- Windows arm64
- BSD (FreeBSD/OpenBSD/…; any host that is neither Linux nor macOS)

The configure script (`config.m4` / `config.w32`) picks the directory matching
the host platform and links that archive directly.  An explicit
`--with-rust-staticlib=PATH` (Linux/macOS) or `ORT_TEXT_RUST_STATICLIB`
environment variable (Windows) overrides the lookup.  When no matching archive
is present, configure falls back to a local `cargo build`; if neither exists
the build aborts.

## ABI binding

The archive is bound to the C ABI declared in
`src/tokenizer/tokenizers_abi.h` (`TOKENIZERS_ABI_EXPECTED`).  The
adapter checks the archive's `nt_tokenizer_abi_version` at tokenizer init; a
stale archive reports `AbiMismatch`.  Whenever that header changes, **every**
prebuilt archive listed above must be rebuilt.

## Producing an archive

Build on the target platform with the Rust toolchain, then copy the release
archive into the matching directory:

```sh
# from rust/tokenizers/
cargo build --release
cp target/release/libtokenizers.a ../../prebuilt/<os>-<arch>/
```

On Windows the release artifact is `target\release\tokenizers.lib`.

Per-platform host used to produce each release asset:

| Target | Build host | Notes |
| --- | --- | --- |
| `linux-x86_64` | native x86_64 Linux (test server) | native cargo build |
| `linux-aarch64` | arm64 macOS host, native arm64 Linux container | no cross-compile |
| `darwin-aarch64` | arm64 macOS host | native cargo build |
| `windows-x64` | Windows host with MSVC + cargo | release artifact `tokenizers.lib` |

`linux-aarch64` can be produced on an arm64 macOS host via a native arm64
Linux container (no cross-compile).  Run from `rust/tokenizers/`; the release
target is kept in a container-local dir so it never mixes with the darwin
build:

```sh
docker run --rm \
  -v "$PWD:/work:ro" -v "$PWD/prebuilt/linux-aarch64:/out" \
  -e CARGO_TARGET_DIR=/tmp/target -w /work \
  rust:1.100-bookworm \
  bash -c 'cargo build --release && cp /tmp/target/release/libtokenizers.a /out/'
```

## Packaging

The archive binaries are platform/arch specific and are git-ignored; this
`README.md` is the only committed file under `prebuilt/`.  They are published as
assets of the fixed `tokenizers-prebuild` release, separate from the extension's
versioned release, named `tokenizers-staticlib-<os>-<arch>.tar.gz`; each archive
keeps the `rust/tokenizers/prebuilt/<os>-<arch>/` relative layout, so it
unpacks straight into the repo tree before building.  When no local archive is
present, configure fetches the matching asset from that release; a failed fetch
falls back to a local cargo build.  Package a built target
with `rust/tokenizers/package-staticlib.sh <os>-<arch>`, then upload the tarball
and its `.sha256` to the `tokenizers-prebuild` release (re-uploading overwrites
the previous tarball).  The system libraries
the Rust archive depends on (Linux: `pthread`/`m`/`dl`; macOS: `Security`
framework; Windows: `ntdll`/`Synchronization`) are added by the configure script
and are not part of the archive.
