# Prebuilt Rust tokenizer staticlib

The `nitro_tokenizers` crate compiles to a static archive that is linked straight
into the `ort_text` module.  Supplying a prebuilt archive here lets the
extension be built on a machine that has no Rust toolchain.

## Layout

```
prebuilt/
  <os>-<arch>/
    libnitro_tokenizers.a        # Linux / macOS
    nitro_tokenizers.lib          # Windows (MSVC import archive)
```

| Directory | OS | Arch | Archive |
| --- | --- | --- | --- |
| `linux-x86_64` | Linux | x86_64 | `libnitro_tokenizers.a` |
| `linux-aarch64` | Linux | arm64 | `libnitro_tokenizers.a` |
| `darwin-x86_64` | macOS | x86_64 | `libnitro_tokenizers.a` |
| `darwin-aarch64` | macOS | arm64 | `libnitro_tokenizers.a` |
| `windows-x64` | Windows | x64 | `nitro_tokenizers.lib` |

The configure script (`config.m4` / `config.w32`) picks the directory matching
the host platform and links that archive directly.  An explicit
`--with-rust-staticlib=PATH` (Linux/macOS) or `ORT_TEXT_RUST_STATICLIB`
environment variable (Windows) overrides the lookup.  When no matching archive
is present, configure falls back to a local `cargo build`; if neither exists
the build aborts.

## ABI binding

The archive is bound to the C ABI declared in
`src/tokenizer/nitro_tokenizers_abi.h` (`NITRO_TOKENIZER_ABI_EXPECTED`).  The
adapter checks the archive's `nt_tokenizer_abi_version` at tokenizer init; a
stale archive reports `AbiMismatch`.  Whenever that header changes, **every**
prebuilt archive listed above must be rebuilt.

## Producing an archive

Build on the target platform with the Rust toolchain, then copy the release
archive into the matching directory:

```sh
# from rust/nitro_tokenizers/
cargo build --release
cp target/release/libnitro_tokenizers.a ../../prebuilt/<os>-<arch>/
```

On Windows the release artifact is `target\release\nitro_tokenizers.lib`.

## Packaging

The archive binaries are platform/arch specific and are git-ignored; this
`README.md` is the only committed file under `prebuilt/`.  The system libraries
the Rust archive depends on (Linux: `pthread`/`m`/`dl`; macOS: `Security`
framework; Windows: `ntdll`/`Synchronization`) are added by the configure script
and are not part of the archive.
