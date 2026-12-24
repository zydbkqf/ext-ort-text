PHP_REQUIRE_CXX()

PHP_ADD_INCLUDE([$abs_srcdir/src])
PHP_ADD_INCLUDE([$abs_srcdir/thirdparty/utf8proc/include])
PHP_ADD_INCLUDE([$abs_srcdir/thirdparty/fasttext/src])
PHP_ADD_INCLUDE([$abs_srcdir/thirdparty/cppjieba/include])
PHP_ADD_INCLUDE([$abs_srcdir/thirdparty/cppjieba/include/cppjieba])

dnl --- Hunspell (optional, dynamic link to the system shared library) ---------
dnl Off by default: without --with-hunspell the SpellChecker shell degrades to
dnl FEATURE_UNAVAILABLE. An explicit --with-hunspell[=DIR] probes the system
dnl Hunspell headers and import library; a missing dependency aborts configure
dnl rather than leaving a half-linked module. The library is linked dynamically,
dnl not vendored; no Hunspell source ships in this package.
AC_ARG_WITH([hunspell],
  [AS_HELP_STRING([--with-hunspell[=DIR]], [link against the system Hunspell shared library])],
  [PHP_HUNSPELL=$withval],
  [PHP_HUNSPELL=no])

if test "$PHP_HUNSPELL" != "no"; then
  ORTT_HUNSPELL_DIR=""
  if test "$PHP_HUNSPELL" != "yes"; then
    ORTT_HUNSPELL_DIR="$PHP_HUNSPELL"
  fi
  if test -n "$ORTT_HUNSPELL_DIR"; then
    if test -f "$ORTT_HUNSPELL_DIR/include/hunspell/hunspell.hxx"; then
      PHP_ADD_INCLUDE([$ORTT_HUNSPELL_DIR/include/hunspell])
    elif test -f "$ORTT_HUNSPELL_DIR/include/hunspell.hxx"; then
      PHP_ADD_INCLUDE([$ORTT_HUNSPELL_DIR/include])
    else
      AC_MSG_ERROR([hunspell.hxx not found under $ORTT_HUNSPELL_DIR/include; pass a valid Hunspell prefix])
    fi
    ortt_hs_libname=""
    for ortt_hs_cand in hunspell-1.7 hunspell-1 hunspell; do
      for ortt_hs_suf in dylib so a; do
        if test -f "$ORTT_HUNSPELL_DIR/lib/lib$ortt_hs_cand.$ortt_hs_suf"; then
          ortt_hs_libname="$ortt_hs_cand"
          break 2
        fi
      done
    done
    if test -z "$ortt_hs_libname"; then
      AC_MSG_ERROR([hunspell library not found under $ORTT_HUNSPELL_DIR/lib])
    fi
    ORT_TEXT_SHARED_LIBADD="$ORT_TEXT_SHARED_LIBADD -L$ORTT_HUNSPELL_DIR/lib -l$ortt_hs_libname"
    AC_DEFINE([HAVE_ORT_TEXT_HUNSPELL], [1], [Define to 1 to link the system Hunspell backend.])
  else
    PKG_CHECK_MODULES([HUNSPELL], [hunspell],
      [CPPFLAGS="$CPPFLAGS $HUNSPELL_CFLAGS"
       CFLAGS="$CFLAGS $HUNSPELL_CFLAGS"
       CXXFLAGS="$CXXFLAGS $HUNSPELL_CFLAGS"
       ORT_TEXT_SHARED_LIBADD="$HUNSPELL_LIBS $ORT_TEXT_SHARED_LIBADD"],
      [AC_MSG_ERROR([hunspell pkg-config module not found; install libhunspell-dev or pass --with-hunspell=DIR])])
    ORTT_HUNSPELL_HDR=""
    for ortt_inc in $(echo "$HUNSPELL_CFLAGS" | tr ' ' '\n' | sed 's/^-I//'); do
      if test -f "$ortt_inc/hunspell.hxx"; then
        ORTT_HUNSPELL_HDR="$ortt_inc/hunspell.hxx"
        break
      fi
    done
    if test -z "$ORTT_HUNSPELL_HDR"; then
      AC_MSG_ERROR([hunspell.hxx not found; install the Hunspell development package or pass --with-hunspell=DIR])
    fi
    AC_DEFINE([HAVE_ORT_TEXT_HUNSPELL], [1], [Define to 1 to link the system Hunspell backend.])
  fi
fi

dnl The C++ standard applies to the C++ translation units only; the vendored
dnl utf8proc C source is compiled by the C compiler and must not receive a
dnl `-std=c++17` flag.
dnl Hardening: hide the default ELF/ Mach-O export (the module entry is already
dnl `ZEND_DLEXPORT`/`PHPAPI`-annotated), strengthen stack smashing protection,
dnl and enable fortified string/buffer checks.  The module entry stays visible.
CXXFLAGS="$CXXFLAGS -std=c++17 -fvisibility=hidden -fstack-protector-strong"
CFLAGS="$CFLAGS -fvisibility=hidden -fstack-protector-strong"
CPPFLAGS="$CPPFLAGS -D_FORTIFY_SOURCE=2"

dnl This self-contained build always ships the extension as a dynamic module.
ext_shared=yes

dnl Let the platform pick its default C++ runtime, like the core extension.
case $host_os in
  darwin*|freebsd*|openbsd*|netbsd*)
    PHP_ADD_LIBRARY([c++], [1], [ORT_TEXT_SHARED_LIBADD])
    ;;
  *)
    PHP_ADD_LIBRARY([stdc++], [1], [ORT_TEXT_SHARED_LIBADD])
    ;;
esac

dnl --- Core public ABI header (resolved at runtime, not linked) -------------
dnl The text extension only consumes the versioned C ABI; it does not link
dnl against core or ORT.  Locate the ABI header in the sibling/nested core
dnl checkout or in an already-installed core include dir; a missing header
dnl means the core sources/headers are not available for this build.
ORT_TEXT_CORE_HEADER=""
for ortt_core_cand in \
  "$abs_srcdir/../ext-onnxruntime/include" \
  "$abs_srcdir/ext-onnxruntime/include" \
  "$($PHP_CONFIG --include-dir)/include" \
  "$($PHP_CONFIG --include-dir)"; do
  if test -f "$ortt_core_cand/php_ort_core_api.h"; then
    ORT_TEXT_CORE_HEADER="$ortt_core_cand/php_ort_core_api.h"
    PHP_ADD_INCLUDE([$ortt_core_cand])
    break
  fi
done
if test -z "$ORT_TEXT_CORE_HEADER"; then
  AC_MSG_ERROR([core ABI header php_ort_core_api.h not found; place the sibling ext-onnxruntime checkout beside this extension, or install the onnxruntime core extension first])
fi

dnl Probe whether the core extension is already loaded in the target PHP.
dnl Informational only: the module resolves the core ABI lazily at runtime,
dnl so a build-only checkout without the loaded core is not rejected here.
AC_MSG_CHECKING([whether the onnxruntime core extension is loaded])
if "$PHP_EXECUTABLE" -r 'exit(extension_loaded("onnxruntime") ? 0 : 1);' 2>/dev/null; then
  AC_MSG_RESULT([yes])
else
  AC_MSG_RESULT([no; the core ABI is resolved lazily at first use; load onnxruntime before calling model runners])
fi

dnl dl is required for dlsym on Linux; macOS provides it in the system runtime.
case $host_os in
  linux*)
    PHP_ADD_LIBRARY([dl], [1], [ORT_TEXT_SHARED_LIBADD])
    ;;
esac

dnl --- Rust-backed tokenizer static library -------------------------------
dnl The tokenizer wraps the upstream `tokenizers` Rust crate as a staticlib
dnl linked straight into the dynamic module.  The archive comes from one of
dnl these sources, in priority order:
dnl   1. A prebuilt archive: an explicit --with-rust-staticlib=PATH, the
dnl      platform-matched archive under rust/tokenizers/prebuilt/, or the
dnl      matching archive fetched from the latest GitHub release when no local
dnl      copy is present.  A prebuilt archive lets the consumer build the
dnl      extension without a Rust toolchain; it is treated as a read-only link
dnl      dependency.
dnl   2. A cargo-built archive: cargo is located on PATH or ~/.cargo/bin and
dnl      the staticlib is built at configure time (and rebuilt by make when a
dnl      Rust source or the manifest changes).
dnl If neither a prebuilt archive nor a cargo toolchain is available the build
dnl aborts: a consumer install should ship a prebuilt staticlib rather than
dnl requiring Rust.
AC_ARG_WITH([rust-staticlib],
  [AS_HELP_STRING([--with-rust-staticlib=PATH], [prebuilt Rust tokenizer static archive to link, skipping cargo])],
  [ORTT_RUST_STATICLIB=$withval],
  [ORTT_RUST_STATICLIB=""])

ORT_TEXT_RUST_DIR="$abs_srcdir/rust/tokenizers"

# Map the autoconf host tuple to the prebuilt directory name.  The archive is
# platform/arch specific, so a prebuilt archive for another target must not
# be silently linked.  darwin-x86_64 (macOS Intel) ships no prebuilt archive:
# that target always builds from cargo, even if an archive were dropped here.
case $host_os in
  linux*)   ORTT_OS=linux ;;
  darwin*)  ORTT_OS=darwin ;;
  *)        ORTT_OS="" ;;
esac
case $host_cpu in
  x86_64|amd64) ORTT_ARCH=x86_64 ;;
  aarch64|arm64) ORTT_ARCH=aarch64 ;;
  *)             ORTT_ARCH="" ;;
esac

ortt_prebuilt_allowed=yes
if test "$ORTT_OS" = "darwin" && test "$ORTT_ARCH" = "x86_64"; then
  ortt_prebuilt_allowed=no
fi
ORT_TEXT_RUST_ARCHIVE=""
ORT_TEXT_RUST_CARGO=""
ORT_TEXT_RUST_SOURCES=""

# 1a. Explicit prebuilt archive path.
if test -n "$ORTT_RUST_STATICLIB" && test "$ORTT_RUST_STATICLIB" != "no"; then
  if test -f "$ORTT_RUST_STATICLIB"; then
    ORT_TEXT_RUST_ARCHIVE="$ORTT_RUST_STATICLIB"
  else
    AC_MSG_ERROR([--with-rust-staticlib: archive not found: $ORTT_RUST_STATICLIB])
  fi
# 1b. Platform-matched prebuilt archive under the repo tree.
elif test -n "$ORTT_OS" && test -n "$ORTT_ARCH" && test "$ortt_prebuilt_allowed" = "yes"; then
  ortt_prebuilt="$ORT_TEXT_RUST_DIR/prebuilt/$ORTT_OS-$ORTT_ARCH/libtokenizers.a"
  if test -f "$ortt_prebuilt"; then
    ORT_TEXT_RUST_ARCHIVE="$ortt_prebuilt"
  fi
fi

# 1c. No local archive: fetch the matching prebuilt archive from the fixed
#     `tokenizers-prebuild` release. A download/extract failure falls through to
#     the cargo toolchain below; it does not abort configure.
if test -z "$ORT_TEXT_RUST_ARCHIVE" && test -n "$ORTT_OS" && test -n "$ORTT_ARCH" && test "$ortt_prebuilt_allowed" = "yes"; then
  ortt_asset="tokenizers-staticlib-$ORTT_OS-$ORTT_ARCH.tar.gz"
  ortt_url="https://github.com/zydbkqf/ext-ort-text/releases/download/tokenizers-prebuild/$ortt_asset"
  ortt_tmp="$(mktemp -d)"
  ortt_dl_tool=""
  if command -v curl >/dev/null 2>&1; then
    ortt_dl_tool="curl -fL --max-time 60 -o"
  elif command -v wget >/dev/null 2>&1; then
    ortt_dl_tool="wget -q -O"
  fi
  if test -n "$ortt_dl_tool"; then
    ortt_dl_archive="$ortt_tmp/$ortt_asset"
    if $ortt_dl_tool "$ortt_dl_archive" "$ortt_url" && \
       tar -xzf "$ortt_dl_archive" -C "$ortt_tmp" && \
       test -f "$ortt_tmp/rust/tokenizers/prebuilt/$ORTT_OS-$ORTT_ARCH/libtokenizers.a"; then
      ortt_prebuilt="$ORT_TEXT_RUST_DIR/prebuilt/$ORTT_OS-$ORTT_ARCH/libtokenizers.a"
      mkdir -p "$(dirname "$ortt_prebuilt")"
      cp "$ortt_tmp/rust/tokenizers/prebuilt/$ORTT_OS-$ORTT_ARCH/libtokenizers.a" "$ortt_prebuilt"
      ORT_TEXT_RUST_ARCHIVE="$ortt_prebuilt"
      AC_MSG_CHECKING([fetched prebuilt Rust tokenizer static archive from release])
      AC_MSG_RESULT([$ortt_prebuilt])
    fi
  fi
  rm -rf "$ortt_tmp"
fi

# 2. Fall back to a cargo toolchain and build the archive locally.
if test -z "$ORT_TEXT_RUST_ARCHIVE"; then
  for ortt_cargo_cand in cargo "$HOME/.cargo/bin/cargo"; do
    ortt_cargo_path=$(command -v "$ortt_cargo_cand" 2>/dev/null) && {
      ORT_TEXT_RUST_CARGO="$ortt_cargo_path"
      break
    }
  done
  if test -z "$ORT_TEXT_RUST_CARGO"; then
    AC_MSG_ERROR([no prebuilt Rust tokenizer staticlib for $ORTT_OS-$ORTT_ARCH and cargo not found; supply a prebuilt archive via --with-rust-staticlib or install Rust (https://rustup.rs)])
  fi
  ORT_TEXT_RUST_ARCHIVE="$ORT_TEXT_RUST_DIR/target/release/libtokenizers.a"

  # Every Rust source under src/ becomes a make prerequisite so adding a module
  # file triggers a staticlib rebuild instead of relying on lib.rs alone.
  ORT_TEXT_RUST_SOURCES=$(cd "$ORT_TEXT_RUST_DIR" && find src -name '*.rs' -print | sed "s|^|$ORT_TEXT_RUST_DIR/|")

  AC_MSG_CHECKING([building Rust tokenizer static library with $ORT_TEXT_RUST_CARGO])
  ( cd "$ORT_TEXT_RUST_DIR" && "$ORT_TEXT_RUST_CARGO" build --release ) ||
    AC_MSG_ERROR([failed to build the Rust tokenizer static library])
  if test ! -f "$ORT_TEXT_RUST_ARCHIVE"; then
    AC_MSG_ERROR([Rust static library not produced: $ORT_TEXT_RUST_ARCHIVE])
  fi
  AC_MSG_RESULT([yes])
else
  AC_MSG_CHECKING([using prebuilt Rust tokenizer static library])
  if test ! -s "$ORT_TEXT_RUST_ARCHIVE"; then
    AC_MSG_ERROR([prebuilt Rust static library is empty or missing: $ORT_TEXT_RUST_ARCHIVE])
  fi
  AC_MSG_RESULT([$ORT_TEXT_RUST_ARCHIVE])
fi

ORT_TEXT_SHARED_LIBADD="$ORT_TEXT_RUST_ARCHIVE $ORT_TEXT_SHARED_LIBADD"

# The archive is an explicit link dependency (not just a link argument): when a
# Rust source or the manifest changes, make relinks the module against the rebuilt
# staticlib instead of silently keeping the stale configure-time archive.
ORT_TEXT_SHARED_DEPENDENCIES="$ORT_TEXT_RUST_ARCHIVE"

case $host_os in
  darwin*)
    dnl CCRandomGenerateBytes comes from the Security framework.
    ORT_TEXT_SHARED_LIBADD="$ORT_TEXT_SHARED_LIBADD -framework Security"
    ;;
  linux*)
    PHP_ADD_LIBRARY([pthread], [1], [ORT_TEXT_SHARED_LIBADD])
    PHP_ADD_LIBRARY([m], [1], [ORT_TEXT_SHARED_LIBADD])
    ;;
esac

PHP_SUBST([ORT_TEXT_SHARED_LIBADD])
PHP_SUBST([ORT_TEXT_SHARED_DEPENDENCIES])
PHP_SUBST([ORT_TEXT_RUST_CARGO])
PHP_SUBST([ORT_TEXT_RUST_DIR])
PHP_SUBST([ORT_TEXT_RUST_ARCHIVE])
PHP_SUBST([ORT_TEXT_RUST_SOURCES])

PHP_NEW_EXTENSION([ort_text],
  [src/text.cpp src/text_error.cpp src/core_bridge.cpp src/id_batch.cpp src/zval_parse.cpp \
   src/base/utf8_offset.cpp src/base/word_splitter.cpp src/base/sentence_break.cpp src/base/asset_path.cpp \
   src/base/sha256.cpp src/base/lemma_key.cpp src/base/grapheme.cpp src/base/sentence_spans.cpp \
   src/capability_report.cpp \
   src/rule/graph_rank.cpp src/rule/text_rank_engine.cpp src/rule/sentence_segmenter.cpp src/rule/keyword_extractor.cpp src/rule/completer.cpp src/rule/readability.cpp src/rule/lemmatizer.cpp \
   src/tokenizer/tokenizer_adapter.cpp src/tokenizer/tokenizer_error.cpp \
   src/engine/fasttext_lid_adapter.cpp src/engine/jieba_adapter.cpp \
  src/engine/hunspell_adapter.cpp \
  src/spell/cjk_spell_engine.cpp \
   src/morph/en_rules.cpp src/morph/ud_features.cpp src/morph/paradigm_table.cpp src/morph/morph_engine.cpp \
   thirdparty/utf8proc/utf8proc.c \
   thirdparty/fasttext/src/args.cc thirdparty/fasttext/src/autotune.cc thirdparty/fasttext/src/densematrix.cc \
   thirdparty/fasttext/src/dictionary.cc thirdparty/fasttext/src/fasttext.cc thirdparty/fasttext/src/loss.cc \
   thirdparty/fasttext/src/matrix.cc thirdparty/fasttext/src/meter.cc thirdparty/fasttext/src/model.cc \
   thirdparty/fasttext/src/productquantizer.cc thirdparty/fasttext/src/quantmatrix.cc thirdparty/fasttext/src/utils.cc \
   thirdparty/fasttext/src/vector.cc \
   src/model/backend_contract.cpp src/model/engine_numeric.cpp src/model/engine_decode.cpp \
   src/model/engine_score.cpp src/model/engine_match.cpp src/model/pair_budget.cpp src/model/model_runner.cpp \
   src/model/session_io.cpp \
   src/dependency/dependency_aligner.cpp src/dependency/dependency_decoder.cpp \
   src/rewrite/rewrite_decode.cpp src/rewrite/rewrite_guard.cpp src/rewrite/rewrite_engine.cpp src/rewrite/rewrite_profile.cpp],
  [$ext_shared],,
  [-DZEND_ENABLE_STATIC_TSRMLS_CACHE=1])

# Rebuild the Rust staticlib from its sources/manifest on every `make`, not only
# at configure time; the fragment rule is appended to Makefile.fragments.
PHP_ADD_MAKEFILE_FRAGMENT()
