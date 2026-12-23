# Rebuild the Rust staticlib when its source or manifest changes.  The archive is
# otherwise produced once at configure time, so editing lib.rs would leave the
# module linked against a stale staticlib.  When a new Rust source file is added
# under rust/nitro_tokenizers/src/, list it in this rule's prerequisites.
$(ORT_TEXT_RUST_ARCHIVE): $(srcdir)/rust/nitro_tokenizers/src/lib.rs $(srcdir)/rust/nitro_tokenizers/Cargo.toml $(srcdir)/rust/nitro_tokenizers/Cargo.lock
	$(ORT_TEXT_RUST_CARGO) build --release --manifest-path $(srcdir)/rust/nitro_tokenizers/Cargo.toml
