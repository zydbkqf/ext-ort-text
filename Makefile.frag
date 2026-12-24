# Rebuild the Rust staticlib when any source or the manifest changes.  The archive
# is otherwise produced once at configure time, so editing a Rust file would
# leave the module linked against a stale staticlib.  `ORT_TEXT_RUST_SOURCES`
# lists every `.rs` under src/ (scanned at configure time); a newly added module
# file needs a re-run of `./configure` to join the prerequisite list.
#
# When a prebuilt archive is used `ORT_TEXT_RUST_CARGO` is empty and no rebuild
# rule is emitted: the prebuilt archive is a read-only link dependency.
ifneq ($(ORT_TEXT_RUST_CARGO),)
$(ORT_TEXT_RUST_ARCHIVE): $(ORT_TEXT_RUST_SOURCES) $(srcdir)/rust/nitro_tokenizers/Cargo.toml $(srcdir)/rust/nitro_tokenizers/Cargo.lock
	$(ORT_TEXT_RUST_CARGO) build --release --manifest-path $(srcdir)/rust/nitro_tokenizers/Cargo.toml
endif
