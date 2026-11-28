# Mathadu Mallige

Mathadu Mallige is an offline Windows desktop bridge built with Tauri 2. The
Rust workspace keeps the deterministic Kannada codec independent from the
desktop shell.

## Workspace

- `src/` — React and TypeScript frontend shell; feature UI is not part of
  Milestone 1.
- `src-tauri/` — Tauri 2 desktop application.
- `crates/kannada_codec/` — standalone Unicode and legacy Nudi converter.

Run the codec tests from the workspace root with `cargo test -p kannada_codec`.
