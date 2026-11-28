# Mathadu Mallige Project Rules: Kannada QR Phone-to-PC Bridge & Legacy Nudi Router (v1)

## Architecture & Stack
- **Shell:** Tauri v2 (Rust backend in `src-tauri/`, minimal React + TypeScript frontend in `src/`).
- **Target OS:** Windows 11.
- **Local Server:** `axum` 0.8 (with `ws` feature) + `tokio` + `local-ip-address` + `qrcode`. Embed the mobile HTML/JS page into the Rust binary via `include_str!` so the final `.exe` is self-contained.
- **Encoding Engine:** Pure, deterministic rule-based Rust crate (`kannada_codec`) for `Unicode <-> Legacy Nudi ASCII`. Never use ML or external APIs for encoding conversion.
- **Input Injection:** Native Win32 `SendInput` via `windows-rs` (`KEYEVENTF_UNICODE` for Unicode mode; virtual/ASCII keystrokes for Legacy Nudi mode). Never use AutoHotKey.
- **Offline Rule:** Zero external API calls, zero telemetry, zero cloud dependencies.

## Required Agent Skills (Installed in `.claude/skills/`)
Always load and follow the matching skill before writing code:
1. **Tauri v2 Scaffolding & Tray Setup:** Use `tauri-agents-project-scaffolder` and `tauri-impl-project-setup` when creating the Tauri v2 workspace, `tauri.conf.json`, and system tray (`TrayIconBuilder` + `MenuBuilder`).
2. **Tauri v2 Commands, State & Permissions:** Use `tauri-syntax-commands` for `#[tauri::command]` + typed TypeScript `invoke` wrappers, and `tauri-syntax-permissions` for capability JSON / TOML permission files. Never use Tauri 1.x patterns.
3. **Tauri Build & IPC Errors:** Use `tauri-errors-build` (and other `tauri-errors/*` skills) alongside `systematic-debugging` whenever Rust compilation, IPC, or capability errors occur.
4. **Desktop & Mobile Gboard UI:** Use Anthropic's `frontend-design` skill when building the desktop QR/mode-switcher window and the mobile voice-input page.
5. **Verification & Custom Skills:** Run `verification-before-completion` before declaring any milestone done. Use Anthropic's `skill-creator` if a repeated Kannada-specific workflow (e.g., Nudi glyph regression testing) needs its own `SKILL.md`.

## Workflow Guardrails
- Work strictly one milestone at a time. Do not scaffold v2 features (`.docx` batch conversion, ONNX ASR, KGP keyboard hook) during v1.
- Run `cargo test` after every Rust edit. Never report Milestone 1 complete until all `kannada_codec` round-trip tests (`ಕರ್ನಾಟಕ`, `ಸರ್ವಜ್ಞ`, `ಸ್ತ್ರೀ`, `ಲಕ್ಷ್ಮೀ`, `ಜ್ಞಾನ`) pass.
- Ask before running destructive shell commands.