# Mathadu Mallige (`mathadu-mallige`)

**Modern Kannada Voice. Classic Nudi Support.**

A Windows 11 Tauri v2 system-tray application. A phone on the same LAN scans a QR code, the user dictates Kannada/Kanglish on the phone, and the PC types it live into the focused application as either **Unicode Kannada** (Word, Chrome, VS Code) or **Legacy Nudi ASCII** (CorelDRAW, PageMaker, legacy DTP software). Fully offline: zero external API calls, zero telemetry, zero cloud dependencies.

---

## Current Project State
- **M1 (`kannada_codec`)**: Implemented; verify golden + round-trip tests in workspace.
- **M2 (Axum LAN WebSocket server + QR + `mobile.html`)**: Implemented.
- **M3 (Win32 `SendInput` injector)**: Implemented.
- **M4 (System tray + desktop UI + `mode_sync`)**: Code written in `src-tauri/src/lib.rs`, `src-tauri/src/server.rs`, `src/main.tsx`, and `src/style.css`, **pending `cargo test` and `npx tauri dev` runtime verification** (was blocked on missing MSVC `link.exe`).
- **Next**: Verify M1–M4 -> M4b (Security hardening) -> M5 (LAN picker, keystroke delay, NSIS installer) -> v0.1.0 manual gate -> M6 (Font installer) -> M7 (Low-latency client) -> Voice design gate -> M9 & M8 (Kanglish layer + offline PC ASR).

---

## Architecture & Tech Stack
- **Shell**: Tauri v2 ONLY (`src-tauri/` Rust backend, `src/` React + TypeScript frontend). Never use Tauri 1.x patterns.
- **Target OS**: Windows 11 (design hardware/OS touchpoints behind traits so macOS/Linux support can be added cleanly later).
- **LAN Server**: `axum` 0.8 (with `ws` feature) + `tokio` + `local-ip-address` + `qrcode`. Embed `mobile.html` via `include_str!` so the `.exe` is self-contained.
- **Encoding (`crates/kannada_codec`)**: Pure, deterministic, rule-based Rust crate for `Unicode <-> Legacy Nudi ASCII`. Zero Tauri or Windows dependencies. Never use ML or external APIs for deterministic script conversion. Unicode is the canonical source of truth; document any lossy `Nudi -> Unicode` ambiguities.
- **Keystroke Injection**: Win32 `SendInput` via `windows-rs`, abstracted behind a trait for unit testing.
  - **Unicode mode**: Send UTF-16 code units via `KEYEVENTF_UNICODE`.
  - **Legacy Nudi mode**: Map Nudi bytes (`0x00..=0xFF`) through an explicit **CP1252-to-Unicode lookup table** (critical: bytes `0x80..=0x9F` map to distinct Unicode codepoints, e.g., `0x91 -> U+2018`, `0x93 -> U+201C`), then send those UTF-16 code units via `KEYEVENTF_UNICODE`. Never cast `u8 as u16` directly, never rely on virtual-key codes, and never use AutoHotKey.
- **Strict Offline & Privacy Rule**: Zero external network calls, zero telemetry, zero cloud APIs inside the app. Never log or persist received dictated text or keystrokes to disk, stdout logs, or error strings.

---

## Skills (`.claude/skills/`)
Load the relevant `SKILL.md` before writing code. If a required skill is missing on disk, **STOP and tell the user**—never invent skill contents.
- **Tauri v2** (`.claude/skills/tauri/` — Impertio `Tauri-2-Claude-Skill-Package` only): `tauri-agents-project-scaffolder`, `tauri-impl-project-setup`, `tauri-syntax-commands`, `tauri-syntax-permissions`, `tauri-errors-build`. Do not mix in other Tauri skill packs.
- **UI / UX**: `frontend-design` (desktop tray window and mobile web client).
- **Debugging**: `systematic-debugging` (mandatory before editing code on any Rust compile/link error, `SendInput` issue, WebSocket failure, or Tauri capability/IPC error).
- **Verification**: `verification-before-completion` (mandatory before marking any phase or milestone `DONE`).
- **Workflow / Regression Skills**: `skill-creator` (only when proposing reusable Kannada regression-testing workflows; ask user approval before saving new skills).

---

## Security Rules (Mandatory — Remote Input Service)
1. **Lifecycle**: Bind and serve the WebSocket/HTTP server only while an active session exists; stop on app quit and cleanly rotate/disconnect on token reset.
2. **Token Auth**: Require a cryptographically random token of **at least 8 alphanumeric characters** on WebSocket handshake, verified with **constant-time comparison**.
3. **Brute-Force Protection**: Rate-limit handshake attempts per client IP and temporarily lock out IPs after repeated invalid tokens.
4. **Origin & Port**: Validate the `Origin` header on WebSocket upgrade; bind to an OS-assigned ephemeral/random port (avoid hardcoded predictable ports).
5. **Single-Client Pairing**: Allow only **one** active paired phone/client at a time; reject any second device until the user resets the session token.
6. **Token Reset**: "Reset Token" immediately closes all active WebSocket connections, invalidates the previous token/QR, generates a fresh token, and updates the QR code.
7. **Zero Data Retention**: Never write dictated text to disk, logs, or error messages.
8. **Known Platform Limits (Document in README)**: Win32 `SendInput` cannot inject into elevated (Administrator) windows due to Windows UIPI; the Tauri window must never steal focus from the target editor during injection.

---

## Encoding & Font Rules
- **Codec Profiles (`crates/kannada_codec`)**:
  - Keep conversion deterministic and modular behind an `EncodingProfile` enum/trait, starting with `NudiBaraha`. Future ShreeLipi, Akruti, and other legacy profiles must be addable without breaking M1–M5.
- **Sanchaya Reference & License Hygiene (`kannada_codec`)**:
  - Use [Sanchaya's Kannada Font Converter](https://github.com/sanchaya/kannada-font-converter) as an external reference for clean-room verification. It covers 15 legacy ASCII encodings, including Nudi/Baraha, ShreeLipi, SriLipi 850, Shree Deccan, Akruti, Prakashak, Surabhi, ISM Nandi, Dharma ILs, Janna, Suchi Kan, and WinKey.
  - Before using it, inspect the repository's `LICENSE`. The converter is GPL-3.0. If this repository is MIT/Apache-2.0—or has no explicit GPL-3.0 authorization—use Sanchaya only as an external oracle for golden expectations; never copy its GPL-3.0 code or mapping tables. Directly porting those tables requires the user's explicit decision to switch the repository/crate to GPL-3.0 and full Sanchaya attribution.
  - Cross-check clean-room golden cases for reph reordering, vattakshara-before-vowel ordering, double vattakshara (`ತ್ರ` / `ಸ್ತ್ರೀ`), `ZWJ` / `ZWNJ`, and split vowel signs.
- **Golden & Round-Trip Tests**:
  - Maintain golden tests (`known Unicode -> verified Nudi byte array`) alongside round-trip tests.
  - Mandatory test words: `ಕರ್ನಾಟಕ`, `ಸರ್ವಜ್ಞ`, `ಸ್ತ್ರೀ`, `ಲಕ್ಷ್ಮೀ`, `ಜ್ಞಾನ`.
  - Explicitly test reph reordering, vattakshara-before-vowel ordering, double vattakshara (`ತ್ರ` / `ಸ್ತ್ರೀ`), `ZWJ` (`U+200D`), `ZWNJ` (`U+200C`), split vowel signs (`ೈ`, `ೊ`, `ೋ`, `ೌ`), vocalic `ಋ` / `ೃ`, anusvara (`ಂ`), visarga (`ಃ`), Kannada digits (`೦–೯`), and ASCII punctuation that collides with Nudi glyph codes.
  - Never guess unverified Nudi byte mappings—mark them `UNSURE` and ask the user.
- **Font Licensing & Distribution (M6 — Font Installer)**:
  - **Pack 1 — Redistributable Unicode Kannada fonts**: Bundle only fonts whose upstream repository contains an explicitly verified SIL OFL-1.1 or GPL license. Include each font's license file (`OFL.txt` / `LICENSE`) and author attribution in the bundle.
    - **Classic & Revival Print sub-pack**: Candidate Sanchaya fonts are `Karnata F Kittel` (`sanchaya/karnata-f-kittel-font`), `Karnata Bandipur` (`sanchaya/karnata-bandipur`), `Ambarisha`, `Hind Mysuru`, and `Anchu`; include each only after verifying an explicit `OFL.txt` in its own repository. Other classic print candidates are `Tiro Kannada`, `Benne`, `Gubbi`, `Navilu`, and `Lohit Kannada`, subject to the same license verification.
    - **Modern UI & Display sub-pack**: Candidate fonts are `Noto Sans Kannada`, `Noto Serif Kannada`, `Anek Kannada`, `Baloo Tamma 2`, `Hubballi`, and `Akaya Kanadaka`, subject to the same license verification.
    - Do not blindly mirror `sanchaya/fonts`: the catalog mixes OFL, freeware, and proprietary fonts. Skip fonts without an explicit qualifying license (including `Sri-Raju-Fonts`).
  - **Pack 2 — Legacy Nudi fonts**: Never bundle Nudi `.ttf` files or scrape/download them from unofficial mirrors. Detect installed Nudi fonts, provide a user-initiated **Get Official Nudi Fonts (KaGaPa)** button that opens <https://www.kagapa.in/software.php> in the default browser, and provide **Import Nudi .zip / .ttf** for user-selected local files. Extract/import and install per-user under `%LOCALAPPDATA%\Microsoft\Windows\Fonts`, register under `HKCU\Software\Microsoft\Windows NT\CurrentVersion\Fonts`, and never overwrite existing fonts. Opening the official site is an explicit browser action; the app itself remains offline.
- **Open Design Question (Resolve Before M9/M8)**:
  - In Legacy Nudi mode, plain Latin letters render as Kannada glyphs under a Nudi font. Before building Kanglish Legacy handling, ask the user to choose between: (a) bypassing the Nudi router for English runs, (b) transliterating English runs to Kannada script, or (c) prompting/switching fonts.
- **Dataset Hygiene (v2 / M9 & M8)**:
  - Start with deterministic rules + curated lexicon for Kanglish word classification/transliteration; introduce a tiny local ONNX model only if rules demonstrably fall short.
  - Before downloading or using any public dataset (e.g., `ai4bharat/IndicCMix`) or pretrained ASR checkpoint (e.g., IndicConformer ONNX / Whisper), verify exact repository availability, license terms, and gating restrictions.
  - Enforce strict speaker/utterance-disjoint train/validation/test splits, fixed random seeds, and reproducible evaluation scripts. Never use private user chat logs or live dictated user text for training.

---

## Workflow Guardrails
1. **One Phase at a Time**: Never scaffold or implement features from a future phase early.
2. **Mandatory Checks**: After every Rust edit, run `cargo test --workspace`, `cargo clippy --workspace --all-targets`, and `cargo fmt --check`. Run `verification-before-completion` before marking any phase `DONE`.
3. **Destructive Command Gate**: Always ask the user before running `rm`/`del`, `git reset --hard`, `git clean`, `git push --force`, `cargo clean`, or touching files outside the repository.
4. **Progress Tracking**: Maintain `PROGRESS.md` at the repo root with one line per phase (`STATUS | YYYY-MM-DD | commit_hash | notes`).

---

## Milestones
| Phase | Milestone | Done When |
|---|---|---|
| M1 | `kannada_codec` | Golden + round-trip + edge-case tests pass |
| M2 | Axum LAN server, QR, `mobile.html` | Phone pairs with token and sends text |
| M3 | Win32 `SendInput` injector | Unicode + CP1252 Legacy Nudi injection verified |
| M4 | System tray + desktop UI | Tray works, X hides to tray, single instance, IPC + UI verified at runtime |
| M4b | Security hardening | All 8 Security Rules implemented and covered by automated tests |
| M5 | LAN picker, delay, NSIS installer | Interface dropdown, configurable delay, `npm run tauri build` produces `-setup.exe` |
| *Gate* | **v0.1.0 Manual Test** | User verifies Word, CorelDRAW/Nudi, tray hide, and security rejections |
| M6 | Windows Font Installer | Consented per-user installer for verified SIL OFL/GPL Kannada packs (Classic Revival + Modern UI) with license files + license-safe Legacy Nudi detect, official KaGaPa browser link, and local .zip/.ttf import |
| M7 | Low-latency sender client | `TCP_NODELAY`, small deltas, p50/p95 LAN latency telemetry (< 50 ms target) |
| *Gate* | **Legacy English Decision** | User decides English-in-Nudi behavior before voice/Kanglish implementation |
| M9+M8 | Kanglish layer + Offline PC ASR | Word-level Kanglish router + local push-to-talk VAD/ASR pipeline benchmarked |
