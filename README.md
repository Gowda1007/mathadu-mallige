# Mathadu Mallige · ಮಾತಾಡು ಮಲ್ಲಿಗೆ

> **Speak Freely in Kannada.** · **ಸ್ವಚ್ಛಂದವಾಗಿ ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡಿ.**

Mathadu Mallige is an offline cross-OS Kannada voice & typing bridge built with Tauri 2 (Windows 10/11, macOS, and Linux). The Rust workspace keeps the deterministic Kannada codec (`Unicode ↔ Nudi / Legacy`) independent from the desktop shell.

> **Development status:** `v0.2.0`. Windows `.msi` and NSIS `.exe` installers bundle the Stage-2 `kannada-asr-int8` ONNX model (`src-tauri/src/asr.rs`), 32-district lexicon/AI SQLite DBs, and Next.js cross-network phone relay (`phone-qr-web/`) with optional Render ASR (`ml/render_asr/`). Cross-OS CI & `v*` tag releases run in `.github/workflows/{ci,release}.yml`.

## Benchmark Results (Unprompted, 827 Held-Out Clips Across 32 Districts)

From [ml/kaggle_output/multi_accent_unprompted.json](./ml/kaggle_output/multi_accent_unprompted.json):

| Model | WER | CER |
|---|---|---|
| Baseline `vasista22/whisper-kannada-small` | `0.7450` | `0.5425` |
| Stage-1 `kannada-asr-int8` (`unprompted`) | `0.6725` (`-9.73%`) | `0.4573` (`-15.70%`) |
| **Stage-2 `kannada-asr-int8` (`v0.2.0`, 173h v2 corpus)** | **`0.6664`** (`-10.55%`) | **`0.2936`** (`-45.89%`) |

On `10` unseen external OpenSLR-79 clips (`standard_read`, `max_tokens=96` pilot), `unprompted` measured `WER 0.5085 / CER 0.2564` (long-sentence cutoff fixed to `256` tokens in `asr.rs` and `ml/asr_test_server.py`).

## Key Features

- **Minimal Frameless UI & Floating Pill:** Custom glassmorphic Minimize, Hide-to-Tray, and Close controls, speak-to-test (`"ಮಾತಾಡಿ ✓"`) auto-collapse into an always-on-top Floating Pill, and 3 logo-anchored animations (**Bloom**, **Waves**, **Halo**).
- **Karnataka Flower Themes & Flower Rain:** 5 distinct flower palettes (**Mallige**, **Sampige**, **Sevantige**, **Kanakaambara**, **Neelambari**) plus **Seasonal** auto-match, Light/Dark/System themes, dynamic theme-tinted tray/window badges with constant white Mallige petals, and a click-through **Flower Rain** screen overlay during speech/typing.
- **Strict Bilingual UI (English & ಕನ್ನಡ):** Defaults to system language, auto-installs **Noto Sans Kannada** if missing when Kannada is chosen, and enforces 100% EN/KN key coverage + Kannada script validation via `scripts/check-i18n.mjs` at build time.
- **Phone QR Bridge & PC Mic:** Embedded LAN HTTP/WebSocket composer (`mobile.html`) with live streaming, plus PC Mic support with automatic WebView2 denial recovery (`clear_denied_webview_mic_pref`) and non-blocking OS Mic Settings launch.
- **All Nudi Versions, Word/DTP Guard & Hand Typing:** Supports Unicode Kannada, Nudi 01e/4.x, Nudi 5.0/6.0, Baraha, and 15 Sanchaya pivot fonts; detects active Word/DTP apps (`app_context.rs`) for automatic safe Paste Mode; includes **Phonetic (Kanglish)**, **KaGaPa**, and **InScript** hand-typing layouts (`typing_engine.rs`), a **Nudi ↔ Unicode** converter with speech playback, and background OTA release checks.

## Workspace

- `src/` — React + TypeScript desktop UI, strict EN/KN i18n (`src/i18n.ts`), flower themes (`src/style.css`), and click-through `PetalsOverlay`.
- `scripts/check-i18n.mjs` — Build gate verifying every English key has a valid Kannada-script translation.
- `src-tauri/` — Tauri 2 desktop shell, offline INT8 ONNX ASR (`asr.rs`), LAN bridge (`server.rs`), injector (`injector.rs`), font manager (`fonts.rs`), app/keyboard context (`app_context.rs`), typing engine (`typing_engine.rs`), and speech traits (`speech.rs`).
- `crates/kannada_codec/` — Standalone deterministic Unicode ↔ Nudi/Legacy & Kanglish converter.
- `phone-qr-web/` — Optional Next.js + Upstash Redis cross-network phone microphone relay for Vercel.
- `ml/` — Data alignment, 32-district lexicon/grammar suite, Kaggle LoRA trainer, Render ASR (`ml/render_asr/`), and v2 corpus pipeline (`ml/V2_PIPELINE.md`).

> **Clean-clone build note:** `ml/data/` (SQLite lexicon/suite DBs) and `ml/kaggle_output/export/kannada-asr-int8/` (ONNX weights) are gitignored. Place those assets locally before running `npm run tauri build` (since `tauri.conf.json` bundles them as resources).

## Development & Build

```powershell
npm install
npm run build        # runs scripts/check-i18n.mjs, tsc, and vite build
cargo test --workspace
npm run tauri build  # packages .exe, .msi, and NSIS setup
```

For Windows 32-bit targets, build natively with `--target i686-pc-windows-msvc` (with `rustup target add i686-pc-windows-msvc`).

## Contributing & Security

Contributions and bug reports are welcome. Read [CONTRIBUTING.md](./CONTRIBUTING.md), [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md), and [SECURITY.md](./SECURITY.md) before participating. Never include dictated text, pairing tokens, or private IP addresses in issues or logs.

## License

Mathadu Mallige and its Rust workspace crates are licensed under **GPL-3.0-or-later**. See [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
