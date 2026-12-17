# Mathadu Mallige v3 ASR Pipeline (`v0.3.0`)

## Architecture

- **Primary Offline Engine (`src-tauri/src/indic_ctc.rs`, `src-tauri/src/asr.rs`):**
  - **Preprocessor:** `preprocessor.onnx` (Conv1d-STFT 80-mel frontend, `ml/export_preprocessor_onnx.py`).
  - **Encoder:** FP32 `encoder.onnx` + `encoder.onnx.data` (note: int8 encoder quantization degraded attention to `144/145` blanks, so encoder remains FP32).
  - **CTC Decoder:** `ctc_decoder_int8.onnx` + `ctc_decoder_int8.onnx.data` with pure-Rust prefix-beam decoding and `vocab.json` / `language_masks.json`.
  - **Language Model Rescoring:** Pure-Rust ARPA 5-gram scorer (`kannada_5gram.arpa`, `10.33 MB`, `54,615` lines, trained via `ml/train_kannada_arpa_v3.py` with `3,372` Kanglish + `69` dialect words enforced).
  - **Fallback Engine:** Whisper `kannada-asr-int8` remains bundled and used if `indic-conformer-ctc-int8` is absent.

## 827-Clip Held-Out Benchmark (`multi_accent_manifest.jsonl`)

| Engine | Runtime | CER | WER |
| --- | --- | --- | --- |
| Whisper v2 baseline | CPU INT8 | 29.36% | 66.64% |
| SPRINGLab Zipformer | CUDA | 31.41% | 72.45% |
| IndicConformer Python CTC | CPU ONNX | 11.74% | 40.06% |
| IndicConformer Python RNNT | CPU ONNX | 11.14% | 37.17% |
| **Rust IndicConformer CTC + 5-gram ARPA (`v0.3.0`)** | **CPU ONNX** | **11.71%** | **39.60%** |

## 8 Locked Dialect & Casual Classes (`ml/data/v3_distill_shards/`)

- `Kittur Karnataka`, `Kalyana Karnataka`, `Old Mysuru`, `Karavali / Coastal`, `Malnad & Central`, `Bengaluru & East`, `Kanglish / Urban`, `Standard / Formal` (merged `Standard / Formal` + `News / Radio`).
- `53` clean non-YouTube shards (`52,489` clips); `823` held-out eval matches, `1,908` rejected clips, and `221` YouTube clips excluded.

## Resumable Pipeline & Verification

- Resumable runner: `ml/run_all_v3_resume.bat` / `ml/run_all_v3_resume.ps1`
- Rust workspace tests: `cargo test --workspace` (`42/42` passed)
- Desktop release build: `npm.cmd run tauri build` (`v0.3.0` `.msi` + NSIS `-setup.exe`; `indic-conformer-ctc-int8` resolved from `models_directory()` or `../ml/data/indic_conformer_ctc_int8/` due to WiX's `2 GiB` CAB limit).
