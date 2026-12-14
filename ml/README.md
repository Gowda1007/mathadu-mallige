# Mathadu Mallige ML Pipeline (`ml/`)

All training/benchmark scripts live here as separate, restartable jobs (never one giant 12-hour script):

1. **Shard Packer (0 GPU hrs)** — `dataset_packer/pack_kannada_shards.py`
   - Round-robin 16 kHz WAV Parquet packer across `ARTPARK-IISc/Vaani`, `ai4bharat/IndicVoices`, `ai4bharat/Shrutilipi`, and `google/fleurs` (with `district` metadata and `0.5s–30.0s` duration filtering).
2. **Local Streamed Benchmark** — `benchmark_kannada_asr.py`
   - Streams `google/fleurs` (`kn_in`) with **0 GB** dataset download to measure CER, WER, and CPU latency.
3. **Stage 1: Multi-Accent Kannada ASR (`2× T4` DDP)** — `kaggle_train_kannada_asr.py`
   - Base weights: `vasista22/whisper-kannada-small` (with `0.5s–30.0s` duration guard, speaker-disjoint eval focus, and `int8` ONNX export; note Conformer-CTC is preferred for zero-KV-cache Rust `ort` deployment).
4. **Stage 2: Govt Text Corpus & Optional Normalizer** — `extract_govt_corpus.py`, `kaggle_generate_dialect_pairs.py`, `kaggle_train_text_normalizer.py`
   - Live dictation uses fast deterministic rules (`kannada_codec` + optional KenLM); `Qwen/Qwen2.5-0.5B-Instruct` QLoRA is strictly optional/post-utterance and preserves verbatim transcripts.
5. **Stage 3: Expressive Kannada TTS + Privacy Audit** — `kaggle_train_kannada_tts.py`
   - Aligned to `ai4bharat/indic-parler-tts` (prompt-conditioned Kannada emotions & demographic/regional captions, no voice cloning) with speaker-leakage checks.
6. **Kaggle Runner** — `kaggle_runner.py` (`push` / `status` / `output`, reads `KAGGLE_API` from `.env`, private by default).
7. **Alignment, 32-District Lexicon & Local Test UI** — `align_and_audit_shards.py`, `shard_cache.py`, `export_clean_asr_shards.py`, `verify_and_backcheck_dataset.py`, `kannada_grammar.py`, `kannada_spellcheck.py`, `kannada_ai_suite.py`, `asr_test_server.py`, `asr_test_ui.html`.
   - `verify_and_backcheck_dataset.py` enforces zero overlap against `multi_accent_manifest.jsonl` (`827` held-out clips; `647` overlapping clips quarantined before Kaggle upload, leaving `33,181` verified clips / `71.34h`).
