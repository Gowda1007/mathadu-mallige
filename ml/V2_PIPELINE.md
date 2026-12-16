# Mathadu Mallige v2 — Kannada ASR Data & Training Pipeline

## 1. Corpus Ingestion & Deduplication
- **Sources combined (`ml/ingest_extra_datasets.py`, `ml/merge_and_dedup_shards.py`):**
  - `kathbath` (`46,461` clips / `92.11 h`)
  - `indicvoices` (`14,379` clips / `31.56 h`)
  - `vaani` (`13,858` clips / `28.17 h`, 28 Karnataka districts)
  - `shrutilipi` (`7,119` clips / `12.01 h`)
  - `openslr79` (`2,981` clips / `4.98 h`)
  - `fleurs` (`1,180` clips / `4.18 h`)
- **Deduplication & Leak Guard:** SHA-1 audio hashing (`0` audio dups), `203` text dups dropped, and strict exclusion of all `827` held-out benchmark sentences (`ml/data/multi_accent_bench/multi_accent_manifest.jsonl`).

## 2. Audio Pre-Processing & Forced CTC Alignment (`ml/prepare_v2_aligned.py`)
- **Acoustic Hygiene:** `70 Hz` high-pass filter (`scipy.signal.lfilter`) to remove laptop fan/DC rumble without distorting clean speech.
- **Forced Alignment:** `facebook/mms-1b-all` (`kan`) CTC alignment on GPU (`fp16`) with `±150 ms` silence-edge trimming (`BoundedShardCache`, 22 GB RAM ceiling).
- **Output:** `85,978` clips (`173.0 hours`, `17.71 GB` / `16.50 GiB` across `88` Zstd Parquet shards in `ml/data/shards_v2_aligned/`).

## 3. Multi-Stage Transcript & Kannada Grammar Repair
1. **Stage 1 — Full-Corpus Gemini Audit (`ml/audit_v2_with_gemini.py`):**
   - Audited all `86,753` aligned clips (`REPAIR-only` mode, 8-model Flash rotation) against a `166,400`-word 32-district lexicon (`kannada_32district_lexicon.db` + `kannada_vocab.json`).
   - Strict rule: fix split/merged compounds and clear typos while **preserving authentic regional dialect words** (`ಐತಿ`, `ಹೊಂಟಿವಿ`, `ಅದಾವು`, `ಚಲೋ`, `ಬ್ಯಾರೆ`).
2. **Stage 2 — GPU CTC A/B + Lexicon Verification (`ml/verify_repairs_with_ctc.py`):**
   - Scored `original_text` vs `fixed_text` using PyTorch `F.ctc_loss` + 166.4k lexicon across `8,951` Gemini proposals:
     - **`6,683 ACCEPT`** (`3,816` `ctc_verified`, `1,569` `lexicon_plus_ctc`, `1,298` `compound_orthography_lex`)
     - **`2,268 REJECT`** (protected authentic dialect & rejected over-corrections)
   - Spot-checked with interactive audio + CTC word-timestamp player (`ml/build_repair_preview.py`, `ml/build_rescue_accent_preview.py`); rolled back experimental reject-pool word rescues (`481` clips) to keep only high-confidence repairs.
3. **Stage 3 — Kannada Sandhi, *Samāsa*, & Mid-Word *Swara* Pass (`ml/fix_sandhi_with_gemini.py`, `ml/verify_sandhi_with_align.py`):**
   - Scanned all `85,978` clips for mid-word independent *Swaras* (`ಅ–ಔ` after consonant/virama/matra) and double *virama/matra* artifacts (`2,369` flagged → `600` Gemini proposals).
   - Verified every proposal with **alignment-property guards** (word-length ratio `>= 0.88`, Viterbi audio pause-gap check `>= 180 ms`, GPU CTC A/B, and 166.4k lexicon):
     - **`465 ACCEPT`** (`align_and_grammar_verified`)
     - **`135 REJECT`** (`111` CTC-degraded, `9` merged across real audio pauses, `9` lexicon+CTC degraded, `6` dropped words/pace).
4. **Stage 4 — Unicode Hygiene & 0%-Leakage Backcheck:**
   - Collapsed invalid stacked matras / orphan leading *virama* (`38` hits) and verified `0%` eval leakage + `0` audio duplicates across all `88` shards.

## 4. Training & Deployment Roadmap
- **Dataset Repo:** `nithyanandagowda/mathadu-mallige-kannada-shards-v2` (private HF dataset, clean unaugmented 16 kHz WAV shards usable by both Whisper and streaming CTC models).
- **v0.2.0 — Whisper Stage-2 LoRA (`ml/kaggle_train_kannada_asr.py`):**
  - `r=32, lora_alpha=64`, `--prompt-ratio 0.0` (100% unprompted), and on-the-fly `augment_waveform_for_asr()` (`~35%` clips: `0.9–1.1×` speed, `8 kHz` Bluetooth downsample, `60 ms` room reverb, `10–20 dB` fan noise) → `int8` ONNX export for `src-tauri/src/asr.rs` & `ml/render_asr/server.py`.

### v0.2.0 Stage-2 Evaluation (827 Held-Out Clips, Unprompted)
| Metric | Result | Baseline | Relative Change |
|---|---:|---:|---:|
| CER | **29.36%** | 54.25% | **-45.89%** |
| WER | **66.64%** | 74.50% | **-10.55%** |

- Fixed Rust CPU ONNX decoder bugs (`trigram_seen` → 6-gram, `MAX_OUTPUT_TOKENS: 96 → 256`) and continuous-phase CPAL mic resampling (`src-tauri/src/speech.rs`).
- **v0.3.0 — Streaming ~65M Zipformer-CTC + Rust Rule/Lexicon Decoder:**
  - Distilled from Whisper Stage-2 on the same `173.0 h` dataset for `<250 ms` CPU live typing with Kannada phonological rules + 166.4k lexicon beam search.
