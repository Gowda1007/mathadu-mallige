---
name: whisper-asr-training
description: Deep learning & voice ASR best practices for Whisper LoRA (PEFT/Seq2Seq) and streaming CTC models on 16kHz audio.
---

# Deep Learning & Voice ASR Training Skill

## 1. Audio & Transcript Hygiene
- **16 kHz Mono & <=30s:** Always feed 16 kHz mono float32 audio under 30s (`5–15s` optimal).
- **Single-Script Consistency:** Keep one script policy and consistent Unicode normalization; never mix eval refs into train.
- **Acoustic Diversity:** Apply on-the-fly speed (`0.9–1.1x`), bandwidth (`8 kHz`), room reverb (FFT), and SNR noise (`10–20 dB`) + SpecAugment (`mask_time_prob`, `mask_feature_prob`).

## 2. Whisper LoRA (`peft` + `Seq2SeqTrainer`)
- **Targets & Rank:** Adapt both encoder & decoder (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`) with `r=32–64`, `lora_alpha=2*r`, `lora_dropout=0.05`.
- **Gradient Checkpointing Hook:** With frozen base + gradient checkpointing (`use_reentrant=False`), ensure `model.config.use_cache = False` and register `conv1` input grad hook if needed.
- **Decoding Config:** Explicitly set `language="kannada"`, `task="transcribe"`, `forced_decoder_ids=None`; mask prompt tokens (`-100`) if prompted, or train `--prompt-ratio 0.0` for unprompted inference.
- **Eval:** Use `predict_with_generate=True` + WER/CER (`jiwer`), not teacher-forced loss alone.

## 3. Streaming CPU CTC (`Zipformer` / `FastConformer`)
- Train on clean 16 kHz shards + optional KL/logit distillation from the fine-tuned Whisper teacher, then pair with a prefix-beam + lexicon decoder.
