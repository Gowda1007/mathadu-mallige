"""Benchmark open-source Kannada ASR models across the 827-clip multi-district suite.

Supports:
- Whisper-based HF models (`vasista22/whisper-kannada-small`, `steja/whisper-small-kannada`, etc.)
- Meta MMS CTC (`facebook/mms-1b-all` with `kan` adapter)

Outputs per-district & per-split WER, CER, RTF, and worst-failing clips for multi-AI + human audit.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import soundfile as sf
import torch
from jiwer import cer, wer
from transformers import pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-model Kannada ASR benchmark")
    p.add_argument("--model", required=True, help="HF model ID (e.g. vasista22/whisper-kannada-small or facebook/mms-1b-all)")
    p.add_argument("--manifest", default="ml/data/multi_accent_bench/multi_accent_manifest.jsonl")
    p.add_argument("--out-json", required=True)
    p.add_argument("--limit", type=int, default=0, help="0 = all clips")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    hf_token = os.getenv("HF_TOKEN") or None

    rows = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    print(f"Loading {args.model} (device={'cuda' if device == 0 else 'cpu'}, clips={len(rows)})...", flush=True)
    pipe_kwargs = {"task": "automatic-speech-recognition", "model": args.model, "device": device, "dtype": dtype, "token": hf_token}

    if "mms-1b" in args.model.lower():
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        processor = AutoProcessor.from_pretrained(args.model, token=hf_token)
        model = Wav2Vec2ForCTC.from_pretrained(args.model, token=hf_token)
        processor.tokenizer.set_target_lang("kan")
        model.load_adapter("kan")
        model.to("cuda" if device == 0 else "cpu")
        asr = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer, feature_extractor=processor.feature_extractor, device=device)
        gen_kwargs = {}
    else:
        asr = pipeline(**pipe_kwargs)
        if hasattr(asr, "model") and hasattr(asr.model, "generation_config"):
            asr.model.generation_config.forced_decoder_ids = asr.tokenizer.get_decoder_prompt_ids(
                language="kannada", task="transcribe"
            )
        gen_kwargs = {}

    preds_by_split: dict[str, list[str]] = defaultdict(list)
    refs_by_split: dict[str, list[str]] = defaultdict(list)
    audio_sec_by_split: dict[str, float] = defaultdict(float)
    proc_sec_by_split: dict[str, float] = defaultdict(float)
    detailed = []

    for i, item in enumerate(rows):
        arr, sr = sf.read(item["wav_path"])
        t0 = time.perf_counter()
        res = asr({"array": arr, "sampling_rate": sr}, **gen_kwargs)
        dt = time.perf_counter() - t0
        pred = str(res.get("text", "")).strip()
        ref = item["ref"]

        sp = item["split"]
        preds_by_split[sp].append(pred)
        refs_by_split[sp].append(ref)
        audio_sec_by_split[sp] += float(item["duration_sec"])
        proc_sec_by_split[sp] += dt
        clip_cer = cer(ref, pred) if ref else 1.0
        detailed.append({**item, "pred": pred, "cer": round(clip_cer, 4), "proc_sec": round(dt, 3)})
        if (i + 1) % 50 == 0 or (i + 1) == len(rows):
            print(f"[{args.model}] {i + 1}/{len(rows)} done", flush=True)

    summary = {}
    for sp in sorted(preds_by_split):
        rtf = proc_sec_by_split[sp] / max(0.01, audio_sec_by_split[sp])
        summary[sp] = {
            "clips": len(refs_by_split[sp]),
            "wer": round(wer(refs_by_split[sp], preds_by_split[sp]), 4),
            "cer": round(cer(refs_by_split[sp], preds_by_split[sp]), 4),
            "rtf": round(rtf, 4),
        }

    overall_wer = round(wer([r["ref"] for r in detailed], [r["pred"] for r in detailed]), 4)
    overall_cer = round(cer([r["ref"] for r in detailed], [r["pred"] for r in detailed]), 4)
    out = {
        "model": args.model,
        "device": "cuda" if device == 0 else "cpu",
        "total_clips": len(detailed),
        "overall_wer": overall_wer,
        "overall_cer": overall_cer,
        "summary_by_split": summary,
        "samples": detailed,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE {args.model} -> overall WER={overall_wer}, CER={overall_cer} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
