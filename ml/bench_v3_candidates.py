import argparse
import json
import os
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from dotenv import load_dotenv
from transformers import AutoModel


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[.,!?;:\"'`~@#$%^&*()_+=\[\]{}<>/\\|।॥\-–—]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def levenshtein(seq_a, seq_b) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        a_i = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a_i == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def load_manifest(path: Path, limit: int = 0) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if limit <= 0 or limit >= len(rows):
        return rows

    by_split = defaultdict(list)
    for r in rows:
        by_split[r.get("split", "unknown")].append(r)

    sampled = []
    total = len(rows)
    for split, items in sorted(by_split.items()):
        k = max(1, round(limit * len(items) / total))
        step = max(1, len(items) // k)
        sampled.extend(items[::step][:k])
    return sampled[:limit]


def load_wav_16k(wav_path: str) -> torch.Tensor:
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import torchaudio
        t = torch.from_numpy(audio).unsqueeze(0)
        t = torchaudio.functional.resample(t, sr, 16000)
        return t
    return torch.from_numpy(audio).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="ml/data/multi_accent_bench/multi_accent_manifest.jsonl")
    parser.add_argument("--limit", type=int, default=83, help="0 = all clips, >0 = stratified sample")
    parser.add_argument("--decoders", default="ctc", help="Comma-separated: ctc,rnnt")
    parser.add_argument("--out", default="ml/kaggle_output/v3_indic_conformer_bench.json")
    args = parser.parse_args()

    load_dotenv(".env")
    tok = os.getenv("HF_TOKEN")
    decoders = [d.strip() for d in args.decoders.split(",") if d.strip()]

    rows = load_manifest(Path(args.manifest), args.limit)
    print(f"Loaded {len(rows)} clips from {args.manifest} | decoders={decoders}", flush=True)

    t0 = time.time()
    model = AutoModel.from_pretrained(
        "ai4bharat/indic-conformer-600m-multilingual",
        trust_remote_code=True,
        token=tok,
    )
    print(f"Model loaded in {time.time() - t0:.1f}s", flush=True)

    results = []
    stats = {
        dec: defaultdict(lambda: {"char_err": 0, "char_len": 0, "word_err": 0, "word_len": 0, "n": 0, "sec": 0.0})
        for dec in decoders
    }

    start_all = time.time()
    for idx, row in enumerate(rows):
        wav = load_wav_16k(row["wav_path"])
        ref_norm = normalize_text(row["ref"])
        ref_chars = list(ref_norm)
        ref_words = ref_norm.split()
        split = row.get("split", "unknown")

        item_out = {
            "idx": idx,
            "split": split,
            "district": row.get("district", ""),
            "duration_sec": row.get("duration_sec", 0.0),
            "ref": ref_norm,
            "preds": {},
        }

        for dec in decoders:
            ts = time.time()
            with torch.no_grad():
                hyp_raw = model(wav, "kn", dec)
            dt = time.time() - ts
            hyp_norm = normalize_text(hyp_raw)
            hyp_chars = list(hyp_norm)
            hyp_words = hyp_norm.split()

            ce = levenshtein(ref_chars, hyp_chars)
            we = levenshtein(ref_words, hyp_words)

            for bucket in (split, "__ALL__"):
                s = stats[dec][bucket]
                s["char_err"] += ce
                s["char_len"] += max(1, len(ref_chars))
                s["word_err"] += we
                s["word_len"] += max(1, len(ref_words))
                s["n"] += 1
                s["sec"] += dt

            item_out["preds"][dec] = {
                "hyp": hyp_norm,
                "cer": round(ce / max(1, len(ref_chars)), 4),
                "wer": round(we / max(1, len(ref_words)), 4),
                "sec": round(dt, 3),
            }

        results.append(item_out)
        if (idx + 1) % 10 == 0 or idx + 1 == len(rows):
            elapsed = time.time() - start_all
            rate = (idx + 1) / max(elapsed, 1e-6)
            eta = (len(rows) - idx - 1) / max(rate, 1e-6)
            msg = [f"[{idx+1}/{len(rows)}] elapsed={elapsed:.1f}s eta={eta:.1f}s"]
            for dec in decoders:
                a = stats[dec]["__ALL__"]
                msg.append(f"{dec}: CER={a['char_err']/a['char_len']:.4f} WER={a['word_err']/a['word_len']:.4f}")
            print(" | ".join(msg), flush=True)

    summary = {}
    for dec in decoders:
        summary[dec] = {}
        for bucket, s in sorted(stats[dec].items()):
            summary[dec][bucket] = {
                "n": s["n"],
                "cer": round(s["char_err"] / max(1, s["char_len"]), 4),
                "wer": round(s["word_err"] / max(1, s["word_len"]), 4),
                "avg_sec": round(s["sec"] / max(1, s["n"]), 3),
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "samples": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
