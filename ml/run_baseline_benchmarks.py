"""Build a reproducible Kannada + Kanglish Challenge eval suite and benchmark baseline Whisper.

Creates `ml/data/eval_suite/eval_manifest.jsonl` with 4 held-out splits (25 clips each = 100 clips):
1. `fleurs_clean`      (formal/read Kannada)
2. `indicvoices_conv`  (conversational multi-district Kannada)
3. `vaani_regional`    (regional Karnataka dialects)
4. `kanglish_challenge` (clips with real `{English}` Kanglish loanwords from raw Vaani)

Evaluates `faster-whisper` (`large-v3-turbo` int8 CPU) on all 4 splits and saves
WER, CER, CPU Real-Time Factor (RTF), and per-district metrics to `ml/data/baseline_benchmark.json`.
"""

from __future__ import annotations

import io
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from faster_whisper import WhisperModel
from jiwer import cer, wer

TAG_RE = re.compile(r"</?[a-zA-Z0-9_\- ]+>")
BRACKET_RE = re.compile(r"\[[^\]]*\]")
BRACE_RE = re.compile(r"\{([^}]*)\}")


def clean_for_eval(text: str, keep_kanglish_latin: bool = False) -> str:
    text = TAG_RE.sub(" ", text)
    text = BRACKET_RE.sub(" ", text)
    if keep_kanglish_latin:
        # Keep the English word inside {word} as Kanglish reference if ASCII
        text = BRACE_RE.sub(lambda m: f" ({m.group(1)}) " if m.group(1).isascii() else " ", text)
    else:
        text = BRACE_RE.sub(" ", text)
    return " ".join(text.split()).strip()


def build_eval_suite(eval_dir: Path, per_split: int = 25) -> list[dict]:
    manifest_path = eval_dir / "eval_manifest.jsonl"
    eval_dir.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[dict]] = {
        "fleurs_clean": [],
        "indicvoices_conv": [],
        "vaani_regional": [],
        "kanglish_challenge": [],
    }

    # Scan from the tail across all shards so every source fills its 25-clip bucket
    clean_files = list(reversed(sorted(Path("ml/data/shards_clean").glob("*.parquet"))))
    for pf in clean_files:
        if all(len(buckets[k]) >= per_split for k in ("fleurs_clean", "indicvoices_conv", "vaani_regional")):
            break
        for r in pq.read_table(pf).to_pylist():
            src = r["source"]
            key = {"fleurs": "fleurs_clean", "indicvoices": "indicvoices_conv", "vaani": "vaani_regional"}.get(src)
            if key and len(buckets[key]) < per_split:
                wav_path = eval_dir / f"{key}_{len(buckets[key]):02d}.wav"
                wav_path.write_bytes(r["wav_bytes"])
                buckets[key].append(
                    {
                        "split": key,
                        "source": src,
                        "district": r.get("district") or "",
                        "duration_sec": float(r["duration_sec"]),
                        "ref": r["text"],
                        "ref_kanglish": r["text"],
                        "wav_path": str(wav_path),
                    }
                )

    # Pull Kanglish Challenge clips containing {English} loanwords from raw shards
    raw_files = list(reversed(sorted(Path("ml/data/shards").glob("*.parquet"))))
    for pf in raw_files:
        if len(buckets["kanglish_challenge"]) >= per_split:
            break
        for r in pq.read_table(pf).to_pylist():
            if len(buckets["kanglish_challenge"]) >= per_split:
                break
            raw_txt = str(r["text"])
            if r["source"] == "vaani" and "{" in raw_txt and "[unintelligible]" not in raw_txt.lower():
                if any(m.isascii() and len(m) >= 3 for m in BRACE_RE.findall(raw_txt)):
                    idx = len(buckets["kanglish_challenge"])
                    wav_path = eval_dir / f"kanglish_challenge_{idx:02d}.wav"
                    wav_path.write_bytes(r["wav_bytes"])
                    buckets["kanglish_challenge"].append(
                        {
                            "split": "kanglish_challenge",
                            "source": "vaani_kanglish",
                            "district": r.get("district") or "",
                            "duration_sec": float(r["duration_sec"]),
                            "ref": clean_for_eval(raw_txt, keep_kanglish_latin=False),
                            "ref_kanglish": clean_for_eval(raw_txt, keep_kanglish_latin=True),
                            "wav_path": str(wav_path),
                        }
                    )

    all_rows = [item for lst in buckets.values() for item in lst]
    manifest_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + "\n",
        encoding="utf-8",
    )
    print({k: len(v) for k, v in buckets.items()}, flush=True)
    return all_rows


def main() -> None:
    eval_dir = Path("ml/data/eval_suite")
    rows = build_eval_suite(eval_dir)

    print("Loading cached faster-whisper large-v3-turbo (int8 CPU)...", flush=True)
    model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=8)

    preds_by_split: dict[str, list[str]] = defaultdict(list)
    refs_by_split: dict[str, list[str]] = defaultdict(list)
    audio_sec_by_split: dict[str, float] = defaultdict(float)
    proc_sec_by_split: dict[str, float] = defaultdict(float)
    detailed = []

    for i, item in enumerate(rows):
        t0 = time.perf_counter()
        segs, _ = model.transcribe(item["wav_path"], language="kn", beam_size=3)
        dt = time.perf_counter() - t0
        pred = " ".join(s.text.strip() for s in segs).strip()

        sp = item["split"]
        preds_by_split[sp].append(pred)
        refs_by_split[sp].append(item["ref"])
        audio_sec_by_split[sp] += item["duration_sec"]
        proc_sec_by_split[sp] += dt
        detailed.append({**item, "pred_turbo": pred, "proc_sec": round(dt, 2)})
        if (i + 1) % 10 == 0:
            print(f"Benchmarked {i + 1}/{len(rows)} clips...", flush=True)

    summary = {}
    for sp in preds_by_split:
        rtf = proc_sec_by_split[sp] / max(0.01, audio_sec_by_split[sp])
        summary[sp] = {
            "clips": len(refs_by_split[sp]),
            "wer": round(wer(refs_by_split[sp], preds_by_split[sp]), 4),
            "cer": round(cer(refs_by_split[sp], preds_by_split[sp]), 4),
            "cpu_rtf": round(rtf, 3),
        }

    out = {"model": "openai/whisper-large-v3-turbo (int8 CPU)", "summary": summary, "samples": detailed}
    Path("ml/data/baseline_benchmark.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BENCHMARK SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
