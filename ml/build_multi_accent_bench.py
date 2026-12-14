"""Build a comprehensive multi-district Kannada + Kanglish benchmark suite from all 32 districts.

Selects up to `--per-district` (default 25) clean clips per Karnataka district from `shards_clean/`,
plus `--fleurs` clean read clips and `--kanglish` challenge clips containing `{English}` loanwords.
Saves WAVs + `multi_accent_manifest.jsonl` under `ml/data/multi_accent_bench/`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

TAG_RE = re.compile(r"</?[a-zA-Z0-9_\- ]+>")
BRACKET_RE = re.compile(r"\[[^\]]*\]")
BRACE_RE = re.compile(r"\{([^}]*)\}")


def clean_for_eval(text: str, keep_kanglish_latin: bool = False) -> str:
    text = TAG_RE.sub(" ", text)
    text = BRACKET_RE.sub(" ", text)
    if keep_kanglish_latin:
        text = BRACE_RE.sub(lambda m: f" ({m.group(1)}) " if m.group(1).isascii() else " ", text)
    else:
        text = BRACE_RE.sub(" ", text)
    return " ".join(text.split()).strip()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build multi-district Kannada ASR benchmark")
    p.add_argument("--per-district", type=int, default=25)
    p.add_argument("--fleurs", type=int, default=30)
    p.add_argument("--kanglish", type=int, default=50)
    p.add_argument("--out-dir", default="ml/data/multi_accent_bench")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    district_buckets: dict[str, list[dict]] = defaultdict(list)
    fleurs_bucket: list[dict] = []
    kanglish_bucket: list[dict] = []

    # Scan from the tail of shards_clean so eval clips stay separate from early training shards
    for pf in reversed(sorted(Path("ml/data/shards_clean").glob("*.parquet"))):
        for r in pq.read_table(pf).to_pylist():
            src = r["source"]
            dist = (r.get("district") or "").strip()
            if src == "fleurs" and len(fleurs_bucket) < args.fleurs:
                idx = len(fleurs_bucket)
                wp = wav_dir / f"fleurs_{idx:03d}.wav"
                wp.write_bytes(r["wav_bytes"])
                fleurs_bucket.append(
                    {
                        "split": "fleurs_clean",
                        "source": src,
                        "district": "Formal-Read",
                        "duration_sec": float(r["duration_sec"]),
                        "ref": r["text"],
                        "ref_kanglish": r["text"],
                        "wav_path": str(wp),
                    }
                )
            elif dist and src in ("vaani", "indicvoices") and len(district_buckets[dist]) < args.per_district:
                idx = len(district_buckets[dist])
                safe_dist = re.sub(r"[^A-Za-z0-9_]+", "_", dist)
                wp = wav_dir / f"{safe_dist}_{idx:03d}.wav"
                wp.write_bytes(r["wav_bytes"])
                district_buckets[dist].append(
                    {
                        "split": f"district:{dist}",
                        "source": src,
                        "district": dist,
                        "duration_sec": float(r["duration_sec"]),
                        "ref": r["text"],
                        "ref_kanglish": r["text"],
                        "wav_path": str(wp),
                    }
                )

    for pf in reversed(sorted(Path("ml/data/shards").glob("*.parquet"))):
        if len(kanglish_bucket) >= args.kanglish:
            break
        for r in pq.read_table(pf).to_pylist():
            if len(kanglish_bucket) >= args.kanglish:
                break
            raw_txt = str(r["text"])
            if r["source"] == "vaani" and "{" in raw_txt and "[unintelligible]" not in raw_txt.lower():
                if any(m.isascii() and len(m) >= 3 for m in BRACE_RE.findall(raw_txt)):
                    idx = len(kanglish_bucket)
                    wp = wav_dir / f"kanglish_{idx:03d}.wav"
                    wp.write_bytes(r["wav_bytes"])
                    kanglish_bucket.append(
                        {
                            "split": "kanglish_challenge",
                            "source": "vaani_kanglish",
                            "district": (r.get("district") or "").strip() or "Unknown",
                            "duration_sec": float(r["duration_sec"]),
                            "ref": clean_for_eval(raw_txt, keep_kanglish_latin=False),
                            "ref_kanglish": clean_for_eval(raw_txt, keep_kanglish_latin=True),
                            "wav_path": str(wp),
                        }
                    )

    all_rows = fleurs_bucket + kanglish_bucket
    for dist in sorted(district_buckets):
        all_rows.extend(district_buckets[dist])

    manifest_path = out_dir / "multi_accent_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + "\n",
        encoding="utf-8",
    )

    summary = {
        "total_clips": len(all_rows),
        "fleurs_clean": len(fleurs_bucket),
        "kanglish_challenge": len(kanglish_bucket),
        "districts_count": len(district_buckets),
        "per_district_counts": dict(sorted(Counter({k: len(v) for k, v in district_buckets.items()}).items())),
    }
    (out_dir / "bench_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
