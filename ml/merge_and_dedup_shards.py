"""Merge existing clean shards and extra shards with strict audio-hash + text dedup and eval back-check."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("district", pa.string()),
        ("text", pa.string()),
        ("duration_sec", pa.float32()),
        ("wav_bytes", pa.binary()),
    ]
)


def norm_text(text: str) -> str:
    cleaned = re.sub(r"[\u200c\u200d\s]+", " ", text.strip())
    return re.sub(r"[^\w\s\u0C80-\u0CFF]", "", cleaned).strip()


def load_eval_fingerprints(eval_dirs: list[Path]) -> tuple[set[str], set[str]]:
    eval_hashes: set[str] = set()
    eval_texts: set[str] = set()
    for d in eval_dirs:
        if not d.exists():
            continue
        for pf in sorted(d.glob("*.parquet")):
            tbl = pq.read_table(pf)
            for row in tbl.to_pylist():
                if row.get("wav_bytes"):
                    eval_hashes.add(hashlib.sha256(row["wav_bytes"]).hexdigest())
                nt = norm_text(str(row.get("text") or ""))
                if nt:
                    eval_texts.add(nt)
        for jf in sorted(d.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                nt = norm_text(str(obj.get("text") or ""))
                if nt:
                    eval_texts.add(nt)
                ap = obj.get("audio_path")
                if ap and Path(ap).exists():
                    eval_hashes.add(hashlib.sha256(Path(ap).read_bytes()).hexdigest())
    return eval_hashes, eval_texts


def main() -> None:
    p = argparse.ArgumentParser(description="Merge and deduplicate old + new Parquet shards")
    p.add_argument("--old-dir", type=Path, default=Path("ml/data/shards_clean"))
    p.add_argument("--new-dir", type=Path, default=Path("ml/data/shards_extra_clean"))
    p.add_argument("--out-dir", type=Path, default=Path("ml/data/shards_v2_combined"))
    p.add_argument(
        "--eval-dirs",
        nargs="*",
        type=Path,
        default=[Path("ml/data/multi_accent_bench"), Path("ml/data/eval_suite")],
    )
    p.add_argument("--shard-size", type=int, default=1000)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_hashes, eval_texts = load_eval_fingerprints(args.eval_dirs)
    print(f"[EVAL GUARD] Loaded {len(eval_hashes)} audio hashes, {len(eval_texts)} texts", flush=True)

    seen_hashes: set[str] = set()
    seen_texts: set[str] = set()
    dropped_eval = 0
    dropped_audio_dup = 0
    dropped_text_dup = 0
    source_counts: Counter[str] = Counter()
    source_hours: Counter[str] = Counter()

    buffer: list[dict] = []
    shard_idx = 0
    total_kept = 0

    all_inputs = sorted(args.old_dir.glob("*.parquet")) + sorted(args.new_dir.glob("*.parquet"))
    for pf in all_inputs:
        tbl = pq.read_table(pf)
        for row in tbl.to_pylist():
            wav = row.get("wav_bytes")
            text = str(row.get("text") or "").strip()
            if not wav or not text:
                continue
            ahash = hashlib.sha256(wav).hexdigest()
            nt = norm_text(text)
            if not nt:
                continue
            if ahash in eval_hashes or nt in eval_texts:
                dropped_eval += 1
                continue
            if ahash in seen_hashes:
                dropped_audio_dup += 1
                continue
            if nt in seen_texts:
                dropped_text_dup += 1
                continue

            seen_hashes.add(ahash)
            seen_texts.add(nt)
            src = str(row.get("source") or "unknown")
            dur = float(row.get("duration_sec") or 0.0)
            buffer.append(
                {
                    "source": src,
                    "district": str(row.get("district") or ""),
                    "text": text,
                    "duration_sec": dur,
                    "wav_bytes": wav,
                }
            )
            source_counts[src] += 1
            source_hours[src] += dur / 3600.0
            total_kept += 1

            if len(buffer) >= args.shard_size:
                out_path = args.out_dir / f"v2_combined_{shard_idx:04d}.parquet"
                pq.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA), out_path, compression="zstd")
                shard_idx += 1
                buffer.clear()

    if buffer:
        out_path = args.out_dir / f"v2_combined_{shard_idx:04d}.parquet"
        pq.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA), out_path, compression="zstd")

    report = {
        "total_kept_clips": total_kept,
        "total_hours": round(sum(source_hours.values()), 2),
        "dropped_eval_leak": dropped_eval,
        "dropped_audio_dup": dropped_audio_dup,
        "dropped_text_dup": dropped_text_dup,
        "source_counts": dict(source_counts),
        "source_hours": {k: round(v, 2) for k, v in source_hours.items()},
    }
    (args.out_dir / "merge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
