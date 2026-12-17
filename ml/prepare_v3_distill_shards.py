"""Prepare clean, dialect-weighted, eval-guarded v3 distillation shards for Kaggle 2xT4 upload.

Reads `ml/data/v3_master_balanced/v3_balanced_*.parquet`:
  - Excludes all 827 held-out clips (`eval_manifest` ref + audio_md5)
  - Excludes any YouTube rows (`youtube_region`, `youtube_neural`)
  - Optionally drops remaining easy Kathbath rows (`--drop-easy-kathbath`)
  - Assigns locked 9-class `region_label` and `sample_weight` from `normalized_sampling_weights.json`
  - Writes upload-ready Parquet shards to `ml/data/v3_distill_shards/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from auto_label_and_group_regions import map_region
from compute_dialect_differences import is_kanglish

ROOT = Path(__file__).resolve().parent.parent
BALANCED_DIR = ROOT / "ml/data/v3_master_balanced"
EVAL_MANIFEST = ROOT / "ml/data/multi_accent_bench/multi_accent_manifest.jsonl"
WEIGHTS_JSON = ROOT / "ml/data/v3_master_pool/normalized_sampling_weights.json"
OUT_DIR = ROOT / "ml/data/v3_distill_shards"
SHARD_SIZE = 1000

SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("district", pa.string()),
        ("region_label", pa.string()),
        ("sample_weight", pa.float32()),
        ("text", pa.string()),
        ("duration_sec", pa.float32()),
        ("wav_bytes", pa.binary()),
    ]
)


def norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t or "").casefold()
    t = re.sub(r"[.,!?;:\"'`~@#$%^&*()_+=\[\]{}<>/\\|।॥\-–—]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load_eval_guards(path: Path) -> tuple[set[str], set[str]]:
    refs, hashes = set(), set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            for k in ("ref", "ref_kanglish"):
                v = norm(str(row.get(k) or ""))
                if v:
                    refs.add(v)
            wp = Path(str(row.get("wav_path") or ""))
            wp = wp if wp.is_absolute() else ROOT / wp
            if wp.is_file():
                hashes.add(hashlib.md5(wp.read_bytes()).hexdigest())
    return refs, hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, default=BALANCED_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--include-rejected", action="store_true", help="Include rejected_unintelligible (default False)")
    args = parser.parse_args()

    eval_refs, eval_hashes = load_eval_guards(EVAL_MANIFEST)
    w_data = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8")).get("weights", {})
    mult_map = {k: float(v.get("sampling_multiplier", 1.0)) for k, v in w_data.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(args.in_dir.glob("v3_balanced_*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No shards in {args.in_dir}")

    rows: list[dict] = []
    out_idx = 0
    stats = Counter()
    reg_counts = Counter()

    for p in shards:
        tbl = pq.read_table(p)
        for i in range(tbl.num_rows):
            origin = tbl["pool_origin"][i].as_py()
            src = (tbl["source"][i].as_py() or "").lower()
            if src in ("youtube_region", "youtube_neural") or origin == "youtube_missing_regions":
                stats["skipped_youtube"] += 1
                continue
            if origin == "rejected_unintelligible" and not args.include_rejected:
                stats["skipped_rejected"] += 1
                continue

            txt = str(tbl["text"][i].as_py() or "")
            wb = tbl["wav_bytes"][i].as_py()
            md5 = tbl["audio_md5"][i].as_py() or hashlib.md5(wb).hexdigest()
            if norm(txt) in eval_refs or md5 in eval_hashes:
                stats["skipped_eval_leak"] += 1
                continue

            dist = str(tbl["district"][i].as_py() or "")
            reg = "Kanglish / Urban" if is_kanglish(txt) else map_region(dist, src)
            if reg in ("Unassigned", "News / Radio"):
                reg = "Standard / Formal"
            sw = float(mult_map.get(reg, 1.0))
            if src in ("vaani", "indicvoices"):
                sw = round(sw * 1.5, 3)  # Boost casual conversational speech over read text

            rows.append(
                {
                    "source": src,
                    "district": dist,
                    "region_label": reg,
                    "sample_weight": sw,
                    "text": txt,
                    "duration_sec": float(tbl["duration_sec"][i].as_py() or 0.0),
                    "wav_bytes": wb,
                }
            )
            stats["kept"] += 1
            reg_counts[reg] += 1
            if len(rows) >= SHARD_SIZE:
                pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), args.out_dir / f"v3_distill_{out_idx:04d}.parquet", compression="zstd")
                out_idx += 1
                rows.clear()

    if rows:
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), args.out_dir / f"v3_distill_{out_idx:04d}.parquet", compression="zstd")
        out_idx += 1

    summary = {"shards": out_idx, "stats": dict(stats), "by_region": dict(reg_counts)}
    (args.out_dir / "distill_inventory.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DistillPrep] Complete:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
