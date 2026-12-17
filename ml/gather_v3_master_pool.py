"""Gather all clean, rejected/dropped, YouTube-mined, and external v3 Kannada audio into one master pool.

Reads from:
  1. `ml/data/shards_v2_combined/`       (pool_origin = "v2_clean")
  2. `ml/data/shards_unintelligible/`    (pool_origin = "rejected_unintelligible")
  3. `ml/data/youtube_regions/shards/`   (pool_origin = "youtube_missing_regions")
  4. `ml/data/shards_extra_v3/`          (pool_origin = "external_v3")
  5. Also attaches unsupervised `cluster_id` from `ml/data/dialect_clusters/clip_assignments.parquet`
     and any manual `ml/data/dialect_clusters/cluster_labels.json` region labels!

Writes unified shards to `ml/data/v3_master_pool/` + `ml/data/v3_master_pool/inventory.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "ml" / "data" / "v3_master_pool"
SHARD_SIZE = 1000

SCHEMA = pa.schema(
    [
        ("pool_origin", pa.string()),
        ("source", pa.string()),
        ("district", pa.string()),
        ("region_label", pa.string()),
        ("cluster_id", pa.int32()),
        ("text", pa.string()),
        ("duration_sec", pa.float32()),
        ("audio_md5", pa.string()),
        ("wav_bytes", pa.binary()),
    ]
)

POOL_SOURCES = [
    ("v2_clean", ROOT / "ml" / "data" / "shards_v2_combined"),
    ("rejected_unintelligible", ROOT / "ml" / "data" / "shards_unintelligible"),
    ("youtube_missing_regions", ROOT / "ml" / "data" / "youtube_regions" / "shards_denoised"),
    ("external_v3", ROOT / "ml" / "data" / "shards_extra_v3"),
]


def load_cluster_lookup() -> tuple[dict[tuple[str, int], int], dict[int, tuple[str, str]]]:
    assign_path = ROOT / "ml" / "data" / "dialect_clusters" / "clip_assignments.parquet"
    labels_path = ROOT / "ml" / "data" / "dialect_clusters" / "cluster_labels.json"

    clip_to_cluster: dict[tuple[str, int], int] = {}
    if assign_path.exists():
        tbl = pq.read_table(assign_path, columns=["shard", "row_idx", "cluster_id"])
        for sh, ridx, cid in zip(tbl["shard"].to_pylist(), tbl["row_idx"].to_pylist(), tbl["cluster_id"].to_pylist()):
            clip_to_cluster[(sh, int(ridx))] = int(cid)

    cluster_to_label: dict[int, tuple[str, str]] = {}
    if labels_path.exists():
        raw = json.loads(labels_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            cluster_to_label[int(k)] = (str(v.get("region", "")).strip(), str(v.get("district", "")).strip())

    return clip_to_cluster, cluster_to_label


def main() -> None:
    parser = argparse.ArgumentParser(description="Gather all Kannada ASR data pools into ml/data/v3_master_pool")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dedupe", action="store_true", help="Deduplicate exact audio_md5 across pools (keeps first seen)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clip_to_cluster, cluster_to_label = load_cluster_lookup()

    seen_md5: set[str] = set()
    rows: list[dict] = []
    shard_idx = 0
    origin_counts = Counter()
    origin_hours = Counter()
    district_counts = Counter()
    dupes_skipped = 0

    for origin, folder in POOL_SOURCES:
        if not folder.exists():
            print(f"[Gather] Skipping missing folder: {folder}", flush=True)
            continue
        parquets = sorted(folder.glob("*.parquet"))
        print(f"[Gather] Reading {origin}: {len(parquets)} parquet files from {folder}", flush=True)
        for p in parquets:
            tbl = pq.read_table(p, columns=["source", "district", "text", "duration_sec", "wav_bytes"])
            sources = tbl["source"].to_pylist()
            districts = tbl["district"].to_pylist()
            texts = tbl["text"].to_pylist()
            durs = tbl["duration_sec"].to_pylist()
            wavs = tbl["wav_bytes"].to_pylist()

            for ridx, wb in enumerate(wavs):
                md5 = hashlib.md5(wb).hexdigest()
                if args.dedupe and md5 in seen_md5:
                    dupes_skipped += 1
                    continue
                seen_md5.add(md5)

                dist = str(districts[ridx] or "").strip()
                cid = clip_to_cluster.get((p.name, ridx), -1)
                reg_label = ""
                if cid in cluster_to_label:
                    reg_label, mapped_dist = cluster_to_label[cid]
                    if not dist and mapped_dist:
                        dist = mapped_dist

                dur = float(durs[ridx] or 0.0)
                rows.append(
                    {
                        "pool_origin": origin,
                        "source": str(sources[ridx] or ""),
                        "district": dist,
                        "region_label": reg_label,
                        "cluster_id": cid,
                        "text": str(texts[ridx] or ""),
                        "duration_sec": dur,
                        "audio_md5": md5,
                        "wav_bytes": wb,
                    }
                )
                origin_counts[origin] += 1
                origin_hours[origin] += dur / 3600.0
                if dist:
                    district_counts[dist] += 1

                if len(rows) >= SHARD_SIZE:
                    out_p = args.out_dir / f"v3_master_{shard_idx:04d}.parquet"
                    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out_p, compression="zstd")
                    shard_idx += 1
                    rows.clear()

    if rows:
        out_p = args.out_dir / f"v3_master_{shard_idx:04d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out_p, compression="zstd")

    inv = {
        "total_clips": sum(origin_counts.values()),
        "total_hours": round(sum(origin_hours.values()), 2),
        "dupes_skipped": dupes_skipped,
        "by_pool_origin": {
            k: {"clips": origin_counts[k], "hours": round(origin_hours[k], 2)} for k in origin_counts
        },
        "top_districts": district_counts.most_common(40),
    }
    (args.out_dir / "inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Gather] Complete! Inventory:", json.dumps(inv, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
