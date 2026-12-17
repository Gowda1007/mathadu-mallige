"""Move YouTube-origin Parquet rows under youtube_regions after pruning completes."""

from __future__ import annotations

import json
from pathlib import Path

import onnxruntime  # noqa: F401 - load before pyarrow on Windows
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
YT_ROOT = ROOT / "ml/data/youtube_regions"
MASTER_DIR = ROOT / "ml/data/v3_master_pool"
BALANCED_DIR = ROOT / "ml/data/v3_master_balanced"
CHECKPOINT = YT_ROOT / "isolation_checkpoint.json"


def is_social(origin: object, source: object) -> bool:
    origin = str(origin or "").strip().lower()
    source = str(source or "").strip().lower()
    return (
        origin in {"youtube_missing_regions", "youtube_neural"}
        or "youtube" in source
        or "shorts" in source
        or "social_creator" in source
    )


def split_directory(
    source_dir: Path,
    pattern: str,
    private_dir: Path,
    stage: str,
    checkpoint: dict,
) -> dict[str, int]:
    files = sorted(source_dir.glob(pattern))
    completed = set(checkpoint.setdefault("completed", {}).get(stage, []))
    totals = {"source_rows": 0, "non_social_rows": 0, "social_rows": 0, "shards": 0}
    for shard in files:
        table = pq.read_table(shard)
        out_name = shard.name.replace("v3_master_", "youtube_master_").replace(
            "v3_balanced_", "youtube_balanced_"
        )
        social_path = private_dir / out_name
        if shard.name in completed:
            clean_rows = table.num_rows
            social_rows = pq.ParquetFile(social_path).metadata.num_rows if social_path.is_file() else 0
            totals["source_rows"] += clean_rows + social_rows
            totals["non_social_rows"] += clean_rows
            totals["social_rows"] += social_rows
            totals["shards"] += 1
            continue
        origins = table["pool_origin"].to_pylist()
        sources = table["source"].to_pylist()
        mask = [is_social(origin, source) for origin, source in zip(origins, sources)]
        social_count = sum(mask)
        clean_count = len(mask) - social_count
        totals["source_rows"] += len(mask)
        totals["social_rows"] += social_count
        totals["non_social_rows"] += clean_count
        totals["shards"] += 1

        if social_count:
            social_table = table.filter(pa.array(mask, type=pa.bool_()))
            social_tmp = social_path.with_suffix(".tmp.parquet")
            pq.write_table(social_table, social_tmp, compression="zstd")
            social_tmp.replace(social_path)
        elif not social_path.exists():
            # An empty shard preserves the deterministic source-file inventory.
            social_empty = table.slice(0, 0)
            empty_tmp = social_path.with_suffix(".tmp.parquet")
            pq.write_table(social_empty, empty_tmp, compression="zstd")
            empty_tmp.replace(social_path)
        elif social_path.is_file():
            # Recover accurate counts if a previous run swapped the clean shard
            # but exited before checkpointing it.
            recovered_social = pq.ParquetFile(social_path).metadata.num_rows
            if recovered_social:
                totals["source_rows"] += recovered_social
                totals["social_rows"] += recovered_social

        if social_count:
            clean_table = table.filter(pa.array([not value for value in mask], type=pa.bool_()))
            clean_tmp = shard.with_suffix(".isolation.tmp.parquet")
            pq.write_table(clean_table, clean_tmp, compression="zstd")
            clean_tmp.replace(shard)

        completed.add(shard.name)
        checkpoint.setdefault("completed", {})[stage] = sorted(completed)
        CHECKPOINT.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Isolation] {stage} {shard.name}: clean={clean_count}, youtube={social_count}",
            flush=True,
        )
    return totals


def main() -> None:
    checkpoint_path = BALANCED_DIR / "prune_checkpoint.json"
    inventory_path = BALANCED_DIR / "inventory.json"
    if not checkpoint_path.is_file() or not inventory_path.is_file():
        raise RuntimeError("Finish standard-pool pruning before isolating YouTube shards.")
    done = set(json.loads(checkpoint_path.read_text(encoding="utf-8")).get("done_shards", []))
    expected = {p.name for p in MASTER_DIR.glob("v3_master_*.parquet")}
    if not expected or done != expected:
        raise RuntimeError(f"Prune is incomplete ({len(done)}/{len(expected)} master shards).")

    YT_ROOT.mkdir(parents=True, exist_ok=True)
    source_private = YT_ROOT / "shards_master_private"
    balanced_private = YT_ROOT / "shards_balanced_private"
    source_private.mkdir(parents=True, exist_ok=True)
    balanced_private.mkdir(parents=True, exist_ok=True)
    state = json.loads(CHECKPOINT.read_text(encoding="utf-8")) if CHECKPOINT.is_file() else {}
    source_totals = split_directory(MASTER_DIR, "v3_master_*.parquet", source_private, "master", state)
    balanced_totals = split_directory(
        BALANCED_DIR, "v3_balanced_*.parquet", balanced_private, "balanced", state
    )
    report = {
        "source_master": source_totals,
        "balanced_training": balanced_totals,
        "private_master_shards_dir": str(source_private),
        "private_balanced_shards_dir": str(balanced_private),
    }
    (YT_ROOT / "isolation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
