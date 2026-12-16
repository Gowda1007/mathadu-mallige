"""Download and standardize extra open Kannada ASR datasets into 16 kHz Parquet shards.

Output schema matches `ml/data/shards/*.parquet`:
    source (string), district (string), text (string), duration_sec (float), wav_bytes (binary)
Uses read-only `HF_TOKEN` from environment / `.env` when accessing Hugging Face datasets.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT / "ml" / "data" / "shards_extra"
DEFAULT_EVAL_DIR = ROOT / "ml" / "data" / "eval_suite"
SHARD_SIZE = 1000
SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("district", pa.string()),
        ("text", pa.string()),
        ("duration_sec", pa.float32()),
        ("wav_bytes", pa.binary()),
    ]
)

OPENSLR79_FILES = {
    "female": (
        "https://www.openslr.org/resources/79/kn_in_female.zip",
        "https://www.openslr.org/resources/79/line_index_female.tsv",
    ),
    "male": (
        "https://www.openslr.org/resources/79/kn_in_male.zip",
        "https://www.openslr.org/resources/79/line_index_male.tsv",
    ),
}


def load_env_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("HF_TOKEN="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    os.environ["HF_TOKEN"] = val
                    return val
    return None


def to_16k_wav_bytes(samples: np.ndarray, sr: int) -> tuple[bytes, float] | None:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr[:, 0]
    if sr <= 0 or arr.size == 0:
        return None
    if sr != 16000:
        g = int(np.gcd(sr, 16000))
        arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
    dur = float(arr.size) / 16000.0
    if dur < 0.8 or dur > 25.0:
        return None
    arr = np.clip(arr, -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, arr, 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue(), dur


def write_shard(rows: list[dict], out_path: Path) -> None:
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    pq.write_table(table, out_path, compression="zstd")


def ingest_openslr79(out_dir: Path, tmp_dir: Path, max_clips: int | None) -> tuple[int, float]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    shard_idx = 0
    total = 0
    hours = 0.0

    for gender, (zip_url, tsv_url) in OPENSLR79_FILES.items():
        tsv_path = tmp_dir / f"line_index_{gender}.tsv"
        zip_path = tmp_dir / f"kn_in_{gender}.zip"
        if not tsv_path.exists():
            print(f"[OpenSLR-79] Downloading {tsv_url} ...", flush=True)
            urllib.request.urlretrieve(tsv_url, tsv_path)
        if not zip_path.exists():
            print(f"[OpenSLR-79] Downloading {zip_url} ...", flush=True)
            urllib.request.urlretrieve(zip_url, zip_path)

        transcripts: dict[str, str] = {}
        for line in tsv_path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t", 1)
            if len(parts) == 2 and parts[1].strip():
                transcripts[parts[0].strip()] = parts[1].strip()

        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if not member.lower().endswith(".wav"):
                    continue
                stem = Path(member).stem
                text = transcripts.get(stem, "").strip()
                if not text:
                    continue
                with zf.open(member) as f:
                    arr, sr = sf.read(io.BytesIO(f.read()), dtype="float32")
                encoded = to_16k_wav_bytes(arr, int(sr))
                if not encoded:
                    continue
                wav_bytes, dur = encoded
                rows.append(
                    {
                        "source": "openslr79",
                        "district": "",
                        "text": text,
                        "duration_sec": dur,
                        "wav_bytes": wav_bytes,
                    }
                )
                total += 1
                hours += dur / 3600.0
                if len(rows) >= SHARD_SIZE:
                    write_shard(rows, out_dir / f"extra_openslr79_{shard_idx:04d}.parquet")
                    shard_idx += 1
                    rows.clear()
                if max_clips and total >= max_clips:
                    break
        zip_path.unlink(missing_ok=True)
        if max_clips and total >= max_clips:
            break

    if rows:
        write_shard(rows, out_dir / f"extra_openslr79_{shard_idx:04d}.parquet")
    print(f"[OpenSLR-79] Kept {total} clips ({hours:.2f}h)", flush=True)
    return total, hours


def ingest_kathbath_direct(
    out_dir: Path,
    eval_dir: Path,
    token: str | None,
    max_clips: int | None,
) -> tuple[dict[str, float | int], dict[str, float | int]]:
    from huggingface_hub import hf_hub_download, list_repo_files

    existing = sorted(out_dir.glob("extra_kathbath_*.parquet"))
    shard_idx = len(existing)
    total = sum(pq.read_metadata(f).num_rows for f in existing)
    hours = total * 7.4 / 3600.0
    # Each raw Kathbath train parquet holds ~1000 clips; skip already-packed indices.
    start_file_idx = min(22, shard_idx) if shard_idx > 0 else 0
    if total > 0:
        print(f"[kathbath] Direct-downloading remaining files from index {start_file_idx} (existing {total} clips)", flush=True)

    repo_files = sorted(
        f for f in list_repo_files("ai4bharat/Kathbath", repo_type="dataset", token=token)
        if f.startswith("kannada/") and f.endswith(".parquet")
    )
    train_files = [f for f in repo_files if "/train-" in f or "/valid-" in f]
    eval_files = [f for f in repo_files if "/test_" in f]

    rows: list[dict] = []
    for idx, fname in enumerate(train_files):
        if "/train-" in fname and idx < start_file_idx:
            continue
        local_pq = Path(
            hf_hub_download("ai4bharat/Kathbath", filename=fname, repo_type="dataset", token=token)
        )
        tbl = pq.read_table(local_pq)
        for item in tbl.to_pylist():
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            audio = item.get("audio_filepath") or {}
            raw_bytes = audio.get("bytes")
            if not raw_bytes:
                continue
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            encoded = to_16k_wav_bytes(arr, int(sr))
            if not encoded:
                continue
            wav_bytes, dur = encoded
            rows.append(
                {
                    "source": "kathbath",
                    "district": "",
                    "text": text,
                    "duration_sec": dur,
                    "wav_bytes": wav_bytes,
                }
            )
            total += 1
            hours += dur / 3600.0
            if len(rows) >= SHARD_SIZE:
                write_shard(rows, out_dir / f"extra_kathbath_{shard_idx:04d}.parquet")
                print(f"[kathbath] Wrote shard {shard_idx:04d} ({total} clips, {hours:.2f}h)", flush=True)
                shard_idx += 1
                rows.clear()
            if max_clips and total >= max_clips:
                break
        if max_clips and total >= max_clips:
            break

    if rows:
        write_shard(rows, out_dir / f"extra_kathbath_{shard_idx:04d}.parquet")
        rows.clear()
    print(f"[kathbath] Kept {total} clips ({hours:.2f}h)", flush=True)

    eval_rows: list[dict] = []
    eval_hours = 0.0
    for fname in eval_files:
        local_pq = Path(
            hf_hub_download("ai4bharat/Kathbath", filename=fname, repo_type="dataset", token=token)
        )
        tbl = pq.read_table(local_pq)
        for item in tbl.to_pylist():
            if len(eval_rows) >= 500:
                break
            text = str(item.get("text") or "").strip()
            audio = item.get("audio_filepath") or {}
            raw_bytes = audio.get("bytes")
            if not text or not raw_bytes:
                continue
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            encoded = to_16k_wav_bytes(arr, int(sr))
            if not encoded:
                continue
            wav_bytes, dur = encoded
            eval_rows.append(
                {
                    "source": "kathbath_eval",
                    "district": "",
                    "text": text,
                    "duration_sec": dur,
                    "wav_bytes": wav_bytes,
                }
            )
            eval_hours += dur / 3600.0
        if len(eval_rows) >= 500:
            break
    if eval_rows:
        write_shard(eval_rows, eval_dir / "extra_kathbath_eval_0000.parquet")
    print(f"[kathbath_eval] Kept {len(eval_rows)} clips ({eval_hours:.2f}h)", flush=True)
    return {"clips": total, "hours": round(hours, 2)}, {"clips": len(eval_rows), "hours": round(eval_hours, 2)}


def ingest_hf_stream(
    dataset_id: str,
    config_name: str,
    splits: list[str],
    source_tag: str,
    out_dir: Path,
    token: str | None,
    max_clips: int | None,
    min_upvotes: int = 0,
) -> tuple[int, float]:
    import time
    from datasets import Audio, load_dataset

    existing = sorted(out_dir.glob(f"extra_{source_tag}_*.parquet"))
    shard_idx = len(existing)
    total = sum(pq.read_metadata(f).num_rows for f in existing)
    hours = total * 7.4 / 3600.0  # approximate; exact total computed in clean_kannada_shards
    skip_remaining = total
    if total > 0:
        print(f"[{source_tag}] Resuming from shard {shard_idx:04d} (skipping {total} existing clips)", flush=True)

    rows: list[dict] = []
    for split in splits:
        retries = 0
        while True:
            try:
                ds = load_dataset(
                    dataset_id,
                    config_name,
                    split=split,
                    streaming=True,
                    token=token,
                    trust_remote_code=True,
                )
            except Exception as exc:
                print(f"[{source_tag}] Skipping split '{split}': {exc}", flush=True)
                break
            audio_col = "audio" if "audio" in ds.column_names else "audio_filepath"
            ds = ds.cast_column(audio_col, Audio(decode=False))
            if skip_remaining > 0:
                ds = ds.skip(skip_remaining)
                skip_remaining = 0
            try:
                for item in ds:
                    if min_upvotes > 0:
                        if int(item.get("up_votes", 0)) < min_upvotes or int(item.get("down_votes", 0)) > 0:
                            continue
                    text = str(item.get("text") or item.get("sentence") or "").strip()
                    if not text:
                        continue
                    audio = item.get(audio_col) or {}
                    raw_bytes = audio.get("bytes")
                    audio_path = audio.get("path")
                    if raw_bytes:
                        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                    elif audio_path and Path(audio_path).exists():
                        arr, sr = sf.read(audio_path, dtype="float32")
                    else:
                        continue
                    encoded = to_16k_wav_bytes(arr, int(sr))
                    if not encoded:
                        continue
                    wav_bytes, dur = encoded
                    district = str(item.get("district") or item.get("region") or "").strip()
                    rows.append(
                        {
                            "source": source_tag,
                            "district": district,
                            "text": text,
                            "duration_sec": dur,
                            "wav_bytes": wav_bytes,
                        }
                    )
                    total += 1
                    hours += dur / 3600.0
                    if len(rows) >= SHARD_SIZE:
                        write_shard(rows, out_dir / f"extra_{source_tag}_{shard_idx:04d}.parquet")
                        print(f"[{source_tag}] Wrote shard {shard_idx:04d} ({total} clips, {hours:.2f}h)", flush=True)
                        shard_idx += 1
                        rows.clear()
                    if max_clips and total >= max_clips:
                        break
                break
            except Exception as exc:
                retries += 1
                if retries > 5:
                    raise
                print(f"[{source_tag}] Stream interrupted ({exc}); retrying ({retries}/5)...", flush=True)
                skip_remaining = total
                rows.clear()
                time.sleep(5 * retries)
        if max_clips and total >= max_clips:
            break

    if rows:
        write_shard(rows, out_dir / f"extra_{source_tag}_{shard_idx:04d}.parquet")
    print(f"[{source_tag}] Kept {total} clips ({hours:.2f}h)", flush=True)
    return total, hours


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest OpenSLR-79, Kathbath, and Common Voice Kannada shards")
    p.add_argument("--datasets", default="openslr79,kathbath", help="Comma-separated: openslr79,kathbath,common_voice")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    p.add_argument("--max-per-source", type=int, default=0, help="Optional cap per dataset (0 = all)")
    args = p.parse_args()

    token = load_env_token()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.out_dir / "_tmp"
    cap = args.max_per_source or None
    requested = {s.strip().lower() for s in args.datasets.split(",") if s.strip()}

    summary: dict[str, dict[str, float | int]] = {}
    if "openslr79" in requested:
        c, h = ingest_openslr79(args.out_dir, tmp_dir, cap)
        summary["openslr79"] = {"clips": c, "hours": round(h, 2)}
    if "kathbath" in requested:
        kb_sum, kb_eval_sum = ingest_kathbath_direct(args.out_dir, args.eval_dir, token, cap)
        summary["kathbath"] = kb_sum
        summary["kathbath_eval"] = kb_eval_sum
    if "common_voice" in requested:
        c, h = ingest_hf_stream(
            "mozilla-foundation/common_voice_17_0",
            "kn",
            ["train", "validation"],
            "common_voice",
            args.out_dir,
            token,
            cap,
            min_upvotes=2,
        )
        summary["common_voice"] = {"clips": c, "hours": round(h, 2)}

    report_path = args.out_dir / "ingest_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
