"""CPU-only round-robin Kaggle Kannada shard packer (0 GPU hours used).

Spreads capacity evenly across all available Kannada datasets in 500-clip round-robin
rounds up to 18 GB per run (safe under Kaggle's ~20 GB `/kaggle/working` limit), and
optionally uploads directly to Private Kaggle Dataset `nithyanandagowdahg/mathadu-mallige-kannada-shards`
when `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`) is set in Kaggle Secrets.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MAX_PACKER_SECONDS = 10 * 3600  # 10h safe cap
DEFAULT_MAX_GB = 18.0
ROUND_CHUNK = 500  # Clips per dataset per round-robin turn so coverage stays balanced


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Round-robin Kannada shard packer")
    p.add_argument("--out-dir", default="./shards")
    p.add_argument("--max-gb", type=float, default=DEFAULT_MAX_GB)
    p.add_argument("--no-upload", action="store_true")
    args, _ = p.parse_known_args()
    return args


def ensure_deps() -> None:
    for mod, pkg in [("soundfile", "soundfile"), ("pyarrow", "pyarrow")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def resolve_secret(name: str) -> str | None:
    val = os.getenv(name)
    if val:
        return val.strip()
    try:
        from kaggle_secrets import UserSecretsClient

        secret = UserSecretsClient().get_secret(name)
        if secret:
            return secret.strip()
    except Exception:
        pass
    return None


def main() -> None:
    start_wall = time.monotonic()
    ensure_deps()
    args = parse_args()
    max_output_bytes = int(args.max_gb * (1024**3))
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
    except Exception:
        pass
    hf_token = resolve_secret("HF_TOKEN")
    kg_token = resolve_secret("KAGGLE_API_TOKEN") or resolve_secret("KAGGLE_API")
    print(f"Round-robin CPU Shard Packer | HF_TOKEN={bool(hf_token)} | KAGGLE_TOKEN={bool(kg_token)} | max_gb={args.max_gb}", flush=True)

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    from datasets import Audio, load_dataset

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # (source_tag, hf_repo, config, split, text_cols, max_clips)
    specs: list[tuple[str, str, str, str, tuple[str, ...], int]] = [
        ("vaani", "ARTPARK-IISc/Vaani", "Kannada", "train", ("transcript", "text", "sentence"), 100_000),
        ("indicvoices", "ai4bharat/IndicVoices", "kannada", "train", ("text", "verbatim", "normalized"), 100_000),
        ("shrutilipi", "ai4bharat/Shrutilipi", "kannada", "train", ("text", "sentence", "transcript"), 50_000),
        ("fleurs", "google/fleurs", "kn_in", "train", ("transcription",), 10_000),
    ]

    active_iters = []
    counts: dict[str, int] = {}
    caps: dict[str, int] = {}
    text_col_map: dict[str, tuple[str, ...]] = {}

    for tag, repo, cfg, split, text_cols, max_clips in specs:
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True, token=hf_token)
            for col, feat in (ds.features or {}).items():
                if isinstance(feat, Audio):
                    ds = ds.cast_column(col, Audio(decode=False))
            active_iters.append((tag, iter(ds)))
            counts[tag] = 0
            caps[tag] = max_clips
            text_col_map[tag] = text_cols
            print(f"[SOURCE OK] {repo} ({cfg})", flush=True)
        except Exception as exc:
            print(f"[SOURCE SKIP] {repo}: {type(exc).__name__}: {exc}", flush=True)

    if not active_iters:
        raise RuntimeError("No Kannada sources could be opened.")

    schema = pa.schema(
        [
            ("source", pa.string()),
            ("district", pa.string()),
            ("text", pa.string()),
            ("duration_sec", pa.float32()),
            ("wav_bytes", pa.binary()),
        ]
    )

    total_bytes = 0
    shard_idx = 0
    rows_source, rows_district, rows_text, rows_dur, rows_wav = [], [], [], [], []

    def dir_bytes(p: Path) -> int:
        return sum(f.stat().st_size for f in p.glob("*.parquet") if f.is_file())

    def to_16k_wav_bytes(audio_obj: dict[str, Any]) -> tuple[bytes, float]:
        raw = audio_obj.get("bytes")
        arr, sr = sf.read(io.BytesIO(raw)) if raw is not None else sf.read(audio_obj["path"])
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000:
            from scipy.signal import resample_poly
            arr = resample_poly(arr, 16000, sr)
        arr = arr.astype(np.float32)
        dur = float(len(arr) / 16000.0)
        buf = io.BytesIO()
        sf.write(buf, arr, 16000, format="WAV", subtype="PCM_16")
        return buf.getvalue(), dur

    def flush_shard() -> None:
        nonlocal shard_idx, total_bytes
        if not rows_text:
            return
        table = pa.table(
            {
                "source": rows_source,
                "district": rows_district,
                "text": rows_text,
                "duration_sec": rows_dur,
                "wav_bytes": rows_wav,
            },
            schema=schema,
        )
        shard_path = out_dir / f"kannada_{shard_idx:04d}.parquet"
        pq.write_table(table, shard_path, compression="zstd")
        shard_idx += 1
        rows_source.clear()
        rows_district.clear()
        rows_text.clear()
        rows_dur.clear()
        rows_wav.clear()
        total_bytes = dir_bytes(out_dir)
        print(f"Wrote {shard_path.name} | total={total_bytes / 1e9:.2f} GB | counts={counts}", flush=True)

    # Round-robin across all active sources so every dialect/domain stays represented
    while active_iters and total_bytes < max_output_bytes and (time.monotonic() - start_wall) < MAX_PACKER_SECONDS:
        next_iters = []
        for tag, it in active_iters:
            if total_bytes >= max_output_bytes or (time.monotonic() - start_wall) >= MAX_PACKER_SECONDS:
                break
            taken = 0
            exhausted = False
            while taken < ROUND_CHUNK and counts[tag] < caps[tag]:
                try:
                    item = next(it)
                except StopIteration:
                    exhausted = True
                    break
                except Exception as exc:
                    print(f"[STREAM ERR] {tag}: {type(exc).__name__}: {exc}", flush=True)
                    exhausted = True
                    break
                text = next((str(item[c]).strip() for c in text_col_map[tag] if c in item and item[c]), "")
                audio_obj = item.get("audio") or item.get("audio_filepath")
                if not text or not audio_obj:
                    continue
                try:
                    wav_bytes, dur = to_16k_wav_bytes(audio_obj)
                except Exception:
                    continue
                if dur < 0.5 or dur > 30.0:
                    continue
                rows_source.append(tag)
                rows_district.append(str(item.get("district") or "").strip())
                rows_text.append(text)
                rows_dur.append(dur)
                rows_wav.append(wav_bytes)
                counts[tag] += 1
                taken += 1
                if len(rows_text) >= 1000:
                    flush_shard()
            if not exhausted and counts[tag] < caps[tag]:
                next_iters.append((tag, it))
        active_iters = next_iters

    flush_shard()
    (out_dir / "dataset_summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print("Finished round-robin packing:", counts, f"| {total_bytes / 1e9:.2f} GB", flush=True)

    # Optionally publish directly to Private Kaggle Datasets (`214.75 GB` quota)
    if kg_token and not args.no_upload:
        try:
            os.environ["KAGGLE_API_TOKEN"] = kg_token
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()
            meta = {
                "title": "Mathadu Mallige Kannada Speech Shards",
                "id": "nithyanandagowdahg/mathadu-mallige-kannada-shards",
                "licenses": [{"name": "other"}],
            }
            (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            try:
                api.dataset_create_version(
                    str(out_dir),
                    version_notes="Round-robin Kannada ASR shards",
                    quiet=False,
                    dir_mode="zip",
                )
            except Exception:
                api.dataset_create_new(str(out_dir), public=False, quiet=False, dir_mode="zip")
            print("Published shards to Private Kaggle Dataset: nithyanandagowdahg/mathadu-mallige-kannada-shards", flush=True)
        except Exception as exc:
            print(f"[DATASET UPLOAD SKIP] {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
