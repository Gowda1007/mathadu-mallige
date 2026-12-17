"""Prune bloated Standard/Formal Kannada (Kathbath + Shrutilipi) using Dataset Diversity + IndicConformer CER.

Keeps 100% of:
  - Regional spoken clips (`vaani`, `indicvoices`)
  - Mined YouTube missing-region / creator clips (`youtube_region`, `youtube_neural`)
  - Clean small anchors (`fleurs`, `openslr79`)

For `kathbath` + `shrutilipi` (when `pool_origin == "v2_clean"`):
  - Evaluates zero-shot `IndicConformer-600M` CTC CER vs. ground-truth transcript.
  - `0.03 <= CER <= 0.40` (Goldilocks informative hard zone) -> KEEP 100%
  - `CER < 0.03` (already mastered) -> KEEP 10% (highest lexical diversity / rare words)
  - `CER > 0.45` (likely mislabeled/corrupt GT) -> QUARANTINE (`prune_quarantine.jsonl`)

Writes balanced shards to `ml/data/v3_master_balanced/` + `inventory.json` (resumable via checkpoint).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import onnxruntime  # noqa: F401 - must precede torch/pyarrow on Windows
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from dotenv import load_dotenv
from transformers import AutoModel

ROOT = Path(__file__).resolve().parent.parent
MASTER_DIR = ROOT / "ml" / "data" / "v3_master_pool"
OUT_DIR = ROOT / "ml" / "data" / "v3_master_balanced"
SHARD_SIZE = 1000

KEEP_ALL_SOURCES = {"vaani", "indicvoices", "fleurs", "openslr79", "youtube_region", "youtube_neural"}


def norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t or "")
    t = re.sub(r"[.,!?;:\"'`~@#$%^&*()_+=\[\]{}<>/\\|।॥\-–—]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def char_cer(ref: str, hyp: str) -> float:
    a, b = list(norm(ref)), list(norm(hyp))
    if not a:
        return 1.0 if b else 0.0
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev, curr = curr, prev
    return prev[m] / n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--master-dir", type=Path, default=MASTER_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--easy-keep-rate", type=float, default=0.10, help="Fraction of CER < 0.03 clips to keep")
    parser.add_argument("--max-shards", type=int, default=0, help="0 = all shards")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    tok = os.getenv("HF_TOKEN")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "prune_checkpoint.json"
    done_shards = set(json.loads(ckpt_path.read_text(encoding="utf-8")).get("done_shards", [])) if ckpt_path.exists() else set()

    shards = sorted(args.master_dir.glob("v3_master_*.parquet"))
    if args.max_shards > 0:
        shards = shards[: args.max_shards]
    if not shards:
        raise FileNotFoundError(f"No shards in {args.master_dir}")

    print(f"[Prune] Loading IndicConformer-600M CTC for {len(shards)} shards ({len(done_shards)} already done)...", flush=True)
    asr = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True, token=tok)

    stats = Counter()
    rows: list[dict] = []
    quarantine_f = (args.out_dir / "prune_quarantine.jsonl").open("a", encoding="utf-8")
    out_idx = len(list(args.out_dir.glob("v3_balanced_*.parquet")))
    t0 = time.time()

    for sh_i, p in enumerate(shards):
        if p.name in done_shards:
            continue
        tbl = pq.read_table(p)
        cols = tbl.column_names
        data = {c: tbl[c].to_pylist() for c in cols}

        easy_candidates = []
        for i in range(tbl.num_rows):
            origin = data["pool_origin"][i]
            src = (data["source"][i] or "").lower()
            if origin != "v2_clean" or src in KEEP_ALL_SOURCES:
                if origin == "rejected_unintelligible":
                    stats["kept_rejected_for_rescue"] += 1
                else:
                    stats["kept_regional_or_anchor"] += 1
                rows.append({c: data[c][i] for c in cols})
                continue

            # Standard / Formal pool (`kathbath` / `shrutilipi`): score with IndicConformer CTC
            arr, sr = sf.read(io.BytesIO(data["wav_bytes"][i]), dtype="float32")
            if arr.ndim > 1:
                arr = arr[:, 0]
            with torch.no_grad():
                hyp = asr(torch.from_numpy(arr).unsqueeze(0), "kn", "ctc")
            cer = char_cer(data["text"][i], hyp)

            if cer > 0.45:
                stats["quarantined_gt_mismatch"] += 1
                quarantine_f.write(
                    json.dumps({"shard": p.name, "row": i, "source": src, "cer": round(cer, 3), "ref": data["text"][i], "hyp": hyp}, ensure_ascii=False) + "\n"
                )
            elif cer >= 0.03:
                stats["kept_standard_hard"] += 1
                rows.append({c: data[c][i] for c in cols})
            else:
                # Score lexical richness for easy-anchor sampling
                uniq = len(set((data["text"][i] or "").split()))
                easy_candidates.append((uniq, i))

        if easy_candidates:
            easy_candidates.sort(key=lambda x: -x[0])
            k_keep = max(1, int(round(len(easy_candidates) * args.easy_keep_rate)))
            for _, i in easy_candidates[:k_keep]:
                rows.append({c: data[c][i] for c in cols})
            stats["kept_standard_easy"] += k_keep
            stats["dropped_standard_easy"] += len(easy_candidates) - k_keep

        while len(rows) >= SHARD_SIZE:
            chunk = rows[:SHARD_SIZE]
            rows = rows[SHARD_SIZE:]
            pq.write_table(pa.Table.from_pylist(chunk, schema=tbl.schema), args.out_dir / f"v3_balanced_{out_idx:04d}.parquet", compression="zstd")
            out_idx += 1

        done_shards.add(p.name)
        ckpt_path.write_text(json.dumps({"done_shards": sorted(done_shards), "stats": dict(stats)}, indent=2), encoding="utf-8")
        if (sh_i + 1) % 5 == 0 or (sh_i + 1) == len(shards):
            print(f"[Prune] {sh_i+1}/{len(shards)} shards | {time.time() - t0:.1f}s | stats={dict(stats)}", flush=True)

    if rows:
        pq.write_table(pa.Table.from_pylist(rows, schema=tbl.schema), args.out_dir / f"v3_balanced_{out_idx:04d}.parquet", compression="zstd")
    quarantine_f.close()

    inv = {"stats": dict(stats), "balanced_shards": len(list(args.out_dir.glob("v3_balanced_*.parquet")))}
    (args.out_dir / "inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print("[Prune] Complete:", json.dumps(inv, indent=2), flush=True)


if __name__ == "__main__":
    main()
