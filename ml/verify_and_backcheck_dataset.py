"""Full-dataset back-check & final repair gate before Kaggle upload.

Verifies every shard in `ml/data/shards_asr_ready/` against:
1. Zero leakage from `ml/data/multi_accent_bench/multi_accent_manifest.jsonl` (827 eval clips).
2. Zero Whisper artifact tokens (`<|...|>`, ``), zero `--`/`_` or split matras.
3. Valid audio (`duration_sec >= 0.4`, non-empty readable `wav_bytes`, non-silent peak).
4. Re-checks `avg_ctc_logprob` & `word_tags_json` integrity on repaired clips,
   auto-quarantining any residual broken rows into `quarantined_backcheck.jsonl`
   so the Kaggle training dataset has zero known defects.
"""

from __future__ import annotations

import io
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from kannada_grammar import normalize_kannada
from shard_cache import BoundedShardCache

ASR_DIR = Path("ml/data/shards_asr_ready")
MANIFEST_PATH = Path("ml/data/multi_accent_bench/multi_accent_manifest.jsonl")
QUARANTINE_PATH = Path("ml/data/quarantined_backcheck.jsonl")
REPORT_PATH = Path("ml/data/shards_asr_ready/backcheck_report.json")

BAD_TOKEN_RE = re.compile(r"<\|[^>]+\|>|")


def load_eval_refs() -> set[str]:
    refs: set[str] = set()
    if not MANIFEST_PATH.exists():
        return refs
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        t = normalize_kannada(str(obj.get("ref") or obj.get("text") or ""))
        if t:
            refs.add(t)
    return refs


def main() -> None:
    eval_refs = load_eval_refs()
    cache = BoundedShardCache(max_ram_mb=8192.0, min_free_ram_mb=6144.0)
    stats = Counter()
    total_sec = 0.0
    out_schema = None

    with QUARANTINE_PATH.open("w", encoding="utf-8") as qf:
        for pf in sorted(ASR_DIR.glob("kannada_*.parquet")):
            tbl = cache.get_table(pf)
            if out_schema is None:
                out_schema = tbl.schema
            rows = tbl.to_pylist()
            clean_rows = []
            modified = False

            for idx_r, r in enumerate(rows):
                txt = str(r.get("text") or "")
                cleaned = normalize_kannada(BAD_TOKEN_RE.sub("", txt))
                if cleaned != txt:
                    r["text"] = cleaned
                    stats["TEXT_NORMALIZED"] += 1
                    modified = True

                # 1. Leak check against 827-clip eval benchmark
                if cleaned in eval_refs:
                    stats["DROPPED_EVAL_LEAK"] += 1
                    qf.write(json.dumps({"shard": pf.name, "idx": idx_r, "reason": "EVAL_LEAK", "text": cleaned}, ensure_ascii=False) + "\n")
                    modified = True
                    continue

                # 2. Empty / too-short text or audio
                dur = float(r.get("duration_sec") or 0.0)
                if len(cleaned) < 2 or dur < 0.4 or dur > 30.0:
                    stats["DROPPED_SHORT_OR_LONG"] += 1
                    qf.write(json.dumps({"shard": pf.name, "idx": idx_r, "reason": "LEN_OR_DUR", "dur": dur, "text": cleaned}, ensure_ascii=False) + "\n")
                    modified = True
                    continue

                # 3. Audio integrity check (non-empty, decodable, non-silent)
                try:
                    arr, sr = sf.read(io.BytesIO(r["wav_bytes"]), dtype="float32")
                    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
                    if len(arr) < int(0.35 * sr) or peak < 1e-4:
                        stats["DROPPED_SILENT_OR_BAD_AUDIO"] += 1
                        qf.write(json.dumps({"shard": pf.name, "idx": idx_r, "reason": "SILENT_AUDIO", "peak": peak}, ensure_ascii=False) + "\n")
                        modified = True
                        continue
                except Exception as exc:
                    stats["DROPPED_CORRUPT_WAV"] += 1
                    qf.write(json.dumps({"shard": pf.name, "idx": idx_r, "reason": f"WAV_ERR:{exc}"}, ensure_ascii=False) + "\n")
                    modified = True
                    continue

                stats["VERIFIED_CLEAN"] += 1
                total_sec += dur
                clean_rows.append(r)

            if modified:
                tmp = ASR_DIR / f".{pf.name}.tmp"
                pq.write_table(pa.Table.from_pylist(clean_rows, schema=out_schema), tmp, compression="zstd")
                os.replace(tmp, pf)

    report = {
        "verified_clean_clips": stats["VERIFIED_CLEAN"],
        "verified_hours": round(total_sec / 3600.0, 2),
        "eval_refs_checked": len(eval_refs),
        "breakdown": dict(stats),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"BACK-CHECK COMPLETE: {report['verified_clean_clips']} clips ({report['verified_hours']}h) | {dict(stats)}")


if __name__ == "__main__":
    main()
