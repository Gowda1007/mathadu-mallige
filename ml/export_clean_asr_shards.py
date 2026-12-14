"""Export final clean, dialect-preserved, repaired ASR shards for Kaggle training.

Combines:
- `ml/data/shards_aligned/*.parquet` (52 shards, 38,007 clips)
- `ml/data/flagged_pool.db` (manual corrections, Whisper+MMS repairs, dialect keeps)
- `ml/data/multi_accent_bench/multi_accent_manifest.jsonl` (copied for leak-free eval exclusion)

Outputs:
- `ml/data/shards_asr_ready/kannada_*.parquet`
- `ml/data/shards_asr_ready/export_report.json`
"""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from shard_cache import BoundedShardCache, FlaggedPool

ALIGNED_DIR = Path("ml/data/shards_aligned")
OUT_DIR = Path("ml/data/shards_asr_ready")
BENCH_MANIFEST = Path("ml/data/multi_accent_bench/multi_accent_manifest.jsonl")
KANGLISH_PATH = Path("ml/data/kanglish_lexicon.json")

CASUAL_MARKERS = ("ಅಲ್ರೀ", "ಐತಿ", "ಬ್ಯಾರೆ", "ನಮಗಾ", "ಆಹ್ಹ್", "ಸುಮ್", "ಏನ್", "ಆಡ್ತಾ", "ಹೋಗ್ತಾ", "ಬರ್ತಾ", "ಅಂತ", "ಕಣ್ರಿ", "ರೀ ")
FORMAL_MARKERS = (
    "ಸರ್ಕಾರ", "ಮುಖ್ಯಮಂತ್ರಿ", "ಸಚಿವ", "ವಿಧಾನಸಭೆ", "ಲೋಕಸಭೆ", "ವರದಿ", "ಅಭ್ಯರ್ಥಿ",
    "ಪೊಲೀಸ್", "ಜಿಲ್ಲಾಧಿಕಾರಿ", "ಕಾರ್ಯಕ್ರಮ", "ಆದೇಶ", "ಅಧಿಸೂಚನೆ", "ಇಲಾಖೆ", "ಕಚೇರಿ",
    "ಯೋಜನೆ", "ನಿಯಮಾವಳಿ", "ಪ್ರಕಟಣೆ", "ಪ್ರಮಾಣಪತ್ರ", "ನ್ಯಾಯಾಲಯ", "ಅಧ್ಯಕ್ಷರು", "ಕಾರ್ಯದರ್ಶಿ",
    "ಮಹಾನಗರ", "ಪಂಚಾಯತಿ", "ಅರ್ಜಿ", "ಮಂಜೂರಾತಿ", "ಸುತ್ತೋಲೆ", "ರಾಜ್ಯಪಾಲ",
)


def load_kanglish_words() -> set[str]:
    if not KANGLISH_PATH.exists():
        return set()
    return set(json.loads(KANGLISH_PATH.read_text(encoding="utf-8")).keys())


def classify_style(row: dict, kanglish_words: set[str]) -> tuple[str, bool]:
    txt = str(row.get("text") or "")
    src = str(row.get("source") or "").lower()
    reg = str(row.get("register_tag") or "").lower()
    words = txt.split()
    k_hits = sum(1 for w in words if (w in kanglish_words) or (w.isascii() and w.isalpha()))
    has_kanglish = k_hits > 0

    # 3-class classification: kanglish | casual | formal
    if k_hits >= 2 or (k_hits >= 1 and len(words) <= 6):
        return "kanglish", True
    if any(m in txt for m in CASUAL_MARKERS):
        return "casual", has_kanglish
    if any(m in txt for m in FORMAL_MARKERS) or src in ("shrutilipi", "fleurs") or "formal" in reg or "news" in reg:
        return "formal", has_kanglish
    if src in ("vaani", "indicvoices") or "conversational" in reg or "casual" in reg:
        return "casual", has_kanglish
    return "formal", has_kanglish


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool = FlaggedPool()
    pool_map = {
        str(r["clip_id"]): dict(r)
        for r in pool.conn.execute("SELECT * FROM flagged_clips").fetchall()
    }
    pool.close()

    cache = BoundedShardCache(max_ram_mb=8192.0, min_free_ram_mb=6144.0)
    kanglish_words = load_kanglish_words()
    stats = Counter()
    style_counts = Counter()
    kanglish_count = 0
    district_counts = Counter()
    total_sec = 0.0
    out_schema = None

    for pf in sorted(ALIGNED_DIR.glob("kannada_*.parquet")):
        tbl = cache.get_table(pf)
        if out_schema is None:
            out_schema = tbl.schema.append(pa.field("speech_style", pa.string())).append(
                pa.field("has_kanglish", pa.bool_())
            )
        rows = tbl.to_pylist()
        kept_rows = []

        for idx_r, r in enumerate(rows):
            cid = f"{pf.stem}_{idx_r:04d}"
            qflag = r.get("quality_flag") or "OK"
            p = pool_map.get(cid)

            if qflag == "OK" and not p:
                stats["OK"] += 1
                kept = True
            else:
                m_status = (p or {}).get("manual_status") or ""
                ai_act = (p or {}).get("ai_action") or ""
                ctc = float((p or {}).get("avg_ctc_logprob") or r.get("avg_ctc_logprob") or -9.9)

                # 1. Explicit manual correction -> apply exact human text
                if m_status == "MANUALLY_CORRECTED" and (p or {}).get("manual_ref"):
                    r["text"] = p["manual_ref"]
                    r["quality_flag"] = "MANUALLY_CORRECTED"
                    r["avg_ctc_logprob"] = ctc
                    stats["MANUALLY_CORRECTED"] += 1
                    kept = True
                # 2. Explicit manual OK_DIALECT -> keep
                elif m_status == "OK_DIALECT":
                    r["quality_flag"] = "OK_DIALECT"
                    stats["OK_DIALECT"] += 1
                    kept = True
                # 3. Length-guarded Whisper+MMS repair -> apply repaired text
                elif ai_act in ("REPAIRED_ALIGNED_OK", "REPAIRED_BETTER_CTC") and (p or {}).get("ai_fixed_ref"):
                    r["text"] = p["ai_fixed_ref"]
                    r["quality_flag"] = ai_act
                    stats[ai_act] += 1
                    kept = True
                # 4. Phonetic/dialect auto-revived -> keep
                elif ai_act == "KEEP_DIALECT":
                    r["quality_flag"] = "KEEP_DIALECT"
                    stats["KEEP_DIALECT"] += 1
                    kept = True
                # 5. Drop all remaining unresolved / mismatched / CPS-anomalous clips
                else:
                    stats["DROPPED_UNVERIFIED_OR_MISMATCH"] += 1
                    kept = False

            if kept:
                style, has_k = classify_style(r, kanglish_words)
                r["speech_style"] = style
                r["has_kanglish"] = has_k
                style_counts[style] += 1
                if has_k:
                    kanglish_count += 1
                kept_rows.append(r)
                district_counts[str(r.get("district") or "Unknown")] += 1
                total_sec += float(r.get("duration_sec") or 0.0)

        tmp = OUT_DIR / f".{pf.name}.tmp"
        pq.write_table(pa.Table.from_pylist(kept_rows, schema=out_schema), tmp, compression="zstd")
        os.replace(tmp, OUT_DIR / pf.name)

    if BENCH_MANIFEST.exists():
        shutil.copy2(BENCH_MANIFEST, OUT_DIR / BENCH_MANIFEST.name)

    total_kept = sum(v for k, v in stats.items() if not k.startswith("DROPPED_"))
    report = {
        "total_kept_clips": total_kept,
        "total_hours": round(total_sec / 3600.0, 2),
        "districts_count": len(district_counts),
        "speech_style_counts": dict(style_counts),
        "has_kanglish_clips": kanglish_count,
        "breakdown": dict(stats),
        "top_districts": district_counts.most_common(15),
    }
    (OUT_DIR / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {total_kept} clips ({report['total_hours']}h) across {len(district_counts)} districts -> {OUT_DIR}")
    print("Breakdown:", dict(stats))


if __name__ == "__main__":
    main()
