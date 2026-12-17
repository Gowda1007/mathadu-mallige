"""Lock the 9 final dialect classes, rebuild the v3 dialect lexicon, and compute normalized sampling weights.

9 Locked Classes:
  1. Kittur Karnataka
  2. Kalyana Karnataka
  3. Old Mysuru
  4. Karavali / Coastal
  5. Malnad & Central
  6. Bengaluru & East
  7. Kanglish / Urban
  8. Standard / Formal
  9. News / Radio

Combines:
  - `ml/data/v3_master_pool/dialect_differences.json` (distinctive words per class)
  - `ml/data/youtube_regions/video_ocr/roleplay_timeline.json` (social creator OCR events)
  - `ml/data/youtube_regions/shards_denoised/*.parquet` (social creator + missing-region transcripts)
  - `ml/data/kannada_32district_lexicon.db` (if present)

Outputs:
  - `ml/data/dialect_lexicon_v3.json`
  - `ml/data/v3_master_pool/normalized_sampling_weights.json`
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
MASTER_DIR = ROOT / "ml" / "data" / "v3_master_pool"
YT_ROOT = ROOT / "ml" / "data" / "youtube_regions"

LOCKED_9_CLASSES = [
    "Kittur Karnataka",
    "Kalyana Karnataka",
    "Old Mysuru",
    "Karavali / Coastal",
    "Malnad & Central",
    "Bengaluru & East",
    "Kanglish / Urban",
    "Standard / Formal",
]

# Target normalized epoch mix (~78% regional casual + 10% Kanglish + 12% unified Standard/Formal)
TARGET_CLASS_WEIGHTS = {
    "Kittur Karnataka": 0.15,
    "Kalyana Karnataka": 0.15,
    "Old Mysuru": 0.14,
    "Karavali / Coastal": 0.12,
    "Malnad & Central": 0.12,
    "Bengaluru & East": 0.10,
    "Kanglish / Urban": 0.10,
    "Standard / Formal": 0.12,
}


def main() -> None:
    diff_path = MASTER_DIR / "dialect_differences.json"
    diff_data = json.loads(diff_path.read_text(encoding="utf-8")) if diff_path.exists() else {"profiles": []}

    lexicon: dict[str, dict] = {c: {"distinctive_words": [], "creator_terms": [], "db_terms": []} for c in LOCKED_9_CLASSES}
    custom_path = ROOT / "ml" / "data" / "custom_dialects.json"
    custom_dialects = json.loads(custom_path.read_text(encoding="utf-8")).get("dialects", []) if custom_path.is_file() else []
    for dialect in custom_dialects:
        lexicon.setdefault(dialect, {"distinctive_words": [], "creator_terms": [], "db_terms": []})
    class_counts: dict[str, int] = {}

    for pr in diff_data.get("profiles", []):
        reg = "Standard / Formal" if pr["region"] in ("Unassigned", "News / Radio") else pr["region"]
        if reg not in lexicon:
            continue
        class_counts[reg] = class_counts.get(reg, 0) + pr["clips"]
        lexicon[reg]["distinctive_words"].extend(pr.get("distinctive_words", []))
        lexicon[reg]["stats"] = {
            "clips": pr["clips"],
            "hours": pr["hours"],
            "kanglish_pct": pr["kanglish_pct"],
            "formal_pct": pr["formal_pct"],
            "colloquial_pct": pr["colloquial_pct"],
        }

    # Enrich with social creator OCR roleplay terms + transcripts
    tl_path = YT_ROOT / "video_ocr" / "roleplay_timeline.json"
    if tl_path.exists():
        tl_data = json.loads(tl_path.read_text(encoding="utf-8"))
        creator_vocab: dict[str, Counter] = defaultdict(Counter)
        for v in tl_data.get("videos", []):
            for ev in v.get("timeline", []):
                hint = ev.get("dialect_hint", "")
                if hint in lexicon:
                    for tok in (ev.get("ocr_text") or "").split():
                        if len(tok) >= 2:
                            creator_vocab[hint][tok] += 1
        for reg, cnt in creator_vocab.items():
            lexicon[reg]["creator_terms"] = [w for w, _ in cnt.most_common(30)]

    mappings_path = ROOT / "ml" / "data" / "dialect_mappings_gt.json"
    if mappings_path.is_file():
        for mapping in json.loads(mappings_path.read_text(encoding="utf-8")).get("mappings", []):
            dialect = mapping.get("dialect", "")
            if dialect and mapping.get("phrase") and mapping.get("standard_meaning"):
                lexicon.setdefault(dialect, {"distinctive_words": [], "creator_terms": [], "db_terms": []})
                lexicon[dialect].setdefault("ground_truth_mappings", []).append(
                    {"phrase": mapping["phrase"], "standard_meaning": mapping["standard_meaning"]}
                )

    # Enrich with kannada_32district_lexicon.db if present
    db_path = ROOT / "ml" / "data" / "kannada_32district_lexicon.db"
    if db_path.exists():
        try:
            con = sqlite3.connect(str(db_path))
            cur = con.cursor()
            tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            lexicon["_db_tables"] = {"tables": tables}
            con.close()
        except Exception:
            pass

    out_lex = ROOT / "ml" / "data" / "dialect_lexicon_v3.json"
    out_lex.write_text(json.dumps({"locked_classes": LOCKED_9_CLASSES, "custom_dialects": custom_dialects, "lexicon": lexicon}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[LexiconV3] Saved locked 9-class lexicon -> {out_lex}", flush=True)

    # Compute per-clip sampling multipliers to normalize the 9 classes
    total_clips = max(1, sum(class_counts.values()))
    weights = {}
    for cls in LOCKED_9_CLASSES:
        n = max(1, class_counts.get(cls, 1))
        actual_share = n / total_clips
        target_share = TARGET_CLASS_WEIGHTS[cls]
        mult = round(min(12.0, max(0.15, target_share / actual_share)), 3)
        weights[cls] = {
            "raw_clips": n,
            "raw_share_pct": round(100.0 * actual_share, 2),
            "target_share_pct": round(100.0 * target_share, 2),
            "sampling_multiplier": mult,
        }

    out_w = MASTER_DIR / "normalized_sampling_weights.json"
    out_w.write_text(json.dumps({"locked_classes": LOCKED_9_CLASSES, "weights": weights}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[LexiconV3] Normalized sampling multipliers:", json.dumps(weights, indent=2), flush=True)


if __name__ == "__main__":
    main()
