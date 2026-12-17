"""Auto-label dialect clusters & summarize full Karnataka region coverage from cached features + Master Pool.

Uses the cached `ml/data/dialect_clusters/features_130d.npz` (87,370 clips) to:
  1. Fit a speaker-invariant LDA + LogisticRegression macro-region classifier on the 29,317 labeled clips.
  2. Auto-assign `region` and nearest `district` to every cluster in `clusters_summary.json`
     and pre-fill `cluster_labels.json` so the user only needs to verify/correct in the UI.
  3. Compute complete region & district coverage across `ml/data/v3_master_pool/`
     (including `youtube_regions/shards_neural` if present) and save `region_coverage.json`.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(__file__).resolve().parent.parent
CLUSTER_DIR = ROOT / "ml" / "data" / "dialect_clusters"
MASTER_DIR = ROOT / "ml" / "data" / "v3_master_pool"

DISTRICT_TO_REGION = {
    # 1. Kittur Karnataka
    "belgaum": "Kittur Karnataka", "belagavi": "Kittur Karnataka",
    "dharwad": "Kittur Karnataka", "gadag": "Kittur Karnataka",
    "haveri": "Kittur Karnataka", "bagalkot": "Kittur Karnataka",
    "bijapur": "Kittur Karnataka", "vijayapura": "Kittur Karnataka",
    "uttara kannada": "Kittur Karnataka", "northsouthgoa": "Kittur Karnataka",
    "havyaka kannada": "Kittur Karnataka",
    # 2. Kalyana Karnataka
    "gulbarga": "Kalyana Karnataka", "kalaburagi": "Kalyana Karnataka",
    "bidar": "Kalyana Karnataka", "raichur": "Kalyana Karnataka",
    "yadgir": "Kalyana Karnataka", "koppal": "Kalyana Karnataka",
    "bellary": "Kalyana Karnataka", "ballari": "Kalyana Karnataka",
    "vijayanagara": "Kalyana Karnataka",
    # 3. Karavali / Coastal
    "dakshina kannada": "Karavali / Coastal", "udupi": "Karavali / Coastal",
    "kundapura kannada": "Karavali / Coastal", "arebhashe kannada": "Karavali / Coastal",
    "kasaragod": "Karavali / Coastal",
    # 4. Malnad & Central
    "shimoga": "Malnad & Central", "shivamogga": "Malnad & Central",
    "chikkamagaluru": "Malnad & Central", "kodagu": "Malnad & Central",
    "hassan": "Malnad & Central", "davanagere": "Malnad & Central",
    "chitradurga": "Malnad & Central",
    # 5. Old Mysuru
    "mysore": "Old Mysuru", "mysuru": "Old Mysuru",
    "mandya": "Old Mysuru", "chamarajanagar": "Old Mysuru",
    "ramanagara": "Old Mysuru", "tumkur": "Old Mysuru", "tumakuru": "Old Mysuru",
    # 6. Bengaluru & East
    "bengaluru urban": "Bengaluru & East", "bangalore urban": "Bengaluru & East",
    "bangalore rural": "Bengaluru & East", "bengaluru rural": "Bengaluru & East",
    "kolar": "Bengaluru & East", "chikkaballapur": "Bengaluru & East",
}


def map_region(district: str, source: str = "") -> str:
    d = (district or "").strip().lower()
    if d in DISTRICT_TO_REGION:
        return DISTRICT_TO_REGION[d]
    if source.lower() in ("kathbath", "fleurs", "openslr79", "shrutilipi"):
        return "Standard / Formal"
    return "Standard / Formal"


def main() -> None:
    cache_npz = CLUSTER_DIR / "features_130d.npz"
    cache_meta = CLUSTER_DIR / "features_meta.json"
    summary_path = CLUSTER_DIR / "clusters_summary.json"
    labels_path = CLUSTER_DIR / "cluster_labels.json"

    if not (cache_npz.exists() and cache_meta.exists() and summary_path.exists()):
        raise FileNotFoundError("Missing cached clustering artifacts in ml/data/dialect_clusters/")

    X = np.load(cache_npz)["X"]
    all_meta = json.loads(cache_meta.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    dyn_cols = list(range(20, 120)) + [121, 123, 125, 127, 129]
    X_scaled = StandardScaler().fit_transform(X[:, dyn_cols])

    districts = np.array([m[3] for m in all_meta], dtype=object)
    sources = np.array([m[2] for m in all_meta], dtype=object)
    regions = np.array([map_region(d, s) for d, s in zip(districts, sources)], dtype=object)

    train_mask = np.array([r != "Standard / Formal" and r != "Unassigned" for r in regions], dtype=bool)
    lda = LinearDiscriminantAnalysis(n_components=5)
    X_lda = normalize(lda.fit(X_scaled[train_mask], regions[train_mask]).transform(X_scaled), norm="l2")

    clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
    clf.fit(X_lda[train_mask], regions[train_mask])

    # Load cluster assignments to compute per-cluster region probabilities
    assign_tbl = pq.read_table(CLUSTER_DIR / "clip_assignments.parquet", columns=["cluster_id"])
    cids = np.array(assign_tbl["cluster_id"].to_pylist(), dtype=np.int32)

    pre_labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
    for c in summary["clusters"]:
        cid = c["cluster_id"]
        mask = cids == cid
        if mask.sum() == 0:
            continue
        probs = clf.predict_proba(X_lda[mask]).mean(axis=0)
        best_idx = int(np.argmax(probs))
        pred_region = str(clf.classes_[best_idx])
        pred_conf = round(float(probs[best_idx]), 3)
        top_hint_dist = c["nearest_labeled_districts"][0]["district"] if c.get("nearest_labeled_districts") else ""

        c["auto_region"] = pred_region
        c["auto_confidence"] = pred_conf
        c["auto_district"] = top_hint_dist
        if str(cid) not in pre_labels or not pre_labels[str(cid)].get("region"):
            pre_labels[str(cid)] = {
                "region": pred_region,
                "district": top_hint_dist,
                "auto_labeled": True,
                "confidence": pred_conf,
            }
            c["assigned_region"] = pred_region
            c["assigned_district"] = top_hint_dist

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    labels_path.write_text(json.dumps(pre_labels, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[AutoLabel] Pre-labeled {len(summary['clusters'])} clusters -> {labels_path}", flush=True)

    # Compute full region coverage across v3_master_pool
    reg_clips = Counter()
    reg_hours = Counter()
    dist_clips = Counter()
    if MASTER_DIR.exists():
        for p in sorted(MASTER_DIR.glob("v3_master_*.parquet")):
            tbl = pq.read_table(p, columns=["source", "district", "duration_sec"])
            for s, d, dur in zip(tbl["source"].to_pylist(), tbl["district"].to_pylist(), tbl["duration_sec"].to_pylist()):
                r = map_region(d, s)
                reg_clips[r] += 1
                reg_hours[r] += float(dur or 0.0) / 3600.0
                if d:
                    dist_clips[d] += 1

    cov = {
        "by_region": {
            r: {"clips": reg_clips[r], "hours": round(reg_hours[r], 2)}
            for r in sorted(reg_clips.keys(), key=lambda k: -reg_clips[k])
        },
        "by_district": dist_clips.most_common(50),
    }
    (MASTER_DIR / "region_coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[AutoLabel] Region coverage:", json.dumps(cov["by_region"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
