"""Compute lexical, Kanglish-rate, and acoustic differences across Karnataka dialects in v3_master_pool.

Fixes Kanglish mis-grouping by detecting Latin/English tokens and common urban loanwords,
and extracts distinctive words per dialect (TF-IDF-style lift over Standard Kannada).
Saves `ml/data/v3_master_pool/dialect_differences.json`.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from auto_label_and_group_regions import map_region

ROOT = Path(__file__).resolve().parent.parent
MASTER_DIR = ROOT / "ml" / "data" / "v3_master_pool"

LATIN_RE = re.compile(r"[A-Za-z]{2,}")
KANGLISH_LOANWORDS = {
    "ಆಫೀಸ್", "ಟೈಮ್", "ಕಾಲ್", "ಪ್ರಾಬ್ಲಮ್", "ಮೀಟಿಂಗ್", "ಫೋನ್", "ವಿಡಿಯೋ",
    "ಕಂಪ್ಯೂಟರ್", "ಬಸ್", "ಟ್ರೈನ್", "ಚಾರ್ಜ್", "ಮೆಸೇಜ್", "ಲಾಗಿನ್", "ಅಪ್ಲೋಡ್",
    "ಡೌನ್ಲೋಡ್", "ಸಿಗ್ನಲ್", "ನೆಟ್ವರ್ಕ್", "ರೋಡ್", "ಹಾಸ್ಪಿಟಲ್", "ಸ್ಕೂಲ್", "ಕಾಲೇಜ್",
}
FORMAL_ENDINGS = ("ತ್ತದೆ", "ತ್ತವೆ", "ಇದ್ದಾರೆ", "ಇದ್ದರು", "ಆಗಿದೆ", "ಎಂದು", "ಅಲ್ಲದೆ", "ಹಾಗೂ")
SPOKEN_MARKERS = ("ತೈತಿ", "ಅಂತ", "ಆಗ್ತಾ", "ಮಾಡ್ತಾ", "ಬರ್ತಾ", "ಹೋಗ್ತಾ", "ನಮ್", "ಅವ್ರು", "ಇವ್ರು", "ಕಣೋ", "ರೀ")


def is_kanglish(text: str) -> bool:
    if LATIN_RE.search(text or ""):
        return True
    words = set((text or "").split())
    return bool(words & KANGLISH_LOANWORDS)


def main() -> None:
    shards = sorted(MASTER_DIR.glob("v3_master_*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No shards in {MASTER_DIR}")

    reg_clips = Counter()
    reg_hours = Counter()
    reg_kanglish = Counter()
    reg_formal = Counter()
    reg_spoken = Counter()
    reg_vocab = defaultdict(Counter)
    global_vocab = Counter()

    for p in shards:
        tbl = pq.read_table(p, columns=["source", "district", "text", "duration_sec"])
        for s, d, txt, dur in zip(
            tbl["source"].to_pylist(),
            tbl["district"].to_pylist(),
            tbl["text"].to_pylist(),
            tbl["duration_sec"].to_pylist(),
        ):
            t = txt or ""
            r = "Kanglish / Urban" if is_kanglish(t) else map_region(d, s)
            reg_clips[r] += 1
            reg_hours[r] += float(dur or 0.0) / 3600.0
            if is_kanglish(t):
                reg_kanglish[r] += 1
            words = t.split()
            if any(w.endswith(FORMAL_ENDINGS) or w in FORMAL_ENDINGS for w in words):
                reg_formal[r] += 1
            if any(m in t for m in SPOKEN_MARKERS):
                reg_spoken[r] += 1
            reg_vocab[r].update(words)
            global_vocab.update(words)

    total_all = max(1, sum(global_vocab.values()))
    profiles = []
    for r, n in reg_clips.most_common():
        r_tot = max(1, sum(reg_vocab[r].values()))
        # Distinctive words: high relative frequency lift vs global corpus & min count >= 8
        scored = []
        for w, cnt in reg_vocab[r].most_common(400):
            if cnt < 8 or len(w) < 2:
                continue
            p_r = cnt / r_tot
            p_g = global_vocab[w] / total_all
            lift = p_r / max(p_g, 1e-7)
            if lift >= 1.5:
                scored.append((lift, w, cnt))
        scored.sort(reverse=True)
        profiles.append(
            {
                "region": r,
                "clips": n,
                "hours": round(reg_hours[r], 2),
                "avg_sec": round((reg_hours[r] * 3600.0) / max(1, n), 2),
                "kanglish_pct": round(100.0 * reg_kanglish[r] / max(1, n), 1),
                "formal_pct": round(100.0 * reg_formal[r] / max(1, n), 1),
                "colloquial_pct": round(100.0 * reg_spoken[r] / max(1, n), 1),
                "distinctive_words": [{"word": w, "count": cnt, "lift": round(lift, 1)} for lift, w, cnt in scored[:10]],
            }
        )

    out_path = MASTER_DIR / "dialect_differences.json"
    out_path.write_text(json.dumps({"profiles": profiles}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DialectDiff] Saved {len(profiles)} dialect profiles -> {out_path}", flush=True)
    for pr in profiles:
        words_s = ", ".join(x["word"] for x in pr["distinctive_words"][:5])
        print(f"  {pr['region']:20s}: {pr['clips']:6d} clips ({pr['hours']:5.1f}h) | kanglish={pr['kanglish_pct']:4.1f}% formal={pr['formal_pct']:4.1f}% colloq={pr['colloquial_pct']:4.1f}% | words: {words_s}", flush=True)


if __name__ == "__main__":
    main()
