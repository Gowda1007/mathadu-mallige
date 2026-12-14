"""High-precision local phonetic + 32-district dialect revival filter.

Evaluates unresolved clips in `ml/data/flagged_pool.db`:
- Folds `ref` and `pred_ctc` into sound-alike skeletons (`phonetic_key`).
- Checks stem coverage against `ml/data/kannada_32district_lexicon.db` and
  `ml/data/kannada_ai_suite.db` (Alar).
- Conservatively auto-clears borderline dialect clips (`avg_ctc_logprob >= -3.2`,
  `phonetic_similarity >= 0.72`, `lexicon_coverage >= 0.75`) as `KEEP_DIALECT`
  so they don't consume Free AI credits or manual review time.
"""

from __future__ import annotations

import difflib
import json
import sqlite3
from pathlib import Path

from kannada_grammar import candidate_stems, normalize_kannada, phonetic_key
from shard_cache import FlaggedPool

LEX_DB = Path("ml/data/kannada_32district_lexicon.db")
SUITE_DB = Path("ml/data/kannada_ai_suite.db")


def load_known_stems() -> set[str]:
    known: set[str] = set()
    if LEX_DB.exists():
        conn = sqlite3.connect(str(LEX_DB))
        for (w,) in conn.execute("SELECT word FROM words WHERE freq >= 2").fetchall():
            known.add(w)
        conn.close()
    if SUITE_DB.exists():
        conn = sqlite3.connect(str(SUITE_DB))
        for (w,) in conn.execute("SELECT DISTINCT entry FROM alar_entries").fetchall():
            known.add(w)
        conn.close()
    return known


def phonetic_similarity(ref: str, pred_ctc: str) -> float:
    a = phonetic_key(ref).replace(" ", "")
    b = phonetic_key(pred_ctc).replace(" ", "")
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def lexicon_coverage(ref: str, known_stems: set[str]) -> float:
    words = [w for w in normalize_kannada(ref).split() if w]
    if not words:
        return 0.0
    hits = 0
    for w in words:
        if any(st in known_stems for st in candidate_stems(w)):
            hits += 1
    return hits / len(words)


def main() -> None:
    known_stems = load_known_stems()
    pool = FlaggedPool()
    rows = pool.conn.execute(
        """
        SELECT clip_id, district, avg_ctc_logprob, quality_flag, ref, pred_ctc
        FROM flagged_clips
        WHERE (ai_action IS NULL OR ai_action = '')
        """
    ).fetchall()

    revived = 0
    for r in rows:
        score = float(r["avg_ctc_logprob"] or -9.9)
        if r["quality_flag"] != "LOW_CTC_SCORE" or score < -3.2:
            continue
        psim = phonetic_similarity(r["ref"] or "", r["pred_ctc"] or "")
        lcov = lexicon_coverage(r["ref"] or "", known_stems)
        if psim >= 0.72 and lcov >= 0.75:
            consensus = json.dumps(
                {
                    "revived_by": "phonetic_dialect_filter",
                    "phonetic_sim": round(psim, 3),
                    "lexicon_cov": round(lcov, 3),
                },
                ensure_ascii=False,
            )
            pool.update_ai_review(r["clip_id"], "KEEP_DIALECT", "", consensus)
            revived += 1

    pool.commit()
    remaining = pool.conn.execute(
        "SELECT COUNT(*) FROM flagged_clips WHERE (ai_action IS NULL OR ai_action = '')"
    ).fetchone()[0]
    pool.close()
    print(f"Phonetic+Dialect Filter: inspected={len(rows)} | auto_revived_KEEP_DIALECT={revived} | remaining_for_AI={remaining}")


if __name__ == "__main__":
    main()
