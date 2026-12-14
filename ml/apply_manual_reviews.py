"""Apply exported manual reviews (`flagged_reviewed.json`) to `flagged_pool.db`.

Rules per user specification:
- `KEEP_DIALECT` with NO clicked `badWords` -> `OK_DIALECT` (verified good).
- `KEEP_DIALECT` WITH clicked `badWords` -> `NEEDS_SUBTITLE_REPAIR` (wrongly
  subtitled words; do NOT delete words blindly—flag for Whisper/AI repair & re-alignment).
- `MISMATCH` -> `WRONG_SUBTITLE_MISMATCH` (entire sentence wrongly subtitled).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from shard_cache import FlaggedPool

SRC_REVIEW = Path.home() / "Downloads" / "flagged_reviewed.json"
LOCAL_COPY = Path("ml/data/flagged_reviewed.json")


def main() -> None:
    src = SRC_REVIEW if SRC_REVIEW.exists() else LOCAL_COPY
    if not src.exists():
        raise SystemExit(f"Review file not found at {SRC_REVIEW} or {LOCAL_COPY}")
    if src == SRC_REVIEW:
        LOCAL_COPY.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC_REVIEW, LOCAL_COPY)

    reviews = json.loads(src.read_text(encoding="utf-8"))
    pool = FlaggedPool()

    counts = {"OK_DIALECT": 0, "NEEDS_SUBTITLE_REPAIR": 0, "WRONG_SUBTITLE_MISMATCH": 0, "SKIPPED": 0}
    now = time.time()

    for item in reviews:
        cid = str(item.get("id", ""))
        status = str(item.get("status", "")).strip()
        bad_words = item.get("badWords") or []
        edited = (item.get("editedRef") or "").strip()

        if not cid or not status:
            counts["SKIPPED"] += 1
            continue

        if status == "MISMATCH":
            m_status = "WRONG_SUBTITLE_MISMATCH"
            m_ref = json.dumps({"wrong_words": bad_words, "edited": edited}, ensure_ascii=False)
        elif bad_words:
            m_status = "NEEDS_SUBTITLE_REPAIR"
            m_ref = json.dumps({"wrong_words": bad_words, "edited": edited}, ensure_ascii=False)
        else:
            m_status = "OK_DIALECT"
            m_ref = edited

        counts[m_status] += 1
        pool.conn.execute(
            """
            UPDATE flagged_clips
            SET manual_status = ?, manual_ref = ?, updated_at = ?
            WHERE clip_id = ?
            """,
            (m_status, m_ref, now, cid),
        )

    pool.commit()
    pool.close()
    print(f"Applied {len(reviews)} reviews from {src}: {counts}")


if __name__ == "__main__":
    main()
