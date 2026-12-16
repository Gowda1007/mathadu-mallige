"""Targeted Kannada Sandhi, Samasa, Ottakshara & mid-word Svara auditor using Gemini + GPU CTC guard."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pyarrow.parquet as pq

from audit_v2_with_gemini import MODEL_POOL, call_gemini
from review_flagged_with_free_ais import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
SHARDS_DIR = ROOT / "ml" / "data" / "shards_v2_aligned"
OUT_JSONL = ROOT / "ml" / "data" / "v2_sandhi_repairs.jsonl"

MID_SWARA_RE = re.compile(r"[\u0C82-\u0CCD\u0CD5-\u0CE3][\u0C85-\u0C94]")
DOUBLE_MARK_RE = re.compile(r"\u0CCD\u0CCD|[\u0CBE-\u0CCC]{2}")

SANDHI_PROMPT = """You are a Kannada grammar, Sandhi, Samasa, and orthography expert.
Each JSON line is a full ASR sentence: {"id": "...", "source": "...", "district": "...", "text": "..."}.

Rule: In Kannada script, independent vowels (Swaras: ಅ ಆ ಇ ಈ ಉ ಊ ಋ ಎ ಏ ಐ ಒ ಓ ಔ) belong ONLY at the start of a word (except in letter-by-letter acronyms).
Fix ONLY genuine mid-word Swara / Sandhi / Samasa / Ottakshara errors using full sentence context:
1) Virama + Swara merge into proper Matra / Lopa Sandhi (e.g., "ಬಂಡಲ್ಅನ್ನ" -> "ಬಂಡಲನ್ನ", "ಆಫೀಸ್ಅಲ್ಲಿ" -> "ಆಫೀಸಲ್ಲಿ", "ವಾಟರ್ಅನ್ನು" -> "ವಾಟರನ್ನು", "ಕಟಿಂಗ್ಅನ್ನು" -> "ಕಟಿಂಗ್ ಅನ್ನು" or "ಕಟಿಂಗನ್ನು", "ನಾಕ್ಔಟ್" -> "ನಾಕೌಟ್").
2) Lopa / Savarnadeergha / Agama Sandhi or Samasa joins (e.g., "ಬಹುಉಪಯೋಗಿ" -> "ಬಹುಪಯೋಗಿ", "ಉಂಟುಆಗಲು" -> "ಉಂಟಾಗಲು", "ಮಾಡಬೇಕುಅನ್ನೋದು" -> "ಮಾಡಬೇಕನ್ನೋದು").
3) Missing space before a distinct Swara-initial word (e.g., "ತಿರುಗತಾಇದೆ" -> "ತಿರುಗತಾ ಇದೆ", "ಹೋಗ್ತಾಇರೋದು" -> "ಹೋಗ್ತಾ ಇರೋದು", "ಮೊನ್ನೆಒಂದು" -> "ಮೊನ್ನೆ ಒಂದು", "ಗುಬ್ಬಚ್ಚಿಅಲ್ಲಿದೆ" -> "ಗುಬ್ಬಚ್ಚಿ ಅಲ್ಲಿದೆ").

CRITICAL EXCEPTIONS — DO NOT CHANGE:
- Letter-by-letter acronyms/abbreviations in Kannada script: e.g., "ಬಿಪಿಎಲ್", "ಇವಿಎಂ", "ಜೆಡಿಎಸ್ಗೆ", "ಆರ್ಟಿಪಿಸಿಆರ್", "ಡಿಎಸ್ಎಲ್ಆರ್", "ಸಿಎನ್ಎಸ್", "ಐವಿಎಫ್", "ಎಸ್ಡಿಎಂ", "ಎಂಆರ್ಐ".
- Authentic regional dialect words (keep "ಐತಿ", "ಹೊಂಟಿವಿ", "ಅದಾವು", "ಚಲೋ", "ಬ್ಯಾರೆ").

Output ONLY valid JSONL lines (no markdown) for sentences that need REPAIR:
{"id": "...", "action": "REPAIR", "fixed_text": "...", "reason": "short note"}
If none in the batch need changes, output: NONE"""


def main() -> None:
    load_dotenv(str(ROOT / ".env"))
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not found in .env")

    candidates: list[dict] = []
    for pf in sorted(SHARDS_DIR.glob("v2_combined_*.parquet")):
        tbl = pq.read_table(pf, columns=["source", "district", "text"])
        for idx, r in enumerate(tbl.to_pylist()):
            txt = str(r["text"])
            if MID_SWARA_RE.search(txt) or DOUBLE_MARK_RE.search(txt):
                candidates.append({
                    "id": f"{pf.stem}:{idx}",
                    "source": str(r["source"]),
                    "district": str(r["district"]),
                    "text": txt,
                })

    print(f"Found {len(candidates)} clips with mid-word Swara / double-mark grammar flags.", flush=True)

    # Temporarily swap AUDIT_PROMPT_ALL via call_gemini custom prompt? Pass inline using AUDIT_PROMPT_ALL patch:
    import audit_v2_with_gemini as aug
    aug.AUDIT_PROMPT_ALL = SANDHI_PROMPT

    batch_size = 60
    model_idx = 0
    repairs = 0
    total_batches = (len(candidates) + batch_size - 1) // batch_size

    with OUT_JSONL.open("w", encoding="utf-8") as fh:
        for i in range(0, len(candidates), batch_size):
            batch = candidates[i : i + batch_size]
            batch_map = {b["id"]: b["text"] for b in batch}
            bnum = i // batch_size + 1
            for attempt in range(len(MODEL_POOL) * 2):
                cur_model = MODEL_POOL[model_idx % len(MODEL_POOL)]
                try:
                    res = call_gemini(batch, api_key, model=cur_model, repair_only=True)
                    batch_rep = 0
                    for item in res:
                        cid = item.get("id")
                        fixed = str(item.get("fixed_text", "")).strip()
                        if cid in batch_map and item.get("action") == "REPAIR" and fixed and fixed != batch_map[cid]:
                            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                            repairs += 1
                            batch_rep += 1
                    fh.flush()
                    print(f"Sandhi Batch {bnum}/{total_batches} [{cur_model}]: +{batch_rep} repairs ({repairs} total)", flush=True)
                    break
                except Exception as exc:
                    model_idx += 1
                    nxt = MODEL_POOL[model_idx % len(MODEL_POOL)]
                    print(f"Sandhi Batch {bnum} error on {cur_model} ({exc}); rotating -> {nxt} (sleep 3s)", flush=True)
                    time.sleep(3)
            time.sleep(0.3)

    print(f"Sandhi audit complete -> {OUT_JSONL} (total repairs={repairs})", flush=True)


if __name__ == "__main__":
    main()
