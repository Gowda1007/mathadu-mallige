"""Automated 2-shard CTC alignment + Gemini context-aware transcript repair loop.

Resumes from the next unaligned shard in `ml/data/shards_enriched/`, processes 2 shards
per batch via `align_and_audit_shards.py --resume --max-shards 2`, and sends newly
flagged rows (with `ref`, `pred_ctc`, `district`, `tone_style`, `active_speech_sec`,
and `word_count`) to Gemini (`GEMINI_API_KEY` in `.env`) to classify:
- `KEEP_DIALECT` (authentic regional Kannada — keep untouched)
- `REPAIR` (clear typo/missing/duplicate word — proposes `fixed_ref`)
- `DROP_MISMATCH` (truncated/wrong audio-text pair)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from shard_cache import CreditBudgetGuard

PROMPT_HEADER = """You are a Kannada ASR transcript auditor. Each JSON line has:
- `district`, `tone_style`, `pitch_hz`, `duration_sec`, `active_speech_sec`, `word_count`
- `prev_ref`, `ref`, `next_ref` (neighboring clips, including across shard boundaries)
- `pred_ctc`: acoustic MMS-1b Kannada CTC prediction (what the audio sounded like)
- `quality_flag`: why it was flagged (`LOW_CPS`, `HIGH_CPS`, or `LOW_CTC_SCORE`)

Rules:
1) NEVER overwrite authentic regional Kannada dialect words (`ಇದರವ್ವನ`, `ಅಲ್ರೀ`, `ಐತಿ`, `ಹೆಂಗಸ್ರು`, `ಬ್ಯಾರೆ`). If `ref` matches the spoken dialect and `pred_ctc` just misheard the accent, output `action: "KEEP_DIALECT"`.
2) If `ref` has an obvious OCR/annotator typo, duplicated filler, or missing word clearly heard in `pred_ctc` + `active_speech_sec`, output `action: "REPAIR"` with `fixed_ref`.
3) If `ref` and audio are completely mismatched or truncated (`HIGH_CPS`/`LOW_CPS`), output `action: "DROP_MISMATCH"`.

Return ONLY valid JSONL lines: {"idx": <int>, "action": "...", "fixed_ref": "..."}"""


def call_gemini(api_key: str, batch_rows: list[dict]) -> list[dict]:
    payload_lines = "\n".join(json.dumps({"idx": i, **r}, ensure_ascii=False) for i, r in enumerate(batch_rows))
    body = {
        "contents": [{"parts": [{"text": f"{PROMPT_HEADER}\n\nINPUT:\n{payload_lines}"}]}],
        "generationConfig": {"temperature": 0.1},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def audit_new_flagged(api_key: str, start_line: int, repairs_path: Path) -> int:
    flagged_path = Path("ml/data/ctc_flagged_for_repair.jsonl")
    if not flagged_path.exists():
        return start_line
    lines = [json.loads(l) for l in flagged_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    new_rows = lines[start_line:]
    if not new_rows:
        return start_line

    with repairs_path.open("a", encoding="utf-8") as out_f:
        for i in range(0, len(new_rows), 20):
            chunk = new_rows[i : i + 20]
            try:
                decisions = call_gemini(api_key, chunk)
                for d in decisions:
                    idx = int(d.get("idx", -1))
                    if 0 <= idx < len(chunk):
                        merged = {**chunk[idx], **d}
                        out_f.write(json.dumps(merged, ensure_ascii=False) + "\n")
            except Exception as exc:
                print(f"[GEMINI BATCH ERR] {type(exc).__name__}: {exc}", flush=True)
    return len(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shards-per-batch", type=int, default=2)
    p.add_argument("--max-batches", type=int, default=1, help="Number of 2-shard batches to run (0 = all remaining)")
    p.add_argument("--skip-ai", action="store_true", help="Align shards and pool flagged clips without calling free AI APIs")
    p.add_argument("--ai-limit", type=int, default=60, help="Max pending old+new flagged clips per AI review pass")
    args = p.parse_args()

    in_dir = Path("ml/data/shards_enriched")
    out_dir = Path("ml/data/shards_aligned")
    budget = CreditBudgetGuard()
    batch = 0

    while True:
        remaining = [pf for pf in sorted(in_dir.glob("*.parquet")) if not (out_dir / pf.name).exists()]
        if not remaining:
            print("All shards aligned and pooled!", flush=True)
            break
        if args.max_batches > 0 and batch >= args.max_batches:
            print(f"Reached --max-batches={args.max_batches} ({len(remaining)} shards remaining).", flush=True)
            break

        batch += 1
        print(f"=== Batch {batch}: aligning next {args.shards_per_batch} shards ({len(remaining)} remaining) ===", flush=True)
        subprocess.check_call(
            [sys.executable, "ml/align_and_audit_shards.py", "--resume", "--max-shards", str(args.shards_per_batch)]
        )

        if not args.skip_ai:
            ok, reason = budget.can_spend(est_tokens=2000, est_requests=1)
            if not ok:
                print(f"[BUDGET PAUSE] Skipping AI review: {reason}", flush=True)
            else:
                subprocess.check_call(
                    [sys.executable, "ml/review_flagged_with_free_ais.py", "--limit", str(args.ai_limit)]
                )

    subprocess.check_call([sys.executable, "ml/build_flagged_preview.py"])
    print("Pipeline batch complete. Review UI updated at ml/data/flagged_preview/index.html (Kaggle upload remains paused until you confirm).", flush=True)


        if not args.skip_ai:
            ok, reason = budget.can_spend(est_tokens=2000, est_requests=1)
            if not ok:
                print(f"[BUDGET PAUSE] Skipping AI review: {reason}", flush=True)
            else:
                subprocess.check_call(
                    [sys.executable, "ml/review_flagged_with_free_ais.py", "--limit", str(args.ai_limit)]
                )



if __name__ == "__main__":
    main()
