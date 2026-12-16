"""Targeted Kannada compound-split, aspirate-typo, and homophone auditor using Gemini."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq

from review_flagged_with_free_ais import _parse_jsonl, load_dotenv

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "ml" / "data" / "shards_v2_aligned"
OUT_JSONL = ROOT / "ml" / "data" / "v2_ai_repairs.jsonl"
LEX_DB = ROOT / "ml" / "data" / "kannada_32district_lexicon.db"
VOCAB_JSON = ROOT / "ml" / "data" / "kannada_vocab.json"
KN_RE = re.compile(r"[\u0C80-\u0CFF]+")
ASPIRATE_TYPO_RE = re.compile(r"[ಖಘಛಝಠಢಥಧಫಭ].*(?:ತಿವಿ|ತೈತಿ|ತಾರೆ|ತೀನಿ|ತೀಯಾ|ವ್ರಿ)")

AUDIT_PROMPT = """You are a senior Kannada ASR transcript auditor (covering Mysuru, Bengaluru, North Karnataka, Kalaburagi, and Coastal dialects).
Each JSON line has: {"id": "...", "source": "...", "district": "...", "text": "..."}.

Fix ONLY clear annotator errors:
1) Split or merged compound words (e.g., "ಅಮಿತ್ ನನ್ನು" -> "ಅಮಿತ್ನನ್ನು", "ಹೋಟೆಲ್ ಗೆ" -> "ಹೋಟೆಲ್ಗೆ", or missing space between distinct words).
2) Clear aspirate/spelling typos in colloquial verbs/words (e.g., "ಹೊಂಥಿವಿ" -> "ಹೊಂಟಿವಿ", "ಹೊಂಥವ್ರಿ" -> "ಹೊಂಟಿವ್ರಿ").
3) Obvious homophone/typo errors where the sentence meaning is broken.

CRITICAL: NEVER standardize authentic regional dialect words that are spelled right (e.g., keep "ಹೊಂಟಿವಿ", "ಹೊಂಟಿವ್ರಿ", "ಚಲೋ", "ಐತಿ", "ಬ್ಯಾರೆ", "ಅಲ್ರೀ", "ಮಾಡ್ತೀನಿ", "ಹೆಂಗಸ್ರು").
If the transcript is already valid (even in dialect), output action "KEEP".

Return ONLY valid JSONL lines (no markdown):
{"id": "...", "action": "KEEP" | "REPAIR", "fixed_text": "...", "reason": "short note"}"""


MODEL_POOL = [
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
]

AUDIT_PROMPT_ALL = """You are a senior Kannada ASR transcript auditor (covering Mysuru, Bengaluru, North Karnataka, Kalaburagi, and Coastal dialects).
Each JSON line has: {"id": "...", "source": "...", "district": "...", "text": "..."}.

Fix ONLY clear annotator errors:
1) Split or merged compound words (e.g., "ಅಮಿತ್ ನನ್ನು" -> "ಅಮಿತ್ನನ್ನು", "ಹೋಟೆಲ್ ಗೆ" -> "ಹೋಟೆಲ್ಗೆ", or missing space between distinct words).
2) Clear aspirate/spelling typos in colloquial verbs/words (e.g., "ಹೊಂಥಿವಿ" -> "ಹೊಂಟಿವಿ", "ಹೊಂಥವ್ರಿ" -> "ಹೊಂಟಿವ್ರಿ").
3) Obvious homophone/typo errors where the sentence meaning is broken.

CRITICAL: NEVER standardize authentic regional dialect words that are spelled right (e.g., keep "ಹೊಂಟಿವಿ", "ಹೊಂಟಿವ್ರಿ", "ಚಲೋ", "ಐತಿ", "ಬ್ಯಾರೆ", "ಅಲ್ರೀ", "ಮಾಡ್ತೀನಿ", "ಹೆಂಗಸ್ರು").
Output ONLY valid JSONL lines (no markdown) for clips that need REPAIR. Omit clips that are already valid:
{"id": "...", "action": "REPAIR", "fixed_text": "...", "reason": "short note"}
If every clip in the batch is valid, output: NONE"""


def load_lexicon() -> set[str]:
    lex: set[str] = set()
    if LEX_DB.exists():
        con = sqlite3.connect(LEX_DB)
        tbl = [r[0] for r in con.execute("SELECT name FROM sqlite_master") if not r[0].startswith("sqlite_")][0]
        col = [c[1] for c in con.execute(f"PRAGMA table_info({tbl})")][0]
        lex.update(r[0] for r in con.execute(f"SELECT {col} FROM {tbl}"))
        con.close()
    if VOCAB_JSON.exists():
        lex.update(json.loads(VOCAB_JSON.read_text(encoding="utf-8")).keys())
    return lex


def call_gemini(batch: list[dict], api_key: str, model: str = "gemini-3.5-flash-lite", repair_only: bool = False) -> list[dict]:
    prompt = AUDIT_PROMPT_ALL if repair_only else AUDIT_PROMPT
    body_text = prompt + "\n\nInput:\n" + "\n".join(json.dumps(x, ensure_ascii=False) for x in batch)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(
            {
                "contents": [{"parts": [{"text": body_text}]}],
                "generationConfig": {"temperature": 0.1},
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    parts = payload["candidates"][0]["content"]["parts"]
    raw = "".join(p.get("text", "") for p in parts)
    if repair_only and raw.strip().upper() == "NONE":
        return []
    return _parse_jsonl(raw)


def main() -> None:
    p = argparse.ArgumentParser(description="Audit v2 transcripts with Gemini")
    p.add_argument("--in-dir", type=Path, default=IN_DIR)
    p.add_argument("--out", type=Path, default=OUT_JSONL)
    p.add_argument("--done-file", type=Path, default=ROOT / "ml" / "data" / "v2_ai_audit_done.txt")
    p.add_argument("--all", action="store_true", help="Audit all clips in --in-dir using REPAIR-only batching")
    p.add_argument("--max-clips", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=80)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    load_dotenv(str(ROOT / ".env"))
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not found in .env")

    done_ids: set[str] = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass
    if args.done_file.exists():
        done_ids.update(l.strip() for l in args.done_file.read_text(encoding="utf-8").splitlines() if l.strip())

    candidates: list[dict] = []
    if args.all:
        for pf in sorted(args.in_dir.glob("*.parquet")):
            tbl = pq.read_table(pf, columns=["source", "district", "text"])
            for row_idx, r in enumerate(tbl.to_pylist()):
                cid = f"{pf.stem}:{row_idx}"
                if cid in done_ids:
                    continue
                candidates.append(
                    {
                        "id": cid,
                        "source": str(r["source"]),
                        "district": str(r["district"]),
                        "text": str(r["text"]),
                    }
                )
        todo = candidates
        print(f"Full-corpus mode: {len(done_ids)} already done, {len(todo)} remaining to audit...", flush=True)
    else:
        lex = load_lexicon()
        for pf in sorted(args.in_dir.glob("*.parquet")):
            tbl = pq.read_table(pf, columns=["source", "district", "text", "avg_ctc_logprob"])
            for row_idx, r in enumerate(tbl.to_pylist()):
                text = str(r["text"])
                words = KN_RE.findall(text)
                has_split = any(
                    (words[i] + words[i + 1]) in lex and (words[i] not in lex or words[i + 1] not in lex)
                    for i in range(len(words) - 1)
                )
                has_aspirate_typo = any(w not in lex and ASPIRATE_TYPO_RE.search(w) for w in words)
                low_ctc = float(r["avg_ctc_logprob"]) < -1.1
                if has_split or has_aspirate_typo or low_ctc:
                    priority = (0 if has_aspirate_typo else 1 if has_split else 2, float(r["avg_ctc_logprob"]))
                    candidates.append(
                        {
                            "_prio": priority,
                            "id": f"{pf.stem}:{row_idx}",
                            "source": str(r["source"]),
                            "district": str(r["district"]),
                            "text": text,
                        }
                    )

        candidates.sort(key=lambda x: x["_prio"])
        selected = [{k: v for k, v in c.items() if k != "_prio"} for c in candidates[: args.max_clips]]
        todo = [c for c in selected if c["id"] not in done_ids]
        print(f"Found {len(candidates)} flagged candidates; auditing {len(todo)} remaining...", flush=True)

    repairs = 0
    model_idx = 0
    models_429: set[str] = set()
    stop_flag = False
    lock = threading.Lock()
    batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    total_batches = len(batches)

    with args.out.open("a", encoding="utf-8") as fh, args.done_file.open("a", encoding="utf-8") as dfh:
        def process_batch(bnum: int, batch: list[dict]) -> None:
            nonlocal repairs, model_idx, stop_flag
            batch_map = {b["id"]: b["text"] for b in batch}
            for attempt in range(len(MODEL_POOL) * 2):
                if stop_flag:
                    return
                with lock:
                    cur_model = MODEL_POOL[model_idx % len(MODEL_POOL)]
                try:
                    res = call_gemini(batch, api_key, model=cur_model, repair_only=args.all)
                    with lock:
                        models_429.discard(cur_model)
                        valid_repairs = 0
                        for item in res:
                            cid = item.get("id")
                            fixed = str(item.get("fixed_text", "")).strip()
                            if cid in batch_map and item.get("action") == "REPAIR" and fixed and fixed != batch_map[cid]:
                                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                                repairs += 1
                                valid_repairs += 1
                            elif not args.all and cid in batch_map:
                                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                        fh.flush()
                        for cid in batch_map:
                            dfh.write(cid + "\n")
                        dfh.flush()
                        if bnum % 10 == 0 or bnum == total_batches or valid_repairs > 0:
                            print(f"Batch {bnum}/{total_batches} [{cur_model}]: +{valid_repairs} repairs ({repairs} total new)", flush=True)
                    return
                except (urllib.error.URLError, http.client.HTTPException, OSError, KeyError, TimeoutError, json.JSONDecodeError) as exc:
                    if "429" in str(exc) or attempt >= 1:
                        with lock:
                            if "429" in str(exc):
                                models_429.add(cur_model)
                            model_idx += 1
                            nxt = MODEL_POOL[model_idx % len(MODEL_POOL)]
                            if len(models_429) >= len(MODEL_POOL):
                                stop_flag = True
                        print(f"Batch {bnum} error on {cur_model} ({exc}); rotating -> {nxt} (sleep 3s)", flush=True)
                        time.sleep(3)
                        if stop_flag:
                            print("All Gemini models returned 429; stopping cleanly at checkpoint.", flush=True)
                            return
                    else:
                        wait_s = 5 * (attempt + 1)
                        print(f"Batch {bnum} error ({exc}); sleeping {wait_s}s", flush=True)
                        time.sleep(wait_s)

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(process_batch, idx + 1, b) for idx, b in enumerate(batches)]
            for fut in as_completed(futs):
                fut.result()

    print(f"Audit complete -> {args.out} (new repairs={repairs})", flush=True)


if __name__ == "__main__":
    main()
