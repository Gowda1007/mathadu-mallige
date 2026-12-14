"""Multi-provider Free AI consensus reviewer for CTC-flagged Kannada clips.

Reads unresolved low-score clips (both old and newly aligned iterations) from
`ml/data/flagged_pool.db`, queries configured free LLM APIs (`groq`, `nvidia`,
`openrouter`, `gemini`) using `.env`, computes majority/consensus action
(`KEEP_DIALECT`, `REPAIR`, `DROP_MISMATCH`), and saves results back to
`flagged_pool.db` and `ml/data/ai_reviews.jsonl` for later manual UI audit.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from shard_cache import CreditBudgetGuard, FlaggedPool


def load_dotenv(env_path: str = ".env") -> None:
    p = Path(env_path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

PROMPT_HEADER = """You are a Kannada ASR & dialect transcript auditor.
Each JSON line has:
- `clip_id`, `district`, `tone_style`, `duration_sec`, `active_speech_sec`, `word_count`, `pace_cps`
- `prev_ref`, `ref`, `next_ref` (surrounding context)
- `pred_ctc`: acoustic MMS-1b Kannada CTC prediction (what the audio sounded like)
- `quality_flag`: `LOW_CTC_SCORE`, `LOW_CPS`, or `HIGH_CPS`

Rules:
1) NEVER overwrite authentic regional Kannada dialect words (e.g. `ಇದರವ್ವನ`, `ಅಲ್ರೀ`, `ಐತಿ`, `ಹೆಂಗಸ್ರು`, `ಬ್ಯಾರೆ`). If `ref` matches the spoken dialect and `pred_ctc` misheard the accent, output `action: "KEEP_DIALECT"`.
2) If `ref` has a clear typo, missing word, or duplicate filler heard in `pred_ctc` + `active_speech_sec`, output `action: "REPAIR"` with `fixed_ref`.
3) If `ref` and audio are completely mismatched or truncated, output `action: "DROP_MISMATCH"`.

Return ONLY valid JSONL lines: {"clip_id": "...", "action": "...", "fixed_ref": "...", "reason": "short note"}"""


def _parse_jsonl(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError:
                pass
    return out


def call_openai_compat(url: str, api_key: str, model: str, prompt: str) -> list[dict[str, Any]]:
    body = {
        "model": model,
        "temperature": 0.1,
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MathaduMallige/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["choices"][0]["message"]["content"]
    return _parse_jsonl(text)


def call_gemini(api_key: str, model: str, prompt: str) -> list[dict[str, Any]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return _parse_jsonl(text)


def available_providers() -> list[tuple[str, Any]]:
    providers: list[tuple[str, Any]] = []
    if k := os.getenv("GROQ_API_KEY", "").strip():
        providers.append(("groq", lambda p, _k=k: call_openai_compat("https://api.groq.com/openai/v1/chat/completions", _k, "llama-3.3-70b-versatile", p)))
    if k := os.getenv("NVIDIA_API_KEY", "").strip():
        providers.append(("nvidia", lambda p, _k=k: call_openai_compat("https://integrate.api.nvidia.com/v1/chat/completions", _k, "minimaxai/minimax-m3.1-flash", p)))
    if k := os.getenv("OPENROUTER_API_KEY", "").strip():
        providers.append(("openrouter", lambda p, _k=k: call_openai_compat("https://openrouter.ai/api/v1/chat/completions", _k, "recursive/flint-v1.1:free", p)))
    if k := os.getenv("GEMINI_API_KEY", "").strip():
        providers.append(("gemini", lambda p, _k=k: call_gemini(_k, "gemini-2.0-flash", p)))
    return providers


def build_prompt(chunk: list[dict[str, Any]]) -> str:
    keys = [
        "clip_id", "district", "tone_style", "duration_sec", "active_speech_sec",
        "word_count", "pace_cps", "avg_ctc_logprob", "quality_flag",
        "prev_ref", "ref", "next_ref", "pred_ctc",
    ]
    lines = [json.dumps({k: row.get(k) for k in keys}, ensure_ascii=False) for row in chunk]
    return f"{PROMPT_HEADER}\n\nINPUT:\n" + "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=60, help="Max pending clips to review")
    p.add_argument("--batch-size", type=int, default=15, help="Clips per prompt")
    p.add_argument("--new-only", action="store_true", help="Only review latest iteration instead of old+new")
    args = p.parse_args()

    load_dotenv(".env")
    providers = available_providers()
    if not providers:
        raise SystemExit("No free LLM API keys found in .env (GROQ_API_KEY / NVIDIA_API_KEY / OPENROUTER_API_KEY / GEMINI_API_KEY)")

    pool = FlaggedPool()
    budget = CreditBudgetGuard()
    pending = pool.get_pending_ai_review(limit=args.limit, include_old=not args.new_only)
    if not pending:
        print("No pending flagged clips for AI review.", flush=True)
        pool.close()
        return

    cooldown_until: dict[str, float] = {}
    out_jsonl = Path("ml/data/ai_reviews.jsonl")
    reviewed = 0
    with out_jsonl.open("a", encoding="utf-8") as f:
        for i in range(0, len(pending), args.batch_size):
            chunk = pending[i : i + args.batch_size]
            prompt = build_prompt(chunk)
            est_tokens = max(1200, len(prompt) // 3)
            ok, reason = budget.can_spend(est_tokens=est_tokens, est_requests=1)
            if not ok:
                print(f"[BUDGET PAUSE] {reason}. Stopping early to protect credits.", flush=True)
                break

            votes_by_id: dict[str, list[dict[str, Any]]] = {c["clip_id"]: [] for c in chunk}
            has_extreme = any(float(c.get("avg_ctc_logprob") or 0.0) < -3.0 for c in chunk)
            max_providers = 2 if has_extreme else 1
            used_providers = 0

            for name, fn in providers:
                if used_providers >= max_providers:
                    break
                if time.time() < cooldown_until.get(name, 0.0):
                    continue
                ok_p, reason_p = budget.can_spend(est_tokens=est_tokens, est_requests=1)
                if not ok_p:
                    print(f"[BUDGET PAUSE] {reason_p}", flush=True)
                    break
                try:
                    items = fn(prompt)
                    budget.record(tokens=est_tokens, requests=1, tier="fast", note=f"{name} review ({len(chunk)} clips)")
                    used_providers += 1
                    for item in items:
                        cid = str(item.get("clip_id", ""))
                        if cid in votes_by_id:
                            votes_by_id[cid].append({"provider": name, **item})
                except urllib.error.HTTPError as exc:
                    if exc.code == 429:
                        cooldown_until[name] = time.time() + 120.0
                        print(f"[{name} 429 RATE LIMIT] Cooling down 120s, falling back to next free provider.", flush=True)
                    else:
                        cooldown_until[name] = time.time() + 600.0
                        print(f"[{name} HTTP {exc.code}] {exc} (pausing provider)", flush=True)
                except Exception as exc:
                    print(f"[{name} ERR] {type(exc).__name__}: {exc}", flush=True)

            for c in chunk:
                cid = c["clip_id"]
                votes = votes_by_id[cid]
                if not votes:
                    continue
                actions = Counter(v.get("action", "KEEP_DIALECT") for v in votes)
                best_action = actions.most_common(1)[0][0]
                fixed_ref = next((v.get("fixed_ref", "") for v in votes if v.get("action") == best_action and v.get("fixed_ref")), "")
                consensus = json.dumps({"votes": votes, "tally": dict(actions)}, ensure_ascii=False)
                pool.update_ai_review(cid, best_action, fixed_ref, consensus)
                f.write(json.dumps({"clip_id": cid, "action": best_action, "fixed_ref": fixed_ref, "votes": votes}, ensure_ascii=False) + "\n")
                reviewed += 1
            pool.commit()

    pool.close()
    print(f"Reviewed {reviewed} flagged clips across {len(providers)} provider(s) -> {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
