"""Generate multi-dialect Kannada + Kanglish + punctuation pairs using Kaggle AI Models ($10/day, 0 GPU hrs).

Covers 5 major Karnataka dialect/register styles for Stage 2 (`kaggle_train_text_normalizer.py`):
- Bengaluru / Old Mysuru (urban Kanglish + colloquial endings)
- Mangaluru / Karavali (coastal cadence & vocabulary)
- Hubballi-Dharwad / Uttara Karnataka (North Karnataka forms like `-ri`, `ಹೌದಲ್ರಿ`)
- Kalaburagi / Kalyana Karnataka (regional vocabulary & rhythm)
- Formal / DTP / Office Kannada (for Nudi/Baraha & document dictation)

Runs on Kaggle Notebooks using `kaggle_benchmarks` / Kaggle hosted models when available,
or reads `GEMINI_API_KEY` / `GROQ_API_KEY` locally for small tests. Never overwrites verbatim meaning.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

REGIONS = [
    ("bengaluru_mysuru", "Bengaluru and Old Mysuru everyday spoken Kannada mixed with natural English tech/office loanwords (Kanglish)"),
    ("karavali", "Mangaluru / Udupi / Karavali coastal spoken Kannada phrasing"),
    ("uttara_karnataka", "Hubballi-Dharwad / Belagavi North Karnataka spoken Kannada with natural -ri / -appa / regional endings"),
    ("kalyana_karnataka", "Kalaburagi / Bidar / Raichur Kalyana Karnataka conversational Kannada"),
    ("formal_dtp", "Formal office, news, and DTP Kannada sentences with numbers, dates, and punctuation"),
]

PROMPT_TEMPLATE = """Generate {n} realistic spoken-dictation pairs in JSONL for: {region_desc}.
Each JSON object must have exactly:
- "region": "{region_id}"
- "raw": unpunctuated ASR-style transcript (mix of Kannada script and/or Romanized Kanglish words as someone speaks aloud)
- "normalized": cleanly punctuated Kannada Unicode preserving the exact speaker meaning and dialect (do NOT erase regional dialect words)

Return ONLY valid JSONL lines, no markdown fences."""


def call_kaggle_or_local_llm(prompt: str) -> str:
    # 1. Try Kaggle's on-platform hosted model client (uses Daily AI Models $10/day quota)
    try:
        import kaggle_benchmarks as kbench  # type: ignore

        llm = kbench.llms.get("google/gemini-2.5-flash") or next(iter(kbench.llms.values()))
        resp = llm.prompt(prompt)
        return str(resp)
    except Exception:
        pass

    # 2. Local fallback via OpenAI-compatible Groq endpoint if GROQ_API_KEY is set
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        import urllib.request

        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7,
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {groq_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            body = json.loads(r.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"]

    raise RuntimeError(
        "Run inside a Kaggle Notebook with AI Models enabled, or set GROQ_API_KEY in .env."
    )


def extract_govt_corpus_pairs(corpus_dir: Path, max_pairs: int = 2000) -> list[dict[str, str]]:
    """Builds exact (unpunctuated raw, official normalized) pairs from public Karnataka govt text files."""
    import re

    if not corpus_dir.exists():
        return []
    pairs: list[dict[str, str]] = []
    punct_re = re.compile(r"[.,!?;:\"'()\[\]{}\-—–]+")
    for txt_file in sorted(corpus_dir.glob("*.txt")):
        for line in txt_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            clean = " ".join(line.split()).strip()
            if len(clean) < 15 or len(clean) > 300:
                continue
            raw = " ".join(punct_re.sub(" ", clean).split()).strip()
            if raw:
                pairs.append({"region": "formal_govt", "raw": raw, "normalized": clean})
            if len(pairs) >= max_pairs:
                return pairs
    return pairs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-dialect Kannada/Kanglish pair generator")
    p.add_argument("--out", default="./data/kannada_norm_pairs.jsonl")
    p.add_argument("--govt-corpus", default="./data/govt_kannada")
    p.add_argument("--per-region", type=int, default=40)
    args, _ = p.parse_known_args()
    return args


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept: list[dict[str, str]] = extract_govt_corpus_pairs(Path(args.govt_corpus))
    if kept:
        print(f"Loaded {len(kept)} formal_govt pairs from {args.govt_corpus}")
    for region_id, region_desc in REGIONS:
        prompt = PROMPT_TEMPLATE.format(
            n=args.per_region, region_id=region_id, region_desc=region_desc
        )
        try:
            raw_text = call_kaggle_or_local_llm(prompt)
        except Exception as exc:
            print(f"[SKIP] {region_id}: {type(exc).__name__}: {exc}")
            continue

        for line in raw_text.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
                if obj.get("raw") and obj.get("normalized"):
                    kept.append(
                        {
                            "region": str(obj.get("region", region_id)),
                            "raw": str(obj["raw"]).strip(),
                            "normalized": str(obj["normalized"]).strip(),
                        }
                    )
            except json.JSONDecodeError:
                continue

    with out_path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(kept)} multi-dialect pairs -> {out_path}")


if __name__ == "__main__":
    main()
