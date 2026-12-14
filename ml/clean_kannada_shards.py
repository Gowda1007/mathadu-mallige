"""Audit, spell-check (lexicon-based), and clean packed Kannada Parquet shards before Kaggle upload.

Pipeline:
1. Strips Vaani inline noise/event tags (`<noise>`, `<static_noise>`, `</...>`) and `{...}` glosses.
2. Normalizes Unicode (NFC) and filters non-Kannada/duplicate rows.
3. Optional `--build-wiki-vocab` + `--spellcheck-shrutilipi`: builds a deterministic Kannada
   word-frequency lexicon from `wikimedia/wikipedia` (`20231101.kn`) + clean `IndicVoices`/`Fleurs`
   + `ml/data/govt_kannada/*.txt`, and performs conservative edit-distance-1 repairs on `Shrutilipi`
   typos (never touching `Vaani` or `IndicVoices` regional dialect words).
4. Writes `clean_report.json` and `spot_check_200.jsonl` (stratified 200-sample review set).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

TAG_RE = re.compile(r"</?[a-zA-Z0-9_\- ]+>")
BRACKET_TAG_RE = re.compile(r"\[[^\]]*\]")
BRACE_RE = re.compile(r"\{[^}]*\}")
SPLIT_MATRA_RE = re.compile(r"\s+([\u0C82\u0C83\u0CBE-\u0CCD])")
DISFLUENCY_RE = re.compile(r"-{2,}")
KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
KN_WORD_RE = re.compile(r"[\u0C80-\u0CFF]+")


def has_unintelligible_marker(text: str) -> bool:
    lower = text.lower()
    return "[unintelligible]" in lower or "<unintelligible>" in lower or "[inaudible]" in lower


def clean_transcript(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = TAG_RE.sub(" ", text)
    text = BRACKET_TAG_RE.sub(" ", text)
    text = BRACE_RE.sub(" ", text)
    text = DISFLUENCY_RE.sub(" ", text)
    text = text.replace("_", " ")
    text = SPLIT_MATRA_RE.sub(r"\1", text)
    return " ".join(text.split()).strip()


def is_valid_kannada(text: str, min_kn_chars: int = 3) -> bool:
    return len(text) >= min_kn_chars and len(KANNADA_RE.findall(text)) >= min_kn_chars


def build_kannada_lexicon(
    parquets: list[Path], govt_dir: Path, vocab_path: Path, wiki_docs: int = 5000
) -> Counter[str]:
    import pyarrow.parquet as pq

    freq: Counter[str] = Counter()
    # 1. Clean words from IndicVoices & Fleurs in our shards
    for pf in parquets:
        t = pq.read_table(pf, columns=["source", "text"])
        for row in t.to_pylist():
            if row["source"] in ("fleurs", "indicvoices"):
                for w in KN_WORD_RE.findall(unicodedata.normalize("NFC", str(row["text"]))):
                    freq[w] += 1

    # 2. Local Karnataka govt corpus if present
    if govt_dir.exists():
        for txt in govt_dir.glob("*.txt"):
            for w in KN_WORD_RE.findall(txt.read_text(encoding="utf-8", errors="ignore")):
                freq[w] += 1

    # 3. Kannada Wikipedia stream (deterministic real-word frequencies)
    try:
        from datasets import load_dataset

        hf_token = os.getenv("HF_TOKEN") or None
        wiki = load_dataset("wikimedia/wikipedia", "20231101.kn", split="train", streaming=True, token=hf_token)
        for i, doc in enumerate(wiki):
            if i >= wiki_docs:
                break
            for w in KN_WORD_RE.findall(unicodedata.normalize("NFC", str(doc.get("text", "")))):
                freq[w] += 1
        print(f"[LEXICON] Added {wiki_docs} Kannada Wikipedia docs -> {len(freq)} unique words")
    except Exception as exc:
        print(f"[LEXICON] Wikipedia skipped ({type(exc).__name__}): {exc}")

    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep words seen >= 2 times for reliable spelling reference
    reliable = {w: c for w, c in freq.items() if c >= 2}
    vocab_path.write_text(json.dumps(reliable, ensure_ascii=False), encoding="utf-8")
    return Counter(reliable)


def repair_word_ed1(word: str, lexicon: Counter[str]) -> tuple[str, bool]:
    """Conservative edit-distance-1 repair using high-frequency Kannada words."""
    if word in lexicon or len(word) < 3:
        return word, False

    # Kannada matras/halant/common chars for single-char insertion/substitution
    kn_chars = [chr(c) for c in range(0x0C85, 0x0CD7)]
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    cands = set()
    for L, R in splits:
        if R:
            cands.add(L + R[1:])  # delete
            for ch in kn_chars:
                cands.add(L + ch + R[1:])  # replace
        for ch in kn_chars:
            cands.add(L + ch + R)  # insert
    best = max((c for c in cands if c in lexicon and lexicon[c] >= 5), key=lambda c: lexicon[c], default=None)
    return (best, True) if best else (word, False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit & clean packed Kannada Parquet shards")
    p.add_argument("--in-dir", default="ml/data/shards")
    p.add_argument("--out-dir", default="ml/data/shards_clean")
    p.add_argument("--govt-dir", default="ml/data/govt_kannada")
    p.add_argument("--vocab-path", default="ml/data/kannada_vocab.json")
    p.add_argument("--quarantine-dir", default="ml/data/shards_unintelligible")
    p.add_argument("--build-wiki-vocab", action="store_true")
    p.add_argument("--spellcheck-shrutilipi", action="store_true")
    p.add_argument("--spot-check-count", type=int, default=200)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquets = sorted(in_dir.glob("*.parquet"))
    if not parquets:
        raise SystemExit(f"No .parquet files found in {in_dir}")

    lexicon: Counter[str] = Counter()
    vocab_path = Path(args.vocab_path)
    if args.build_wiki_vocab:
        lexicon = build_kannada_lexicon(parquets, Path(args.govt_dir), vocab_path)
    elif args.spellcheck_shrutilipi and vocab_path.exists():
        lexicon = Counter(json.loads(vocab_path.read_text(encoding="utf-8")))

    source_counts: Counter[str] = Counter()
    source_hours: Counter[str] = Counter()
    district_counts: Counter[str] = Counter()
    dropped = 0
    repaired_words = 0
    quarantined_rows = []
    seen_texts: set[tuple[str, str]] = set()
    spot_samples: dict[str, list[dict[str, str]]] = {}
    per_src_spot = max(1, args.spot_check_count // 4)

    for pf in parquets:
        table = pq.read_table(pf)
        rows = table.to_pylist()
        kept_rows = []
        for r in rows:
            raw_text = str(r["text"])
            if has_unintelligible_marker(raw_text):
                quarantined_rows.append(r)
                dropped += 1
                continue
            cleaned = clean_transcript(raw_text)
            if not is_valid_kannada(cleaned):
                dropped += 1
                continue

            # Never auto-mutate proper names or words; instead filter Shrutilipi by lexicon hit-rate (>= 0.85)
            was_repaired = False
            if args.spellcheck_shrutilipi and lexicon and r["source"] == "shrutilipi":
                words = KN_WORD_RE.findall(cleaned)
                if words:
                    known = sum(1 for w in words if w in lexicon)
                    if (known / len(words)) < 0.85:
                        dropped += 1
                        continue

            key = (r["source"], cleaned)
            if key in seen_texts:
                dropped += 1
                continue
            seen_texts.add(key)

            r["text"] = cleaned
            kept_rows.append(r)
            src = r["source"]
            source_counts[src] += 1
            source_hours[src] += float(r["duration_sec"]) / 3600.0
            if r.get("district"):
                district_counts[r["district"]] += 1

            bucket = spot_samples.setdefault(src, [])
            if len(bucket) < per_src_spot:
                bucket.append(
                    {
                        "source": src,
                        "district": str(r.get("district") or ""),
                        "duration_sec": round(float(r["duration_sec"]), 2),
                        "repaired": str(was_repaired),
                        "text": cleaned,
                    }
                )

        if kept_rows:
            out_table = pa.Table.from_pylist(kept_rows, schema=table.schema)
            pq.write_table(out_table, out_dir / pf.name, compression="zstd")

    spot_all = [item for lst in spot_samples.values() for item in lst]
    (out_dir / "spot_check_200.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in spot_all) + "\n",
        encoding="utf-8",
    )

    if quarantined_rows:
        q_dir = Path(args.quarantine_dir)
        q_dir.mkdir(parents=True, exist_ok=True)
        q_table = pa.Table.from_pylist(quarantined_rows, schema=table.schema)
        pq.write_table(q_table, q_dir / "unintelligible.parquet", compression="zstd")

    report = {
        "counts_by_source": dict(source_counts),
        "hours_by_source": {k: round(v, 2) for k, v in source_hours.items()},
        "districts_covered": len(district_counts),
        "top_districts": district_counts.most_common(15),
        "dropped_or_deduped": dropped,
        "quarantined_unintelligible": len(quarantined_rows),
        "shrutilipi_words_repaired": repaired_words,
        "spot_check_exported": len(spot_all),
    }
    (out_dir / "clean_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
