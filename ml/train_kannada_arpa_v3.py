"""Build a pure-Python smoothed 5-gram ARPA language model + Kanglish/Dialect enforced lexicon.

Inputs (all eval-leakage guarded):
  - `ml/data/kenlm_v3/kannada_kenlm_train.txt` (54,394 balanced non-YouTube sentences)
  - `ml/data/kanglish_lexicon.json` (2,000+ Kanglish/English loanwords)
  - `ml/data/dialect_lexicon_v3.json` (9-class distinctive regional dialect vocabulary)
  - `ml/data/multi_accent_bench/multi_accent_manifest.jsonl` (strict eval-exclusion check)

Outputs:
  - `ml/data/kenlm_v3/kannada_v3_5gram.arpa`
  - `ml/data/kenlm_v3/lexicon_enforced_vocab.json`
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "ml/data/kenlm_v3/kannada_kenlm_train.txt"
KANGLISH_LEX = ROOT / "ml/data/kanglish_lexicon.json"
DIALECT_LEX = ROOT / "ml/data/dialect_lexicon_v3.json"
EVAL_MANIFEST = ROOT / "ml/data/multi_accent_bench/multi_accent_manifest.jsonl"
OUT_DIR = ROOT / "ml/data/kenlm_v3"


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").casefold()
    text = re.sub(r"[.,!?;:\"'`~@#$%^&*()_+=\[\]{}<>/\\|।॥\-–—]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_eval_refs(path: Path) -> set[str]:
    refs: set[str] = set()
    if not path.is_file():
        return refs
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            for k in ("ref", "ref_kanglish"):
                v = norm(str(row.get(k) or ""))
                if v:
                    refs.add(v)
    return refs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--min-count-2", type=int, default=2)
    parser.add_argument("--min-count-higher", type=int, default=3)
    parser.add_argument("--kanglish-boost", type=int, default=25, help="Virtual unigram count boost per Kanglish lexicon word")
    parser.add_argument("--dialect-boost", type=int, default=30, help="Virtual unigram count boost per regional dialect word")
    args = parser.parse_args()

    eval_refs = load_eval_refs(EVAL_MANIFEST)
    ngram_counts: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(args.order)]
    lines_used = 0
    skipped_eval = 0

    with args.corpus.open("r", encoding="utf-8") as f:
        for raw in f:
            line = norm(raw)
            if not line:
                continue
            if line in eval_refs:
                skipped_eval += 1
                continue
            lines_used += 1
            tokens = ["<s>"] + line.split() + ["</s>"]
            n_tok = len(tokens)
            for k in range(1, args.order + 1):
                for i in range(n_tok - k + 1):
                    ngram_counts[k - 1][tuple(tokens[i : i + k])] += 1

    # Enforce Kanglish & 9-class regional dialect vocabulary priors
    kanglish_words: set[str] = set()
    if KANGLISH_LEX.is_file():
        kdata = json.loads(KANGLISH_LEX.read_text(encoding="utf-8"))
        for kn_word, en_word in kdata.items():
            for w in (norm(kn_word), norm(en_word)):
                if w and " " not in w:
                    kanglish_words.add(w)
                    ngram_counts[0][(w,)] += args.kanglish_boost

    dialect_words: set[str] = set()
    if DIALECT_LEX.is_file():
        ddata = json.loads(DIALECT_LEX.read_text(encoding="utf-8")).get("lexicon", {})
        for reg, info in ddata.items():
            if reg in ("Standard / Formal", "News / Radio", "_db_tables"):
                continue
            for item in info.get("distinctive_words", []):
                w = norm(item.get("word", ""))
                if w and " " not in w:
                    dialect_words.add(w)
                    ngram_counts[0][(w,)] += args.dialect_boost

    ngram_counts[0][("<unk>",)] = 1

    # Prune higher-order n-grams for compact edge size
    pruned: list[dict[tuple[str, ...], int]] = [dict(ngram_counts[0])]
    for k in range(1, args.order):
        min_c = args.min_count_2 if k == 1 else args.min_count_higher
        pruned.append({ng: c for ng, c in ngram_counts[k].items() if c >= min_c})

    # Compute smoothed log10 probs (absolute discounting / Witten-Bell style) & backoff weights
    total_1 = max(1, sum(pruned[0].values()))
    vocab_size = len(pruned[0])
    log10_probs: list[dict[tuple[str, ...], float]] = [{} for _ in range(args.order)]
    backoffs: list[dict[tuple[str, ...], float]] = [{} for _ in range(args.order - 1)]

    # Unigrams
    for ng, c in pruned[0].items():
        if ng[0] == "<s>":
            log10_probs[0][ng] = -99.0
        else:
            p = (c + 0.5) / (total_1 + 0.5 * vocab_size)
            log10_probs[0][ng] = round(math.log10(max(p, 1e-12)), 6)

    # Higher orders with discounting d=0.75
    d = 0.75
    for k in range(1, args.order):
        ctx_totals: dict[tuple[str, ...], int] = defaultdict(int)
        ctx_types: dict[tuple[str, ...], int] = defaultdict(int)
        for ng, c in pruned[k].items():
            ctx = ng[:-1]
            ctx_totals[ctx] += c
            ctx_types[ctx] += 1
        for ng, c in pruned[k].items():
            ctx = ng[:-1]
            tot = ctx_totals[ctx]
            p_lower = 10.0 ** log10_probs[k - 1].get(ng[1:], -6.0)
            bow_mass = (d * ctx_types[ctx]) / max(tot, 1)
            p = max((c - d) / max(tot, 1), 1e-9) + bow_mass * p_lower
            log10_probs[k][ng] = round(math.log10(min(max(p, 1e-12), 1.0)), 6)
        if k < args.order:
            for ctx, tot in ctx_totals.items():
                bow_mass = (d * ctx_types[ctx]) / max(tot, 1)
                backoffs[k - 1][ctx] = round(math.log10(min(max(bow_mass, 1e-6), 1.0)), 6)

    # Ensure unigram backoffs exist
    for ng in pruned[0]:
        if ng not in backoffs[0]:
            backoffs[0][ng] = -0.30103

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arpa_path = args.out_dir / "kannada_v3_5gram.arpa"
    with arpa_path.open("w", encoding="utf-8") as out:
        out.write("\n\\data\\\n")
        for k in range(args.order):
            out.write(f"ngram {k+1}={len(pruned[k])}\n")
        for k in range(args.order):
            out.write(f"\n\\{k+1}-grams:\n")
            for ng in sorted(pruned[k].keys()):
                lp = log10_probs[k][ng]
                toks = " ".join(ng)
                if k < args.order - 1 and ng in backoffs[k]:
                    out.write(f"{lp}\t{toks}\t{backoffs[k][ng]}\n")
                else:
                    out.write(f"{lp}\t{toks}\n")
        out.write("\n\\end\\\n")

    enforced_vocab = {
        "lines_used": lines_used,
        "skipped_eval": skipped_eval,
        "ngram_counts": [len(p) for p in pruned],
        "kanglish_words_enforced": len(kanglish_words),
        "dialect_words_enforced": len(dialect_words),
        "arpa_path": str(arpa_path),
        "arpa_mb": round(arpa_path.stat().st_size / 1e6, 2),
    }
    (args.out_dir / "lexicon_enforced_vocab.json").write_text(
        json.dumps(enforced_vocab, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("[ARPA-V3] Built:", json.dumps(enforced_vocab, indent=2), flush=True)


if __name__ == "__main__":
    main()
