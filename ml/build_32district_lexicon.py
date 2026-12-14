"""Build a 32-district Kannada + English + Kanglish lexicon & bigram corpus.

Reads only lightweight text/metadata columns from `ml/data/shards_enriched/`
plus `ml/data/kanglish_lexicon.json` (zero GPU, <150 MB RAM) so it can run
safely in parallel with GPU alignment.

Outputs:
- `ml/data/kannada_32district_lexicon.db` (SQLite: `words`, `district_vocab`, `bigrams`)
- `ml/data/kannada_32district_lexicon_stats.json` (compact summary per district)
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ENRICHED_DIR = Path("ml/data/shards_enriched")
KANGLISH_PATH = Path("ml/data/kanglish_lexicon.json")
OUT_DB = Path("ml/data/kannada_32district_lexicon.db")
OUT_STATS = Path("ml/data/kannada_32district_lexicon_stats.json")

PUNCT_RE = re.compile(r"[.\-_,!?;:\"'()\[\]{}।॥…“”‘’\u200c\u200d]+")
SPLIT_MATRA_RE = re.compile(r"\s+([\u0C82\u0C83\u0CBE-\u0CCD])")
KN_RE = re.compile(r"[\u0C80-\u0CFF]")
EN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9'\-]*$")


def clean_tokens(text: str) -> list[str]:
    text = SPLIT_MATRA_RE.sub(r"\1", text.replace("--", " ").replace("_", " "))
    out: list[str] = []
    for raw in text.split():
        tok = PUNCT_RE.sub("", raw).strip()
        if tok:
            out.append(tok)
    return out


def main() -> None:
    kanglish: dict[str, str] = {}
    if KANGLISH_PATH.exists():
        kanglish = json.loads(KANGLISH_PATH.read_text(encoding="utf-8"))

    global_freq: Counter[str] = Counter()
    district_freq: dict[str, Counter[str]] = defaultdict(Counter)
    word_districts: dict[str, set[str]] = defaultdict(set)
    bigram_freq: Counter[tuple[str, str]] = Counter()
    clip_count = 0

    shards = sorted(ENRICHED_DIR.glob("*.parquet"))
    for pf in shards:
        tbl = pq.read_table(pf, columns=["district", "text"])
        districts = tbl.column("district").to_pylist()
        texts = tbl.column("text").to_pylist()
        for dist, txt in zip(districts, texts):
            clip_count += 1
            d_name = str(dist or "Unknown").strip()
            toks = clean_tokens(str(txt or ""))
            for tok in toks:
                global_freq[tok] += 1
                district_freq[d_name][tok] += 1
                word_districts[tok].add(d_name)
            for a, b in zip(toks, toks[1:]):
                bigram_freq[(a, b)] += 1

    # Seed Kanglish words so every bilingual pair is always in the dictionary
    for kn_word in kanglish:
        if kn_word not in global_freq:
            global_freq[kn_word] = 1

    if OUT_DB.exists():
        OUT_DB.unlink()
    OUT_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(OUT_DB))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(
        """
        CREATE TABLE words (
            word TEXT PRIMARY KEY,
            freq INTEGER NOT NULL,
            is_kannada INTEGER NOT NULL,
            is_english INTEGER NOT NULL,
            kanglish_en TEXT,
            district_count INTEGER NOT NULL,
            districts_json TEXT NOT NULL
        );
        CREATE TABLE district_vocab (
            district TEXT NOT NULL,
            word TEXT NOT NULL,
            freq INTEGER NOT NULL,
            PRIMARY KEY (district, word)
        );
        CREATE TABLE bigrams (
            w1 TEXT NOT NULL,
            w2 TEXT NOT NULL,
            freq INTEGER NOT NULL,
            PRIMARY KEY (w1, w2)
        );
        CREATE INDEX idx_words_freq ON words(freq DESC);
        CREATE INDEX idx_dv_dist ON district_vocab(district, freq DESC);
        CREATE INDEX idx_bg_w1 ON bigrams(w1, freq DESC);
        """
    )

    word_rows = []
    for w, freq in global_freq.items():
        is_kn = 1 if KN_RE.search(w) else 0
        is_en = 1 if EN_RE.match(w) else 0
        dists = sorted(word_districts.get(w, set()))
        word_rows.append((w, freq, is_kn, is_en, kanglish.get(w, ""), len(dists), json.dumps(dists, ensure_ascii=False)))

    conn.executemany("INSERT INTO words VALUES (?, ?, ?, ?, ?, ?, ?)", word_rows)

    dv_rows = []
    for dist, cnt in district_freq.items():
        for w, freq in cnt.items():
            dv_rows.append((dist, w, freq))
    conn.executemany("INSERT INTO district_vocab VALUES (?, ?, ?)", dv_rows)

    bg_rows = [(a, b, f) for (a, b), f in bigram_freq.items() if f >= 2]
    conn.executemany("INSERT INTO bigrams VALUES (?, ?, ?)", bg_rows)
    conn.commit()
    conn.close()

    stats = {
        "clips_indexed": clip_count,
        "unique_words": len(global_freq),
        "kannada_words": sum(1 for w in global_freq if KN_RE.search(w)),
        "english_tokens": sum(1 for w in global_freq if EN_RE.match(w)),
        "kanglish_pairs": len(kanglish),
        "bigrams_freq_ge_2": len(bg_rows),
        "districts": {
            d: {"unique_words": len(c), "total_tokens": sum(c.values()), "top_10": c.most_common(10)}
            for d, c in sorted(district_freq.items())
        },
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Built {OUT_DB} | clips={clip_count} | unique_words={stats['unique_words']} "
        f"(kn={stats['kannada_words']}, en={stats['english_tokens']}, kanglish={stats['kanglish_pairs']}) "
        f"| bigrams={len(bg_rows)} | districts={len(district_freq)}"
    )


if __name__ == "__main__":
    main()
