"""Dialect-aware Kannada + English + Kanglish spell-checker & local-LLM helper.

Uses `ml/data/kannada_32district_lexicon.db`:
- Protects authentic regional dialect words seen in the 32-district corpus.
- Heals split Kannada matra spaces and suggests edit-distance + bigram-ranked
  candidates for unknown words.
- Builds compact district-aware vocabulary context for pairing with a local LLM
  (Ollama / llama.cpp) or the Tauri app AI.
"""

from __future__ import annotations

import argparse
import difflib
import re
import sqlite3
from pathlib import Path

DB_PATH = Path("ml/data/kannada_32district_lexicon.db")
SPLIT_MATRA_RE = re.compile(r"\s+([\u0C82\u0C83\u0CBE-\u0CCD])")
PUNCT_RE = re.compile(r"^([.\-_,!?;:\"'()\[\]{}।॥…“”‘’]*)(.*?)([.\-_,!?;:\"'()\[\]{}।॥…“”‘’]*)$")


class KannadaSpellChecker:
    """Fast local spell-checker backed by the 32-district SQLite lexicon."""

    def __init__(self, db_path: Path = DB_PATH, min_known_freq: int = 2) -> None:
        if not db_path.exists():
            raise FileNotFoundError(f"Lexicon DB not found: {db_path}. Run ml/build_32district_lexicon.py first.")
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.min_known_freq = min_known_freq
        rows = self.conn.execute("SELECT word, freq, kanglish_en FROM words WHERE freq >= ?", (min_known_freq,)).fetchall()
        self.vocab: dict[str, int] = {w: f for w, f, _ in rows}
        self.kanglish: dict[str, str] = {w: en for w, _, en in rows if en}
        self.all_words = list(self.vocab.keys())

    def close(self) -> None:
        self.conn.close()

    def is_known(self, word: str, district: str | None = None) -> bool:
        if word in self.vocab:
            return True
        if district:
            row = self.conn.execute(
                "SELECT freq FROM district_vocab WHERE district = ? AND word = ?",
                (district, word),
            ).fetchone()
            if row:
                return True
        return False

    def suggest(self, word: str, prev_word: str = "", district: str | None = None, top_k: int = 5) -> list[tuple[str, float]]:
        # Filter candidate pool by length +/- 2 for speed
        n = len(word)
        pool = [w for w in self.all_words if abs(len(w) - n) <= 2 and (not word or w[0] == word[0])]
        if not pool:
            pool = [w for w in self.all_words if abs(len(w) - n) <= 2]
        matches = difflib.get_close_matches(word, pool, n=top_k * 3, cutoff=0.68)

        bigram_boost: dict[str, int] = {}
        if prev_word:
            for w2, bf in self.conn.execute("SELECT w2, freq FROM bigrams WHERE w1 = ?", (prev_word,)).fetchall():
                bigram_boost[w2] = bf

        dist_boost: dict[str, int] = {}
        if district and matches:
            placeholders = ",".join("?" for _ in matches)
            for w, df in self.conn.execute(
                f"SELECT word, freq FROM district_vocab WHERE district = ? AND word IN ({placeholders})",
                (district, *matches),
            ).fetchall():
                dist_boost[w] = df

        scored: list[tuple[str, float]] = []
        for cand in matches:
            sim = difflib.SequenceMatcher(None, word, cand).ratio()
            freq_bonus = min(0.15, (self.vocab.get(cand, 1) ** 0.25) * 0.02)
            bg_bonus = min(0.20, bigram_boost.get(cand, 0) * 0.03)
            d_bonus = 0.08 if cand in dist_boost else 0.0
            scored.append((cand, round(sim + freq_bonus + bg_bonus + d_bonus, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def check_text(self, text: str, district: str | None = None) -> dict:
        normalized = SPLIT_MATRA_RE.sub(r"\1", text.replace("--", " ").replace("_", " "))
        tokens = normalized.split()
        issues = []
        corrected_tokens = []
        prev_core = ""

        for tok in tokens:
            m = PUNCT_RE.match(tok)
            lead, core, trail = m.groups() if m else ("", tok, "")
            if not core or self.is_known(core, district=district):
                corrected_tokens.append(tok)
            else:
                sugg = self.suggest(core, prev_word=prev_core, district=district, top_k=3)
                issues.append({"token": core, "suggestions": sugg})
                best = sugg[0][0] if sugg and sugg[0][1] >= 0.86 else core
                corrected_tokens.append(f"{lead}{best}{trail}")
            prev_core = core

        return {
            "normalized": normalized,
            "corrected": " ".join(corrected_tokens),
            "issues": issues,
        }

    def district_prompt_context(self, district: str, top_n: int = 40) -> str:
        """Return compact district-aware vocabulary hint for a local LLM prompt."""
        rows = self.conn.execute(
            "SELECT word FROM district_vocab WHERE district = ? ORDER BY freq DESC LIMIT ?",
            (district, top_n),
        ).fetchall()
        words = ", ".join(r[0] for r in rows)
        return f"District={district} authentic high-freq terms: {words}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("text", help="Kannada/English text to spell-check")
    p.add_argument("--district", default=None, help="Optional Karnataka district for dialect preservation")
    args = p.parse_args()

    sc = KannadaSpellChecker()
    res = sc.check_text(args.text, district=args.district)
    print("Normalized:", res["normalized"])
    print("Corrected :", res["corrected"])
    print("Issues    :", res["issues"])
    sc.close()


if __name__ == "__main__":
    main()
