"""Unified Kannada AI Suite (ASR + TTS + Spellcheck + Dictionary + Local LLM Context).

Combines:
- 32-district spoken corpus (`ml/data/kannada_32district_lexicon.db`)
- Clean-room Kannada morphology, Reverse Sandhi & phonetic matching (`kannada_grammar.py`)
- Redistributable external knowledge bases (`ml/data/kannada_ai_suite.db`):
  - `kannadaroots` (MIT)
  - `halegannada-hosakannada` (CC-BY-4.0)
  - `alar-dict` (ODbL-1.0, kept with attribution)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from kannada_grammar import candidate_stems, normalize_kannada, phonetic_key, tts_normalize_text

LEXICON_DB = Path("ml/data/kannada_32district_lexicon.db")
SUITE_DB = Path("ml/data/kannada_ai_suite.db")


class KannadaAISuite:
    """Offline-first Kannada + English + 32-district AI knowledge & normalization engine."""

    def __init__(self, lexicon_db: Path = LEXICON_DB, suite_db: Path = SUITE_DB) -> None:
        self.lex_conn = sqlite3.connect(str(lexicon_db), check_same_thread=False) if lexicon_db.exists() else None
        self.suite_conn = sqlite3.connect(str(suite_db), check_same_thread=False) if suite_db.exists() else None

    def close(self) -> None:
        if self.lex_conn:
            self.lex_conn.close()
        if self.suite_conn:
            self.suite_conn.close()

    def lookup_word(self, word: str, district: str | None = None) -> dict[str, Any]:
        """Look up a word across 32-district corpus, Alar, KannadaRoots, and Halegannada."""
        w = normalize_kannada(word)
        stems = candidate_stems(w)
        result: dict[str, Any] = {
            "word": w,
            "phonetic_key": phonetic_key(w),
            "stems_tried": stems,
            "corpus_freq": 0,
            "district_freq": 0,
            "kanglish_en": "",
            "alar_defs": [],
            "verbal_roots": [],
            "halegannada_matches": [],
        }

        if self.lex_conn:
            for st in stems:
                row = self.lex_conn.execute(
                    "SELECT freq, kanglish_en FROM words WHERE word = ?", (st,)
                ).fetchone()
                if row:
                    result["corpus_freq"] = max(result["corpus_freq"], int(row[0]))
                    if row[1] and not result["kanglish_en"]:
                        result["kanglish_en"] = row[1]
                    break
            if district:
                for st in stems:
                    drow = self.lex_conn.execute(
                        "SELECT freq FROM district_vocab WHERE district = ? AND word = ?",
                        (district, st),
                    ).fetchone()
                    if drow:
                        result["district_freq"] = int(drow[0])
                        break

        if self.suite_conn:
            for st in stems:
                alar = self.suite_conn.execute(
                    "SELECT entry, pos, gloss, license FROM alar_entries WHERE entry = ? LIMIT 5",
                    (st,),
                ).fetchall()
                if alar:
                    result["alar_defs"] = [
                        {"entry": r[0], "pos": r[1], "gloss": r[2], "license": r[3]} for r in alar
                    ]
                    break

            for st in stems:
                roots = self.suite_conn.execute(
                    "SELECT root, meaning, source_note FROM kannada_roots WHERE root = ? LIMIT 5",
                    (st,),
                ).fetchall()
                if roots:
                    result["verbal_roots"] = [
                        {"root": r[0], "meaning": r[1], "source": r[2]} for r in roots
                    ]
                    break

            hale = self.suite_conn.execute(
                "SELECT old_text, modern_text FROM halegannada_pairs WHERE old_text LIKE ? OR modern_text LIKE ? LIMIT 3",
                (f"%{w}%", f"%{w}%"),
            ).fetchall()
            if hale:
                result["halegannada_matches"] = [{"old": r[0], "modern": r[1]} for r in hale]

        return result

    def prepare_for_tts(self, text: str) -> str:
        """Normalize Kannada/English text for cleaner TTS pronunciation."""
        return tts_normalize_text(text)

    def llm_rag_context(self, text: str, district: str | None = None) -> str:
        """Build compact bilingual + root + dialect context for a local LLM prompt."""
        words = [w for w in normalize_kannada(text).split() if len(w) >= 2][:12]
        notes = []
        for w in words:
            info = self.lookup_word(w, district=district)
            parts = []
            if info["kanglish_en"]:
                parts.append(f"en='{info['kanglish_en']}'")
            if info["alar_defs"]:
                parts.append(f"def='{info['alar_defs'][0]['gloss'][:80]}'")
            if info["verbal_roots"]:
                parts.append(f"root='{info['verbal_roots'][0]['root']}'")
            if info["district_freq"] > 0:
                parts.append(f"{district}_freq={info['district_freq']}")
            if parts:
                notes.append(f"{w}: {', '.join(parts)}")
        return "\n".join(notes)
