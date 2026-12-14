"""Clean-room Kannada morphology, Reverse Sandhi, Vibhakti & Phonetic engine.

100% original implementation (no third-party GPL/unlicensed code) for:
- Normalizing Kannada Unicode (split matras, ZWJ/ZWNJ, punctuation).
- Stripping Vibhakti (case suffixes) & plural/clitic endings to recover candidate
  base stems for spell-checking, ASR post-correction, and dictionary lookup.
- Reversing common Kannada Sandhi joins (Lopa, Agama, Adesha, Savarnadeergha).
- Mapping Kannada words into a phonetic skeleton (`phonetic_key`) that groups
  aspirated/unaspirated pairs, sibilants, and short/long vowels for dialect &
  ASR sound-alike matching.
"""

from __future__ import annotations

import re

SPLIT_MATRA_RE = re.compile(r"\s+([\u0C82\u0C83\u0CBE-\u0CCD])")
ZERO_WIDTH_RE = re.compile(r"[\u200c\u200d]")

# Common Kannada Vibhakti / plural / clitic suffixes (longest first)
VIBHAKTI_SUFFIXES = (
    "ಗಳಿಂದಾಗಿ", "ಗಳಿಗಾಗಿ", "ಗಳೊಂದಿಗೆ", "ಗಳಲ್ಲಿ", "ಗಳಿಂದ", "ಗಳಿಗೆ", "ಗಳನ್ನು", "ಗಳೇ", "ಗಳು", "ಗಳ",
    "ಕ್ಕಾಗಿ", "ಕ್ಕಿಂತ", "ಕ್ಕೆ", "ಯನ್ನು", "ಯಿಂದ", "ಯಲ್ಲಿ", "ಯದು", "ಯೇ",
    "ವನ್ನು", "ದಿಂದ", "ನಲ್ಲಿ", "ಲ್ಲಿ", "ಅನ್ನು", "ಇಂದ", "ಇಗೆ", "ಕ್ಕು", "ಗೆ", "ಕೆ", "ದ", "ನು", "ಳು", "ರು",
    "ಆಗಿ", "ಅಂತ", "ಎಂದು", "ಅಲ್ಲ", "ಇಲ್ಲ", "ಊ", "ಏ", "ಓ",
)

# Matra -> independent vowel for Lopa/Agama stem restoration
MATRA_TO_VOWEL = {
    "\u0CBE": "ಆ", "\u0CBF": "ಇ", "\u0CC0": "ಈ", "\u0CC1": "ಉ", "\u0CC2": "ಊ",
    "\u0CC3": "ಋ", "\u0CC6": "ಎ", "\u0CC7": "ಏ", "\u0CC8": "ಐ",
    "\u0CCA": "ಒ", "\u0CCB": "ಓ", "\u0CCC": "ಔ",
}

# Phonetic sound-class folding for dialect & ASR sound-alike comparison
PHONETIC_MAP = str.maketrans({
    "ಖ": "ಕ", "ಘ": "ಗ", "ಙ": "ನ",
    "ಛ": "ಚ", "ಝ": "ಜ", "ಞ": "ನ",
    "ಠ": "ಟ", "ಢ": "ಡ", "ಣ": "ನ",
    "ಥ": "ತ", "ಧ": "ದ",
    "ಫ": "ಪ", "ಭ": "ಬ",
    "ಶ": "ಸ", "ಷ": "ಸ", "ಳ": "ಲ", "ೞ": "ಲ",
    "ಆ": "ಅ", "ಈ": "ಇ", "ಊ": "ಉ", "ಏ": "ಎ", "ಓ": "ಒ",
    "\u0CBE": "", "\u0CC0": "\u0CBF", "\u0CC2": "\u0CC1",
    "\u0CC7": "\u0CC6", "\u0CCB": "\u0CCA",
    "\u0C82": "ಂ", "\u0C83": "",
})


def normalize_kannada(text: str) -> str:
    """Normalize split matras, zero-width chars, and whitespace."""
    t = ZERO_WIDTH_RE.sub("", text.replace("--", " ").replace("_", " "))
    t = SPLIT_MATRA_RE.sub(r"\1", t)
    return " ".join(t.split()).strip()


def phonetic_key(word: str) -> str:
    """Return a sound-alike phonetic skeleton for a Kannada word."""
    w = normalize_kannada(word)
    return w.translate(PHONETIC_MAP)


def candidate_stems(word: str) -> list[str]:
    """Return ordered candidate root/base stems by stripping Vibhakti & Sandhi."""
    w = normalize_kannada(word)
    stems: list[str] = [w]
    if len(w) < 3:
        return stems

    # 1. Strip Agama-v/y + suffix (e.g. ಮನೆಯಿಂದ -> ಮನೆ, ಹೂವನ್ನು -> ಹೂ / ಹೂವು)
    for suf in VIBHAKTI_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            base = w[: -len(suf)]
            stems.append(base)
            # Restore final 'ಉ' if Lopa dropped it before vowel-initial suffix
            if base and base[-1] not in MATRA_TO_VOWEL and base[-1] != "\u0CCD":
                stems.append(base + "\u0CC1")
            # Strip trailing Agama ಯ್ / ವ್
            if base.endswith(("ಯ", "ವ")) and len(base) >= 3:
                stems.append(base[:-1])

    # 2. Reverse simple Savarnadeergha / Guna / Lopa joins at boundary
    if "ಾ" in w[1:]:
        idx = w.rfind("ಾ")
        if 2 <= idx <= len(w) - 2:
            stems.append(w[:idx])
            stems.append(w[:idx] + "ಅ")

    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for s in stems:
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def tts_normalize_text(text: str) -> str:
    """Normalize Kannada + English text before feeding to TTS."""
    t = normalize_kannada(text)
    t = t.replace("।", ".").replace("॥", ".")
    return t
