"""Enrich clean Kannada Parquet shards with acoustic tags, word-level timestamps, and Kanglish lexicon.

Outputs `ml/data/shards_enriched/` with:
- Normalized 16 kHz mono WAV audio (boosts quiet <-25 dB clips safely without clipping).
- Utterance tags: `rms_db`, `pitch_hz`, `pitch_std_hz`, `voice_register`, `tone_style`,
  `multi_speaker_cue`, `pace_cps`, `pace_band`, `domain_tag`, `register_tag`.
- Word-level subtitle tags (`word_tags_json`): `[{"w", "s", "e", "hz", "db"}]` aligned across
  active speech frames (skipping silence pauses).
- Extracts `ml/data/kanglish_lexicon.json` from raw Vaani `{English}` pairs.
"""

from __future__ import annotations

import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

DOMAIN_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("govt_legal", ("ಸರ್ಕಾರ", "ಇಲಾಖೆ", "ಅಧಿನಿಯಮ", "ನ್ಯಾಯಾಲಯ", "ಸಚಿವ", "ಕಾಯ್ದೆ", "ಅಧಿಕಾರಿ", "ಜಿಲ್ಲಾಧಿಕಾರಿ", "ಪಂಚಾಯಿತಿ")),
    ("rural_agri", ("ರೈತ", "ಬೆಳೆ", "ಮಳೆ", "ಕೆರೆ", "ಹೊಲ", "ತೋಟ", "ಕೃಷಿ", "ಹಸು", "ಬದ್ನೆಕಾಯಿ", "ಅಕ್ಕಿ", "ನೀರು")),
    ("tech_kanglish", ("ಕಂಪ್ಯೂಟರ್", "ಮೊಬೈಲ್", "ಫೋನ್", "ಕಾಲ್", "ಇಮೇಜ್", "ಚಾರ್ಜರ್", "ಮಾರ್ಕೆಟಿಂಗ್", "ಆಫೀಸ್", "ಬ್ಯಾಂಕ್", "ಮೆಷಿನ್", "ಬೈಕ್")),
    ("health_edu", ("ಆಸ್ಪತ್ರೆ", "ವೈದ್ಯ", "ಶಾಲೆ", "ಕಾಲೇಜು", "ವಿದ್ಯಾರ್ಥಿ", "ಪರೀಕ್ಷೆ", "ಆರೋಗ್ಯ", "ಔಷಧ")),
    ("news_politics", ("ಮುಖ್ಯಮಂತ್ರಿ", "ಚುನಾವಣೆ", "ಸಂಸದ", "ಸಚಿವ", "ವಿಧಾನಸಭೆ", "ಪಕ್ಷ", "ಸುದ್ದಿ")),
]

COLLOQUIAL_CUES = (
    "ಅಲ್ರೀ", "ಹೌದಲ್ರಿ", "ಐತಿ", "ಇದೈತೆ", "ಹೆಂಗಸ್ರು", "ಹುಡುಗ್ರು", "ಮಾಡ್ತೀನಿ", "ಬರ್ತೀನಿ",
    "ಹೋಗ್ತೀನಿ", "ಕಣೋ", "ಕಣ್ರೀ", "ಅಣ್ಣ", "ಅಪ್ಪ", "ತಗೋ", "ಹಾಕ್ಯಾರ್", "ನೆನ್ಪ್", "ಬ್ಯಾರೆ",
)

KANNADA_ENG_PAIR_RE = re.compile(r"([\u0C80-\u0CFF]+)\s*\{([A-Za-z][A-Za-z0-9 \-]{1,30})\}")


def extract_kanglish_lexicon(raw_dir: Path, out_path: Path) -> int:
    counts: Counter[tuple[str, str]] = Counter()
    for pf in sorted(raw_dir.glob("*.parquet")):
        t = pq.read_table(pf, columns=["source", "text"])
        for row in t.to_pylist():
            if row["source"] != "vaani":
                continue
            for kn_word, en_word in KANNADA_ENG_PAIR_RE.findall(str(row["text"])):
                counts[(kn_word.strip(), en_word.strip().lower())] += 1
    lex: dict[str, str] = {}
    for (kn_w, en_w), cnt in counts.most_common():
        if cnt >= 2 and kn_w not in lex:
            lex[kn_w] = en_w
    out_path.write_text(json.dumps(lex, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(lex)


def classify_domain(text: str) -> str:
    for tag, kws in DOMAIN_RULES:
        if any(k in text for k in kws):
            return tag
    return "daily_conv"


def classify_register(text: str, source: str) -> str:
    if source in ("fleurs", "shrutilipi"):
        return "formal_read"
    if any(cue in text for cue in COLLOQUIAL_CUES):
        return "colloquial_dialect"
    return "conversational"


def normalize_audio(arr: np.ndarray, target_rms: float = 0.08, max_gain: float = 6.0) -> tuple[np.ndarray, float]:
    rms = float(np.sqrt(np.mean(arr * arr)) + 1e-9)
    rms_db = round(20.0 * float(np.log10(rms)), 1)
    gain = min(max_gain, target_rms / rms)
    norm = arr * gain
    peak = float(np.max(np.abs(norm)) + 1e-9)
    if peak > 0.92:
        norm = norm * (0.92 / peak)
    return norm.astype(np.float32), rms_db


def frame_pitch_hz(frame: np.ndarray, sr: int = 16000) -> float | None:
    if np.sqrt(np.mean(frame * frame)) < 0.015:
        return None
    f = frame - np.mean(frame)
    corr = np.correlate(f, f, mode="full")[len(f) - 1 :]
    if corr[0] <= 1e-8:
        return None
    min_lag, max_lag = sr // 360, sr // 70
    seg = corr[min_lag:max_lag]
    if len(seg) == 0:
        return None
    best = int(np.argmax(seg))
    return (sr / float(min_lag + best)) if (seg[best] / corr[0] > 0.35) else None


def analyze_pitch_and_words(arr: np.ndarray, text: str, sr: int = 16000) -> tuple[float, float, bool, str]:
    frame_len, hop = int(0.03 * sr), int(0.015 * sr)
    pitches: list[float] = []
    active_times: list[float] = []

    for start in range(0, max(1, len(arr) - frame_len), hop):
        frame = arr[start : start + frame_len]
        if float(np.sqrt(np.mean(frame * frame))) >= 0.012:
            active_times.append(start / float(sr))
        hz = frame_pitch_hz(frame, sr)
        if hz is not None:
            pitches.append(hz)

    if len(pitches) >= 3:
        med = round(float(np.median(pitches)), 1)
        std = round(float(np.std(pitches)), 1)
        mid = len(pitches) // 2
        multi_cue = abs(float(np.median(pitches[:mid])) - float(np.median(pitches[mid:]))) > 45.0
    else:
        med = round(float(np.median(pitches)), 1) if pitches else 0.0
        std, multi_cue = 0.0, False

    # Align words across active speech frames (weighted by word length)
    words = [w for w in text.split() if w]
    dur = len(arr) / float(sr)
    if not active_times:
        active_times = [0.0, max(0.05, dur - 0.03)]

    word_tags = []
    if words:
        weights = [max(1, len(w)) for w in words]
        total_w = float(sum(weights))
        n_active = len(active_times)
        cum = 0.0
        for w, wt in zip(words, weights):
            i0 = min(n_active - 1, int((cum / total_w) * n_active))
            cum += wt
            i1 = min(n_active - 1, max(i0, int((cum / total_w) * n_active) - 1))
            s_t = round(active_times[i0], 2)
            e_t = round(min(dur, active_times[i1] + 0.04), 2)
            seg = arr[int(s_t * sr) : max(int(s_t * sr) + 1, int(e_t * sr))]
            w_db = round(20.0 * float(np.log10(float(np.sqrt(np.mean(seg * seg)) + 1e-9))), 1)
            w_hz = frame_pitch_hz(seg[:frame_len], sr) if len(seg) >= frame_len else None
            word_tags.append({"w": w, "s": s_t, "e": e_t, "hz": round(w_hz) if w_hz else 0, "db": w_db})

    return med, std, multi_cue, json.dumps(word_tags, ensure_ascii=False)


def main() -> None:
    raw_dir = Path("ml/data/shards")
    lex_count = extract_kanglish_lexicon(raw_dir, Path("ml/data/kanglish_lexicon.json"))
    print(f"Extracted {lex_count} Kanglish loanword pairs -> ml/data/kanglish_lexicon.json", flush=True)

    in_dir = Path("ml/data/shards_clean")
    out_dir = Path("ml/data/shards_enriched")
    out_dir.mkdir(parents=True, exist_ok=True)
    parquets = sorted(in_dir.glob("*.parquet"))
    if not parquets:
        raise SystemExit(f"No parquet files in {in_dir}")

    schema = pa.schema(
        [
            ("source", pa.string()),
            ("district", pa.string()),
            ("text", pa.string()),
            ("duration_sec", pa.float32()),
            ("rms_db", pa.float32()),
            ("pitch_hz", pa.float32()),
            ("pitch_std_hz", pa.float32()),
            ("voice_register", pa.string()),
            ("tone_style", pa.string()),
            ("multi_speaker_cue", pa.bool_()),
            ("pace_cps", pa.float32()),
            ("pace_band", pa.string()),
            ("domain_tag", pa.string()),
            ("register_tag", pa.string()),
            ("word_tags_json", pa.string()),
            ("wav_bytes", pa.binary()),
        ]
    )

    c_reg: Counter[str] = Counter()
    c_tone: Counter[str] = Counter()
    c_dom: Counter[str] = Counter()
    c_style: Counter[str] = Counter()
    c_multi = 0
    total = 0

    for idx_pf, pf in enumerate(parquets):
        rows = pq.read_table(pf).to_pylist()
        enriched = []
        for r in rows:
            arr, sr = sf.read(io.BytesIO(r["wav_bytes"]))
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            arr = arr.astype(np.float32)

            norm_arr, rms_db = normalize_audio(arr)
            text = str(r["text"])
            f0, f0_std, multi_cue, word_tags_json = analyze_pitch_and_words(norm_arr, text, sr)

            vreg = "unknown" if f0 == 0 else ("low_register" if f0 < 145 else ("mid_overlap" if f0 <= 175 else "high_register"))
            tstyle = "unknown" if f0 == 0 else ("monotone_read" if f0_std < 18.0 else ("expressive" if f0_std >= 28.0 else "balanced"))
            dur = float(r["duration_sec"])
            cps = round(len(text) / max(0.1, dur), 1)
            pband = "slow" if cps < 9 else ("moderate" if cps <= 14 else "fast")
            dtag = classify_domain(text)
            rtag = classify_register(text, r["source"])

            buf = io.BytesIO()
            sf.write(buf, norm_arr, sr, format="WAV", subtype="PCM_16")

            enriched.append(
                {
                    "source": r["source"],
                    "district": str(r.get("district") or ""),
                    "text": text,
                    "duration_sec": dur,
                    "rms_db": rms_db,
                    "pitch_hz": f0,
                    "pitch_std_hz": f0_std,
                    "voice_register": vreg,
                    "tone_style": tstyle,
                    "multi_speaker_cue": multi_cue,
                    "pace_cps": cps,
                    "pace_band": pband,
                    "domain_tag": dtag,
                    "register_tag": rtag,
                    "word_tags_json": word_tags_json,
                    "wav_bytes": buf.getvalue(),
                }
            )
            c_reg[vreg] += 1
            c_tone[tstyle] += 1
            c_dom[dtag] += 1
            c_style[rtag] += 1
            if multi_cue:
                c_multi += 1
            total += 1

        pq.write_table(pa.Table.from_pylist(enriched, schema=schema), out_dir / pf.name, compression="zstd")
        if (idx_pf + 1) % 10 == 0 or (idx_pf + 1) == len(parquets):
            print(f"Enriched {idx_pf + 1}/{len(parquets)} shards ({total} clips)...", flush=True)

    report = {
        "total_clips": total,
        "kanglish_lexicon_entries": lex_count,
        "voice_register": dict(c_reg),
        "tone_style": dict(c_tone),
        "domain_tag": dict(c_dom),
        "register_tag": dict(c_style),
        "multi_speaker_cue_clips": c_multi,
    }
    (out_dir / "enrichment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("ENRICHMENT REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
