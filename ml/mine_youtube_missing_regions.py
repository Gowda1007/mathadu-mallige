"""Batch YouTube dialect & missing-region audio miner + preprocessor for Kannada ASR.

Keeps all artifacts isolated in `ml/data/youtube_regions/`:
  - `raw_audio/<District>/<video_id>.wav` (16 kHz mono PCM16)
  - `shards/yt_<district>_<idx>.parquet` (schema: source, district, text, duration_sec, wav_bytes)
  - `mining_manifest.json` (resumable video download + preprocessing state)

Phases:
  --phase download    : Batch-download audio for all missing/low Karnataka districts via yt-dlp
  --phase preprocess  : VAD-segment + quality-filter + IndicConformer CTC/RNNT pseudo-label -> shards
  --phase all         : Run download then preprocess
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
YT_ROOT = ROOT / "ml" / "data" / "youtube_regions"
RAW_DIR = YT_ROOT / "raw_audio"
SHARD_DIR = YT_ROOT / "shards"
MANIFEST_PATH = YT_ROOT / "mining_manifest.json"

SHARD_SIZE = 500
SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("district", pa.string()),
        ("text", pa.string()),
        ("duration_sec", pa.float32()),
        ("wav_bytes", pa.binary()),
    ]
)

# Missing or critically underrepresented (<300 clips) districts in shards_v2_combined
MISSING_REGION_KEYS = [
    "Bengaluru Urban", "Bangalore Rural", "Kodagu", "Haveri", "Raichur",
    "Bagalkot", "Yadgir", "Vijayanagara", "Ramanagara", "Chikkamagaluru",
    "Davanagere", "Kolar", "Udupi", "Kasaragod",
]

# Full 37-region Karnataka dialect & accent taxonomy (all 31 districts + 6 distinct sub-dialects/border regions)
MISSING_REGION_QUERIES: dict[str, list[str]] = {
    # 1. Kittur Karnataka (North-West)
    "Belagavi": [
        "Belagavi Gokak Chikkodi Kannada local interview vlog",
        "ಬೆಳಗಾವಿ ಗೋಕಾಕ ಉತ್ತರ ಕರ್ನಾಟಕ ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Dharwad": [
        "Dharwad Hubballi Kannada local interview street talk",
        "ಧಾರವಾಡ ಹುಬ್ಬಳ್ಳಿ ಕನ್ನಡ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    "Gadag": [
        "Gadag Mundargi Kannada village interview talk",
        "ಗದಗ ಕನ್ನಡ ಗ್ರಾಮೀಣ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    "Haveri": [
        "Haveri Ranebennur North Karnataka Kannada interview vlog",
        "ಹಾವೇರಿ ರಾಣೆಬೆನ್ನೂರು ಉತ್ತರ ಕರ್ನಾಟಕ ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Bagalkot": [
        "Bagalkot Badami Jamkhandi Kannada village interview",
        "ಬಾಗಲಕೋಟೆ ಬಾದಾಮಿ ಉತ್ತರ ಕರ್ನಾಟಕ ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Vijayapura": [
        "Vijayapura Bijapur Kannada local dialect interview",
        "ವಿಜಯಪುರ ಬಿಜಾಪುರ ಉತ್ತರ ಕರ್ನಾಟಕ ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Uttara Kannada": [
        "Uttara Kannada Karwar Kumta Honnavar Kannada interview",
        "ಉತ್ತರ ಕನ್ನಡ ಕಾರವಾರ ಕುಮಟಾ ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Havyaka Kannada": [
        "Havyaka Kannada Sirsi Siddapur Sagar dialect talk",
        "ಹವ್ಯಕ ಕನ್ನಡ ಮಾತುಕತೆ ಶಿರಸಿ ಸಿದ್ದಾಪುರ",
    ],
    # 2. Kalyana Karnataka (North-East)
    "Kalaburagi": [
        "Kalaburagi Gulbarga Kannada local dialect interview",
        "ಕಲಬುರಗಿ ಗುಲ್ಬರ್ಗಾ ಕನ್ನಡ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    "Bidar": [
        "Bidar Basavakalyan Kannada local interview village talk",
        "ಬೀದರ್ ಬಸವಕಲ್ಯಾಣ ಕನ್ನಡ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    "Raichur": [
        "Raichur Sindhanur Kannada local talk farmer interview",
        "ರಾಯಚೂರು ಸಿಂಧನೂರು ಕನ್ನಡ ಗ್ರಾಮೀಣ ಮಾತುಕತೆ",
    ],
    "Yadgir": [
        "Yadgir Shorapur Kannada local interview public opinion",
        "ಯಾದಗಿರಿ ಸುರಪುರ ಕನ್ನಡ ಗ್ರಾಮೀಣ ಸಂದರ್ಶನ",
    ],
    "Koppal": [
        "Koppal Gangavathi Kannada local village interview",
        "ಕೊಪ್ಪಳ ಗಂಗಾವತಿ ಕನ್ನಡ ಗ್ರಾಮೀಣ ಮಾತುಕತೆ",
    ],
    "Ballari": [
        "Ballari Bellary Kannada local dialect interview talk",
        "ಬಳ್ಳಾರಿ ಕನ್ನಡ ಮಾತುಕತೆ ಜನರ ಸಂದರ್ಶನ",
    ],
    "Vijayanagara": [
        "Hospet Vijayanagara Hampi Kannada local interview vlog",
        "ಹೊಸಪೇಟೆ ವಿಜಯನಗರ ಕನ್ನಡ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    # 3. Karavali (Coastal Karnataka)
    "Dakshina Kannada": [
        "Mangaluru Dakshina Kannada Puttur Kannada interview",
        "ಮಂಗಳೂರು ದಕ್ಷಿಣ ಕನ್ನಡ ಪುತ್ತೂರು ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Udupi": [
        "Udupi Manipal Karkala Kannada dialect interview talk",
        "ಉಡುಪಿ ಕಾರ್ಕಳ ಕನ್ನಡ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    "Kundapura Kannada": [
        "Kundapura Kannada Kundagannada dialect conversation interview",
        "ಕುಂದಾಪುರ ಕನ್ನಡ ಕುಂದಗನ್ನಡ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    "Arebhashe Kannada": [
        "Arebhashe Sullia Gowda Kannada dialect talk",
        "ಅರೆಭಾಷೆ ಕನ್ನಡ ಸುಳ್ಯ ಕೊಡಗು ಮಾತುಕತೆ",
    ],
    # 4. Malnad & Central Karnataka
    "Shivamogga": [
        "Shivamogga Sagar Thirthahalli Malnad Kannada interview",
        "ಶಿವಮೊಗ್ಗ ಸಾಗರ ತೀರ್ಥಹಳ್ಳಿ ಮಲೆನಾಡು ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Chikkamagaluru": [
        "Chikkamagaluru Malnad Kannada local interview coffee estate",
        "ಚಿಕ್ಕಮಗಳೂರು ಮಲೆನಾಡು ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Kodagu": [
        "Kodagu Coorg Kannada local interview village vlog",
        "ಕೊಡಗು ಮಡಿಕೇರಿ ಕನ್ನಡ ಮಾತುಕತೆ ರೈತರ ಸಂದರ್ಶನ",
    ],
    "Hassan": [
        "Hassan Sakleshpur Arsikere Kannada local interview",
        "ಹಾಸನ ಸಕಲೇಶಪುರ ಕನ್ನಡ ಗ್ರಾಮೀಣ ಮಾತುಕತೆ",
    ],
    "Davanagere": [
        "Davanagere Harihara Kannada public interview vlog",
        "ದಾವಣಗೆರೆ ಹರಿಹರ ಕನ್ನಡ ಜನರ ಮಾತುಕತೆ",
    ],
    "Chitradurga": [
        "Chitradurga Hiriyur Challakere Kannada village interview",
        "ಚಿತ್ರದುರ್ಗ ಹಿರಿಯೂರು ಕನ್ನಡ ಗ್ರಾಮೀಣ ಮಾತುಕತೆ",
    ],
    # 5. Old Mysuru (South Karnataka)
    "Mysuru": [
        "Mysuru Nanjangud Kannada local street interview talk",
        "ಮೈಸೂರು ನಂಜನಗೂಡು ಕನ್ನಡ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    "Mandya": [
        "Mandya Maddur Pandavapura Kannada village farmer interview",
        "ಮಂಡ್ಯ ಮದ್ದೂರು ಪಾಂಡವಪುರ ಕನ್ನಡ ರೈತರ ಮಾತುಕತೆ",
    ],
    "Chamarajanagar": [
        "Chamarajanagar Kollegal Gundlupet Kannada village talk",
        "ಚಾಮರಾಜನಗರ ಕೊಳ್ಳೇಗಾಲ ಕನ್ನಡ ಗ್ರಾಮೀಣ ಮಾತುಕತೆ",
    ],
    "Ramanagara": [
        "Ramanagara Channapatna Kanakapura Kannada village talk",
        "ರಾಮನಗರ ಚನ್ನಪಟ್ಟಣ ಕನಕಪುರ ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Tumakuru": [
        "Tumakuru Tiptur Sira Kannada local interview vlog",
        "ತುಮಕೂರು ತಿಪಟೂರು ಶಿರಾ ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    # 6. Bengaluru, Eastern Bayaluseeme & Border Kannada
    "Bengaluru Urban": [
        "Bengaluru Kannada street interview public talk",
        "ಬೆಂಗಳೂರು ಕನ್ನಡ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    "Bangalore Rural": [
        "Bengaluru Rural Hoskote Doddaballapura village interview Kannada",
        "ದೊಡ್ಡಬಳ್ಳಾಪುರ ನೆಲಮಂಗಲ ಗ್ರಾಮೀಣ ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Kolar": [
        "Kolar Mulbagal Kannada local dialect interview village",
        "ಕೋಲಾರ ಮುಳಬಾಗಿಲು ಕನ್ನಡ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    "Chikkaballapur": [
        "Chikkaballapur Gauribidanur Kannada village interview",
        "ಚಿಕ್ಕಬಳ್ಳಾಪುರ ಗೌರಿಬಿದನೂರು ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Kasaragod": [
        "Kasaragod Kannada dialect interview talk",
        "ಕಾಸರಗೋಡು ಕನ್ನಡ ಮಾತುಕತೆ ಸಂದರ್ಶನ",
    ],
    "Solapur Kannada": [
        "Solapur Akkalkot Jath border Kannada speaking interview",
        "ಸೊಲ್ಲಾಪುರ ಅಕ್ಕಲಕೋಟೆ ಜತ್ತ ಗಡಿನಾಡ ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
    "Hosur Nilgiris Kannada": [
        "Thalavadi Hosur Nilgiris border Kannada dialect interview",
        "ತಾಳವಾಡಿ ಹೊಸೂರು ನೀಲಗಿರಿ ಗಡಿನಾಡ ಕನ್ನಡ ಮಾತುಕತೆ",
    ],
}

NEGATIVE_TERMS = "-song -songs -dj -remix -bgm -status -shorts -lyrical -jukebox"


def check_disk_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"videos": {}, "stats": {}}


def save_manifest(data: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def sanitize_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def batch_download(districts: list[str], videos_per_query: int, max_duration_sec: int, min_free_gb: float) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    videos = manifest.setdefault("videos", {})

    for district in districts:
        queries = MISSING_REGION_QUERIES.get(district)
        if not queries:
            print(f"[YT-Download] Unknown district '{district}', skipping.", flush=True)
            continue

        free_gb = check_disk_free_gb(RAW_DIR)
        if free_gb < min_free_gb:
            print(f"[YT-Download] Disk free {free_gb:.2f} GB < {min_free_gb:.2f} GB guard. Stopping.", flush=True)
            break

        dist_dir = RAW_DIR / sanitize_slug(district)
        dist_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[YT-Download] === {district} (free={free_gb:.1f} GB) ===", flush=True)

        for q in queries:
            search_spec = f"ytsearch{videos_per_query}:{q} {NEGATIVE_TERMS}"
            out_tmpl = str(dist_dir / "%(id)s.%(ext)s")
            cmd = [
                "yt-dlp",
                "--no-playlist",
                "--ignore-errors",
                "--no-warnings",
                "--match-filter", f"duration >= 45 & duration <= {max_duration_sec}",
                "--extract-audio",
                "--audio-format", "wav",
                "--postprocessor-args", "ffmpeg:-ac 1 -ar 16000 -sample_fmt s16",
                "--download-archive", str(YT_ROOT / "yt_archive.txt"),
                "--print", "after_move:%(id)s\t%(duration)s\t%(title)s",
                "-o", out_tmpl,
                search_spec,
            ]
            print(f"[YT-Download] Query: {q}", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            for line in (proc.stdout or "").splitlines():
                parts = line.split("\t", 2)
                if len(parts) == 3:
                    vid_id, dur_s, title = parts
                    wav_path = dist_dir / f"{vid_id}.wav"
                    if wav_path.exists():
                        videos[vid_id] = {
                            "video_id": vid_id,
                            "district": district,
                            "duration_sec": float(dur_s) if dur_s.replace(".", "", 1).isdigit() else 0.0,
                            "title": title,
                            "wav_path": str(wav_path.relative_to(ROOT)),
                            "preprocessed": False,
                        }
            save_manifest(manifest)

    print(f"\n[YT-Download] Total tracked videos in manifest: {len(videos)}", flush=True)


def kannada_char_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    kn = sum(1 for c in chars if "\u0C80" <= c <= "\u0CFF")
    return kn / len(chars)


def normalize_kannada_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def segment_audio(wav_path: Path, min_sec: float = 1.5, max_sec: float = 16.0) -> list[np.ndarray]:
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

    intervals = librosa.effects.split(audio, top_db=32, frame_length=1024, hop_length=256)
    if len(intervals) == 0:
        return []

    max_samples = int(max_sec * 16000)
    min_samples = int(min_sec * 16000)
    pad_samples = int(0.15 * 16000)
    max_gap_samples = int(0.75 * 16000)

    # Merge nearby speech intervals using continuous original audio (no choppy cuts!)
    merged: list[tuple[int, int]] = []
    cur_s = max(0, int(intervals[0][0]) - pad_samples)
    cur_e = min(audio.size, int(intervals[0][1]) + pad_samples)
    for raw_s, raw_e in intervals[1:]:
        s = max(0, int(raw_s) - pad_samples)
        e = min(audio.size, int(raw_e) + pad_samples)
        if s - cur_e <= max_gap_samples and (e - cur_s) <= max_samples:
            cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))

    chunks: list[np.ndarray] = []
    fade = int(0.015 * 16000)
    for s, e in merged:
        for off in range(s, e, max_samples):
            sub = audio[off : min(e, off + max_samples)].copy()
            if sub.size < min_samples:
                continue
            if sub.size > 2 * fade:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                sub[:fade] *= ramp
                sub[-fade:] *= ramp[::-1]
            chunks.append(sub)

    clean_chunks = []
    for c in chunks:
        rms = float(np.sqrt(np.mean(c ** 2)))
        peak = float(np.max(np.abs(c)))
        if rms < 0.008 or peak > 0.995:
            continue
        # Reject tonal music/constant hum via spectral flatness
        flat = float(np.mean(librosa.feature.spectral_flatness(y=c)))
        if flat > 0.45:
            continue
        clean_chunks.append(c)
    return clean_chunks


def encode_wav_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(arr, -1.0, 1.0), 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def preprocess_and_pseudo_label(min_agreement: float = 0.78) -> None:
    load_dotenv(ROOT / ".env")
    tok = os.getenv("HF_TOKEN")
    manifest = load_manifest()
    videos = manifest.get("videos", {})
    pending = [v for v in videos.values() if not v.get("preprocessed") and (ROOT / v["wav_path"]).exists()]
    if not pending:
        print("[YT-Preprocess] No pending raw audio files to preprocess.", flush=True)
        return

    from transformers import AutoModel
    print(f"[YT-Preprocess] Loading IndicConformer-600M for {len(pending)} videos...", flush=True)
    model = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True, token=tok)

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    existing_shards = sorted(SHARD_DIR.glob("yt_region_*.parquet"))
    shard_idx = len(existing_shards)
    rows: list[dict] = []
    kept_total = 0
    dropped_total = 0

    for idx, meta in enumerate(pending):
        wav_path = ROOT / meta["wav_path"]
        district = meta["district"]
        chunks = segment_audio(wav_path)
        vid_kept = 0
        for seg in chunks:
            t_wav = torch.from_numpy(seg).unsqueeze(0)
            with torch.no_grad():
                hyp_rnnt = normalize_kannada_text(model(t_wav, "kn", "rnnt"))
                hyp_ctc = normalize_kannada_text(model(t_wav, "kn", "ctc"))
            if len(hyp_rnnt) < 6 or kannada_char_ratio(hyp_rnnt) < 0.75:
                dropped_total += 1
                continue
            sim = SequenceMatcher(None, hyp_rnnt, hyp_ctc).ratio()
            if sim < min_agreement:
                dropped_total += 1
                continue
            rows.append(
                {
                    "source": "youtube_region",
                    "district": district,
                    "text": hyp_rnnt,
                    "duration_sec": float(seg.size) / 16000.0,
                    "wav_bytes": encode_wav_bytes(seg),
                }
            )
            vid_kept += 1
            kept_total += 1
            if len(rows) >= SHARD_SIZE:
                out_p = SHARD_DIR / f"yt_region_{shard_idx:04d}.parquet"
                pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out_p, compression="zstd")
                print(f"[YT-Preprocess] Wrote {out_p.name} ({kept_total} kept, {dropped_total} dropped)", flush=True)
                shard_idx += 1
                rows.clear()

        meta["preprocessed"] = True
        meta["kept_segments"] = vid_kept
        save_manifest(manifest)
        print(f"[YT-Preprocess] [{idx+1}/{len(pending)}] {district} | {meta['video_id']} -> {vid_kept}/{len(chunks)} segments kept", flush=True)

    if rows:
        out_p = SHARD_DIR / f"yt_region_{shard_idx:04d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out_p, compression="zstd")
        print(f"[YT-Preprocess] Wrote {out_p.name}", flush=True)

    print(f"[YT-Preprocess] Complete! Kept={kept_total} segments, Dropped={dropped_total}", flush=True)


def infer_district_from_title(title: str, fallback: str) -> str:
    low = (title or "").lower()
    for name in MISSING_REGION_QUERIES.keys():
        if name.lower() in low or name.lower().replace(" ", "") in low:
            return name
    aliases = {
        "hubli": "Dharwad", "hubballi": "Dharwad", "gulbarga": "Kalaburagi",
        "bijapur": "Vijayapura", "belgaum": "Belagavi", "bellary": "Ballari",
        "shimoga": "Shivamogga", "mysore": "Mysuru", "tumkur": "Tumakuru",
        "mangalore": "Dakshina Kannada", "mangaluru": "Dakshina Kannada",
        "coorg": "Kodagu", "madikeri": "Kodagu", "kundapura": "Kundapura Kannada",
        "havyaka": "Havyaka Kannada", "arebhashe": "Arebhashe Kannada",
        "uttara karnataka": "Uttara Kannada", "north karnataka": "Dharwad",
    }
    for k, v in aliases.items():
        if k in low:
            return v
    return fallback


def download_channel_shorts(channel_urls: list[str], max_shorts: int, min_free_gb: float) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    videos = manifest.setdefault("videos", {})

    for url in channel_urls:
        free_gb = check_disk_free_gb(RAW_DIR)
        if free_gb < min_free_gb:
            print(f"[YT-Shorts] Disk free {free_gb:.2f} GB < {min_free_gb:.2f} GB guard. Stopping.", flush=True)
            break

        handle = url.rstrip("/").split("/")[-2] if url.rstrip("/").endswith("/shorts") else url.rstrip("/").split("/")[-1]
        handle_slug = sanitize_slug(handle.lstrip("@") or "channel")
        out_dir = RAW_DIR / f"creator_{handle_slug}"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[YT-Shorts] === {url} (max={max_shorts}, free={free_gb:.1f} GB) ===", flush=True)

        cmd = [
            "yt-dlp",
            "--ignore-errors",
            "--no-warnings",
            "--playlist-end", str(max_shorts),
            "--extract-audio",
            "--audio-format", "wav",
            "--postprocessor-args", "ffmpeg:-ac 1 -ar 16000 -sample_fmt s16",
            "--download-archive", str(YT_ROOT / "yt_archive.txt"),
            "--print", "after_move:%(id)s\t%(duration)s\t%(title)s",
            "-o", str(out_dir / "%(id)s.%(ext)s"),
            url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        added = 0
        for line in (proc.stdout or "").splitlines():
            parts = line.split("\t", 2)
            if len(parts) == 3:
                vid_id, dur_s, title = parts
                wav_path = out_dir / f"{vid_id}.wav"
                if wav_path.exists():
                    district = infer_district_from_title(title, f"Creator:{handle_slug}")
                    videos[vid_id] = {
                        "video_id": vid_id,
                        "district": district,
                        "duration_sec": float(dur_s) if dur_s.replace(".", "", 1).isdigit() else 0.0,
                        "title": title,
                        "wav_path": str(wav_path.relative_to(ROOT)),
                        "preprocessed": False,
                    }
                    added += 1
        save_manifest(manifest)
        print(f"[YT-Shorts] Downloaded {added} new Shorts from {url}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch YouTube missing-region Kannada audio miner")
    parser.add_argument("--phase", choices=["download", "preprocess", "all"], default="download")
    parser.add_argument("--preset", choices=["all", "missing"], default="all", help="Target all 37 Karnataka dialects or only 14 missing/low")
    parser.add_argument("--districts", default="", help="Comma-separated subset (overrides --preset)")
    parser.add_argument("--channel-shorts", default="", help="Comma-separated YouTube /shorts URLs (e.g. https://www.youtube.com/social creator/shorts)")
    parser.add_argument("--max-shorts", type=int, default=200, help="Max Shorts to download per channel URL")
    parser.add_argument("--videos-per-query", type=int, default=4, help="Max YouTube search results per query")
    parser.add_argument("--max-duration-sec", type=int, default=900, help="Max video length in seconds")
    parser.add_argument("--min-free-gb", type=float, default=10.0, help="Stop downloading if disk free drops below this")
    parser.add_argument("--min-agreement", type=float, default=0.78, help="Min CTC/RNNT agreement ratio for pseudo-labels")
    args = parser.parse_args()

    if args.districts.strip():
        districts = [d.strip() for d in args.districts.split(",") if d.strip()]
    elif args.preset == "missing":
        districts = list(MISSING_REGION_KEYS)
    else:
        districts = list(MISSING_REGION_QUERIES.keys())

    if args.phase in ("download", "all"):
        if args.channel_shorts.strip():
            urls = [u.strip() for u in args.channel_shorts.split(",") if u.strip()]
            download_channel_shorts(urls, args.max_shorts, args.min_free_gb)
        else:
            batch_download(districts, args.videos_per_query, args.max_duration_sec, args.min_free_gb)
    if args.phase in ("preprocess", "all"):
        preprocess_and_pseudo_label(args.min_agreement)


if __name__ == "__main__":
    main()
