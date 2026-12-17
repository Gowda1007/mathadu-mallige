"""4-Stage Neural Audio Cleaning Pipeline for YouTube / Shorts Kannada Dialect Audio.

Pipeline per raw video WAV:
  1. HTDemucs (`--two-stems=vocals`) -> strips background music / DJ / BGM
  2. DeepFilterNet3 (`df.enhance` at 48 kHz) -> removes room echo, reverb, and mic noise
  3. Silero VAD (`min_silence_duration_ms=700, speech_pad_ms=200`) -> smooth sentence slicing
  4. IndicConformer-600M (`CTC + RNNT` agreement) -> clean Kannada pseudo-labels

Saves Before/After comparison WAVs to `ml/data/youtube_regions/neural_samples/`
and clean Parquet shards to `ml/data/youtube_regions/shards_neural/`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import librosa
import numpy as np
import onnxruntime  # noqa: F401 - must precede torch/pyarrow on Windows
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
YT_ROOT = ROOT / "ml" / "data" / "youtube_regions"
MANIFEST_PATH = YT_ROOT / "mining_manifest.json"
SAMPLES_DIR = YT_ROOT / "neural_samples"
SHARDS_OUT = YT_ROOT / "shards_neural"

SCHEMA = pa.schema(
    [
        ("video_id", pa.string()),
        ("source", pa.string()),
        ("district", pa.string()),
        ("text", pa.string()),
        ("duration_sec", pa.float32()),
        ("start_sec", pa.float32()),
        ("end_sec", pa.float32()),
        ("agreement", pa.float32()),
        ("ctc_text", pa.string()),
        ("rnnt_text", pa.string()),
        ("review_status", pa.string()),
        ("sample_weight", pa.float32()),
        ("audio_md5", pa.string()),
        ("raw_wav_bytes", pa.binary()),
        ("wav_bytes", pa.binary()),
    ]
)


def normalize_text(t: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t or "")).strip()


def kannada_ratio(t: str) -> float:
    chars = [c for c in t if not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if "\u0C80" <= c <= "\u0CFF") / len(chars)


def strip_bgm_demucs(wav_path: Path, tmp_dir: Path) -> Path:
    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems=vocals",
        "-n", "htdemucs",
        "-d", "cuda" if torch.cuda.is_available() else "cpu",
        "-o", str(tmp_dir),
        str(wav_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    vocals = tmp_dir / "htdemucs" / wav_path.stem / "vocals.wav"
    if not vocals.exists():
        raise FileNotFoundError(f"Demucs vocals missing: {vocals}")
    return vocals


def denoise_deepfilternet(vocals_path: Path, df_model, df_state) -> np.ndarray:
    from df.enhance import enhance
    audio, sr = sf.read(vocals_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 48000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=48000)

    # Process in 60s chunks to avoid cuDNN GRU sequence-length limits on long videos
    chunk_len = 48000 * 60
    out_parts = []
    with torch.no_grad():
        for off in range(0, audio.size, chunk_len):
            sub = np.ascontiguousarray(audio[off : off + chunk_len])
            t_in = torch.from_numpy(sub).unsqueeze(0).contiguous()
            t_out = enhance(df_model, df_state, t_in)
            out_parts.append(t_out.squeeze(0).cpu().numpy())
    out_48k = np.concatenate(out_parts) if out_parts else audio
    out_16k = librosa.resample(out_48k, orig_sr=48000, target_sr=16000).astype(np.float32)
    return out_16k


def rms_normalize(arr: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    rms = float(np.sqrt(np.mean(arr ** 2)))
    if rms < 1e-5:
        return arr
    gain = min(target_rms / rms, 0.95 / max(float(np.max(np.abs(arr))), 1e-6))
    return np.clip(arr * gain, -0.98, 0.98).astype(np.float32)


def run_clean_stage(videos: list[dict], work_dir: Path) -> list[dict]:
    from df.enhance import init_df
    from silero_vad import load_silero_vad, get_speech_timestamps

    print(f"[NeuralClean] Stage 1-3: Loading DeepFilterNet3 + Silero VAD for {len(videos)} videos...", flush=True)
    df_model, df_state, _ = init_df()
    vad_model = load_silero_vad()

    work_dir.mkdir(parents=True, exist_ok=True)
    fade = int(0.020 * 16000)
    candidates = []

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        for idx, meta in enumerate(videos):
            wav_path = ROOT / meta["wav_path"]
            district = meta["district"]
            vid_id = meta["video_id"]
            print(f"[NeuralClean] [{idx+1}/{len(videos)}] {district} | {vid_id} -> Demucs + DeepFilterNet + SileroVAD...", flush=True)

            raw_audio, raw_sr = sf.read(wav_path, dtype="float32")
            if raw_audio.ndim > 1:
                raw_audio = raw_audio.mean(axis=1)
            if raw_sr != 16000:
                raw_audio = librosa.resample(raw_audio, orig_sr=raw_sr, target_sr=16000)

            vocals_path = strip_bgm_demucs(wav_path, tmp_dir)
            clean_audio = denoise_deepfilternet(vocals_path, df_model, df_state)

            timestamps = get_speech_timestamps(
                torch.from_numpy(clean_audio),
                vad_model,
                sampling_rate=16000,
                min_speech_duration_ms=1200,
                min_silence_duration_ms=700,
                speech_pad_ms=200,
                max_speech_duration_s=16.0,
            )

            vid_segs = 0
            for seg_i, ts in enumerate(timestamps):
                s, e = int(ts["start"]), int(ts["end"])
                seg_clean = rms_normalize(clean_audio[s:e].copy())
                seg_raw = rms_normalize(raw_audio[s:e].copy())
                if seg_clean.size < int(1.4 * 16000):
                    continue
                if seg_clean.size > 2 * fade:
                    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    seg_clean[:fade] *= ramp
                    seg_clean[-fade:] *= ramp[::-1]

                raw_p = work_dir / f"{vid_id}_{seg_i:02d}_before.wav"
                cln_p = work_dir / f"{vid_id}_{seg_i:02d}_after.wav"
                sf.write(raw_p, seg_raw, 16000, format="WAV", subtype="PCM_16")
                sf.write(cln_p, seg_clean, 16000, format="WAV", subtype="PCM_16")
                candidates.append(
                    {
                        "video_id": vid_id,
                        "district": district,
                        "start_sec": round(s / 16000.0, 2),
                        "end_sec": round(e / 16000.0, 2),
                        "duration_sec": round(float(seg_clean.size) / 16000.0, 2),
                        "before_wav": str(raw_p),
                        "after_wav": str(cln_p),
                    }
                )
                vid_segs += 1
            print(f"[NeuralClean]   -> {vid_segs} VAD segments extracted", flush=True)

    return candidates


def run_label_stage(work_dir: Path, min_agreement: float) -> None:
    load_dotenv(ROOT / ".env")
    tok = os.getenv("HF_TOKEN")
    cand_path = work_dir / "candidates.json"
    candidates = json.loads(cand_path.read_text(encoding="utf-8"))
    if not candidates:
        print("[NeuralClean] No candidates to label.", flush=True)
        return

    from transformers import AutoModel
    print(f"[NeuralClean] Stage 4: Loading IndicConformer-600M for {len(candidates)} segments...", flush=True)
    asr_model = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True, token=tok)
    asr_model.eval()

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    SHARDS_OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    sample_index = SAMPLES_DIR / "samples_index.json"
    sample_cards = json.loads(sample_index.read_text(encoding="utf-8")).get("samples", []) if sample_index.is_file() else []
    sample_keys = {(x.get("video_id"), x.get("start_sec")) for x in sample_cards}

    for c in candidates:
        cln_p = Path(c["after_wav"])
        raw_p = Path(c["before_wav"])
        seg_clean, _ = sf.read(cln_p, dtype="float32")
        t_wav = torch.from_numpy(seg_clean).unsqueeze(0)
        with torch.no_grad():
            hyp_rnnt = normalize_text(asr_model(t_wav, "kn", "rnnt"))
            hyp_ctc = normalize_text(asr_model(t_wav, "kn", "ctc"))
        sim = SequenceMatcher(None, hyp_rnnt, hyp_ctc).ratio()
        usable_text = len(hyp_rnnt) >= 2 and kannada_ratio(hyp_rnnt) >= 0.40
        review_status = "accepted" if usable_text and sim >= max(min_agreement, 0.85) else "low_agreement"
        raw_bytes, clean_bytes = raw_p.read_bytes(), cln_p.read_bytes()

        rows.append(
            {
                "video_id": c["video_id"],
                "source": "youtube_neural",
                "district": c["district"],
                "text": hyp_rnnt,
                "duration_sec": float(c["duration_sec"]),
                "start_sec": float(c["start_sec"]),
                "end_sec": float(c["end_sec"]),
                "agreement": float(sim),
                "ctc_text": hyp_ctc,
                "rnnt_text": hyp_rnnt,
                "review_status": review_status,
                "sample_weight": 1.0 if review_status == "accepted" else 0.0,
                "audio_md5": hashlib.md5(clean_bytes).hexdigest(),
                "raw_wav_bytes": raw_bytes,
                "wav_bytes": clean_bytes,
            }
        )
        if len(sample_cards) < 30 and review_status == "accepted" and (c["video_id"], c["start_sec"]) not in sample_keys:
            dst_raw = SAMPLES_DIR / raw_p.name
            dst_cln = SAMPLES_DIR / cln_p.name
            dst_raw.write_bytes(raw_p.read_bytes())
            dst_cln.write_bytes(cln_p.read_bytes())
            sample_cards.append(
                {
                    "video_id": c["video_id"],
                    "district": c["district"],
                    "duration_sec": c["duration_sec"],
                    "agreement": round(sim, 3),
                    "start_sec": c["start_sec"],
                    "end_sec": c["end_sec"],
                    "text": hyp_rnnt,
                    "before_wav": f"neural_samples/{raw_p.name}",
                    "after_wav": f"neural_samples/{cln_p.name}",
                }
            )
            sample_keys.add((c["video_id"], c["start_sec"]))

    if rows:
        out_p = SHARDS_OUT / "yt_neural_0000.parquet"
        prior = []
        if out_p.is_file():
            for old in pq.read_table(out_p).to_pylist():
                prior.append({field.name: old.get(field.name) for field in SCHEMA})
        existing_ids = {(r.get("video_id"), r.get("start_sec"), r.get("end_sec")) for r in prior}
        new_rows = [r for r in rows if (r["video_id"], r["start_sec"], r["end_sec"]) not in existing_ids]
        pq.write_table(pa.Table.from_pylist(prior + new_rows, schema=SCHEMA), out_p, compression="zstd")
        print(f"[NeuralClean] Appended {len(new_rows)} segments (total {len(prior)+len(new_rows)}) -> {out_p}", flush=True)

    (SAMPLES_DIR / "samples_index.json").write_text(
        json.dumps({"samples": sample_cards}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[NeuralClean] Saved {len(sample_cards)} Before/After samples -> {SAMPLES_DIR / 'samples_index.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-videos", type=int, default=6, help="Number of diverse videos to process (0 = all)")
    parser.add_argument("--min-agreement", type=float, default=0.75)
    parser.add_argument("--stage", choices=["all", "clean", "label"], default="all")
    parser.add_argument("--force", action="store_true", help="Reprocess videos already present in neural output shards")
    args = parser.parse_args()

    work_dir = YT_ROOT / "_neural_tmp"
    if args.stage in ("all", "clean"):
        if not MANIFEST_PATH.exists():
            raise FileNotFoundError(f"Missing {MANIFEST_PATH}")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        videos = [v for v in manifest.get("videos", {}).values() if (ROOT / v["wav_path"]).exists()]

        processed_path = YT_ROOT / "neural_processed_videos.json"
        processed_ids = set()
        if processed_path.is_file() and not args.force:
            processed_ids.update(json.loads(processed_path.read_text(encoding="utf-8")).get("video_ids", []))
        if not args.force and SHARDS_OUT.exists():
            for shard in SHARDS_OUT.glob("yt_neural_*.parquet"):
                parquet = pq.ParquetFile(shard)
                if "video_id" in parquet.schema.names:
                    for batch in parquet.iter_batches(columns=["video_id"], batch_size=4096):
                        processed_ids.update(x for x in batch.column(0).to_pylist() if x)
        selected_ids = {v["video_id"] for v in videos}
        if not args.force:
            videos = [v for v in videos if v["video_id"] not in processed_ids]
        if not videos:
            print("[NeuralClean] No unprocessed videos remain.", flush=True)
            return
        print(f"[NeuralClean] {len(videos)} unprocessed videos selected ({len(selected_ids & processed_ids)} already done).", flush=True)

        if args.max_videos > 0 and len(videos) > args.max_videos:
            seen_d = set()
            picked = []
            for v in videos:
                if v["district"] not in seen_d:
                    picked.append(v)
                    seen_d.add(v["district"])
                if len(picked) >= args.max_videos:
                    break
            for v in videos:
                if len(picked) >= args.max_videos:
                    break
                if v not in picked:
                    picked.append(v)
            videos = picked

        candidates = run_clean_stage(videos, work_dir)
        (work_dir / "candidates.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.stage == "all":
            subprocess.run([sys.executable, __file__, "--stage", "label", "--min-agreement", str(args.min_agreement)], check=True)
            processed_path = YT_ROOT / "neural_processed_videos.json"
            prior = set(json.loads(processed_path.read_text(encoding="utf-8")).get("video_ids", [])) if processed_path.is_file() else set()
            prior.update(v["video_id"] for v in videos)
            processed_path.write_text(json.dumps({"video_ids": sorted(prior)}, indent=2) + "\n", encoding="utf-8")
    elif args.stage == "label":
        run_label_stage(work_dir, args.min_agreement)


if __name__ == "__main__":
    main()
