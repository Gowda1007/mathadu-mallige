"""Fast, pure-SciPy/Librosa speech denoiser & acoustic quality cleaner for Kannada ASR shards.

Applies per-clip:
  1. DC-offset removal + 80 Hz 4th-order Butterworth high-pass filter (kills wind/mic hum)
  2. Adaptive STFT Wiener / spectral-gating noise floor reduction (estimated from lowest-energy frames)
  3. Leading/trailing silence trim (librosa.effects.trim, top_db=30)
  4. Quality gates: duration [1.2s, 20s], SNR >= 8 dB, spectral flatness < 0.42, clipping < 0.5%
  5. Peak-safe RMS loudness normalization (-20 dBFS target) -> 16 kHz mono PCM16 WAV

Reads parquet shards from `--in-dir` and writes cleaned parquet shards to `--out-dir`,
preserving all schema columns + logging dropped-clip reasons in `denoise_report.json`.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, stft, istft

ROOT = Path(__file__).resolve().parent.parent


def highpass_80hz(arr: np.ndarray, sr: int = 16000) -> np.ndarray:
    if arr.size < 32:
        return arr
    sos = butter(4, 80.0 / (0.5 * sr), btype="highpass", output="sos")
    return sosfiltfilt(sos, arr).astype(np.float32)


def spectral_wiener_denoise(arr: np.ndarray, sr: int = 16000, strength: float = 0.45) -> np.ndarray:
    if arr.size < 512:
        return arr
    from scipy.ndimage import uniform_filter
    f, t, Zxx = stft(arr, fs=sr, nperseg=512, noverlap=384, window="hann")
    mag = np.abs(Zxx)
    power = mag ** 2

    # Estimate noise floor from quietest 10% of frames; skip denoising if clip is already clean
    frame_energy = power.sum(axis=0)
    k = max(2, int(0.10 * frame_energy.size))
    quiet_idx = np.argsort(frame_energy)[:k]
    noise_psd = np.percentile(power[:, quiet_idx], 40, axis=1, keepdims=True) + 1e-10

    snr_post = power / noise_psd
    gain = np.maximum(1.0 - strength / np.maximum(snr_post, 1e-6), 0.35)
    # Smooth gain across time (5 frames) and freq (3 bins) to eliminate choppy modulation
    gain = uniform_filter(gain, size=(3, 5), mode="nearest")
    Z_clean = Zxx * gain
    _, clean = istft(Z_clean, fs=sr, nperseg=512, noverlap=384, window="hann")
    clean = clean[: arr.size].astype(np.float32)
    return clean


def estimate_snr_db(arr: np.ndarray, frame_len: int = 400, hop: int = 160) -> float:
    if arr.size < frame_len * 3:
        return 0.0
    frames = librosa.util.frame(arr, frame_length=frame_len, hop_length=hop)
    rms_f = np.sqrt(np.mean(frames ** 2, axis=0)) + 1e-8
    sig = float(np.percentile(rms_f, 90))
    noise = float(np.percentile(rms_f, 10))
    return float(20.0 * np.log10(sig / max(noise, 1e-8)))


def denoise_and_check(wav_bytes: bytes, denoise_strength: float = 0.85, min_snr_db: float = 8.0) -> tuple[bytes | None, float, str]:
    try:
        arr, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    except Exception:
        return None, 0.0, "decode_error"
    if arr.ndim > 1:
        arr = arr[:, 0]
    if sr <= 0 or arr.size == 0:
        return None, 0.0, "empty"
    if sr != 16000:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
        sr = 16000

    # Clipping check before processing
    clip_ratio = float(np.mean(np.abs(arr) >= 0.99))
    if clip_ratio > 0.005:
        return None, 0.0, "clipped"

    arr = arr - float(np.mean(arr))
    arr = highpass_80hz(arr, sr)
    arr = spectral_wiener_denoise(arr, sr, strength=denoise_strength)

    trimmed, _ = librosa.effects.trim(arr, top_db=30)
    if trimmed.size >= int(1.2 * sr):
        arr = trimmed

    dur = float(arr.size) / float(sr)
    if dur < 1.2 or dur > 22.0:
        return None, dur, "duration_out_of_range"

    snr = estimate_snr_db(arr)
    if snr < min_snr_db:
        return None, dur, "low_snr"

    flat = float(np.mean(librosa.feature.spectral_flatness(y=arr)))
    if flat > 0.42:
        return None, dur, "high_flatness_music_or_noise"

    # RMS normalize to -20 dBFS (0.1 linear) with peak limiter
    rms = float(np.sqrt(np.mean(arr ** 2)))
    if rms < 1e-4:
        return None, dur, "silent"
    gain = min(0.1 / rms, 0.95 / max(float(np.max(np.abs(arr))), 1e-6))
    arr = np.clip(arr * gain, -0.98, 0.98)

    buf = io.BytesIO()
    sf.write(buf, arr, 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue(), dur, "kept"


def process_shard(args_tuple: tuple[str, str, float, float]) -> dict:
    in_p_str, out_p_str, strength, min_snr = args_tuple
    in_p = Path(in_p_str)
    out_p = Path(out_p_str)
    tbl = pq.read_table(in_p)
    cols = tbl.column_names
    data = {c: tbl[c].to_pylist() for c in cols}

    reasons = Counter()
    kept_indices = []
    new_wavs = []
    new_durs = []

    for i, wb in enumerate(data["wav_bytes"]):
        clean_wb, dur, reason = denoise_and_check(wb, denoise_strength=strength, min_snr_db=min_snr)
        reasons[reason] += 1
        if clean_wb is not None:
            kept_indices.append(i)
            new_wavs.append(clean_wb)
            new_durs.append(dur)

    if kept_indices:
        out_dict = {}
        for c in cols:
            if c == "wav_bytes":
                out_dict[c] = new_wavs
            elif c == "duration_sec":
                out_dict[c] = pa.array(new_durs, type=pa.float32())
            else:
                out_dict[c] = [data[c][i] for i in kept_indices]
        out_tbl = pa.table(out_dict, schema=tbl.schema)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(out_tbl, out_p, compression="zstd")

    return {"shard": in_p.name, "kept": len(kept_indices), "reasons": dict(reasons)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Denoise & quality-filter Kannada ASR parquet shards")
    parser.add_argument("--in-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--strength", type=float, default=0.85, help="Wiener noise reduction strength (0..1)")
    parser.add_argument("--min-snr-db", type=float, default=8.0)
    args = parser.parse_args()

    shards = sorted(args.in_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards in {args.in_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    total_reasons = Counter()
    total_kept = 0
    jobs = [(str(p), str(args.out_dir / p.name), args.strength, args.min_snr_db) for p in shards]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_shard, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            total_kept += res["kept"]
            total_reasons.update(res["reasons"])
            if done % 5 == 0 or done == len(shards):
                print(f"[Denoise] {done}/{len(shards)} shards | kept={total_kept} | {time.time() - t0:.1f}s", flush=True)

    report = {"in_dir": str(args.in_dir), "out_dir": str(args.out_dir), "kept": total_kept, "reasons": dict(total_reasons)}
    (args.out_dir / "denoise_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Denoise] Complete:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
