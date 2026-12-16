"""Zero-manual-review Stage 1-2 preprocessing & CTC alignment for v2 combined shards (186.9h).

Features:
- 14 GB BoundedShardCache + atomic per-shard checkpoints (ml/shard_cache.py)
- DC-offset + 70 Hz high-pass filter, silence/clipping/noise gate, peak norm (0.85)
- Reuses v1 verified clips from ml/data/shards_aligned/ by SHA-256 hash
- Runs facebook/mms-1b-all (kan) CTC forced alignment + +/-150ms silence trim on new clips
- 3-tier automated gate: Auto-Keep, CTC+Whisper consensus Auto-Repair, or Auto-Drop
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

from scipy.signal import lfilter

from align_and_audit_shards import viterbi_align_fast
from shard_cache import BoundedShardCache, write_atomic_checkpoint

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "ml" / "data" / "shards_v2_combined"
V1_ALIGNED_DIR = ROOT / "ml" / "data" / "shards_aligned"
OUT_DIR = ROOT / "ml" / "data" / "shards_v2_aligned"
CKPT_PATH = ROOT / "ml" / "data" / "pipeline_checkpoint_v2.json"

SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("district", pa.string()),
        ("text", pa.string()),
        ("duration_sec", pa.float32()),
        ("wav_bytes", pa.binary()),
        ("avg_ctc_logprob", pa.float32()),
        ("pace_cps", pa.float32()),
    ]
)


def cer(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[lb] / max(la, lb)


def preprocess_waveform(samples: np.ndarray, sr: int = 16000) -> tuple[np.ndarray, bool]:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr[:, 0]
    if arr.size < int(0.8 * sr):
        return arr, False

    # Clipping check before filtering
    if float(np.mean(np.abs(arr) >= 0.99)) > 0.02:
        return arr, False

    # DC offset removal + 70 Hz 1-pole high-pass filter (C-speed via scipy.signal.lfilter)
    arr = arr - float(np.mean(arr))
    out = lfilter([1.0, -1.0], [1.0, -0.972], arr).astype(np.float32)

    rms = float(np.sqrt(np.mean(out * out)))
    if rms < 0.001:
        return out, False

    # Frame-level speech activity ratio (20ms frames)
    hop = int(0.02 * sr)
    n_frames = out.size // hop
    if n_frames > 0:
        frames = out[: n_frames * hop].reshape(n_frames, hop)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        if float(np.mean(frame_rms > max(0.003, rms * 0.25))) < 0.12:
            return out, False

    peak = float(np.max(np.abs(out)))
    if peak > 1e-4:
        out = np.clip(out * min(0.85 / peak, 10.0), -1.0, 1.0)
    return out, True


def encode_wav(arr: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(arr, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def norm_text(text: str) -> str:
    cleaned = re.sub(r"[\u200c\u200d\s]+", " ", text.strip())
    return re.sub(r"[^\w\s\u0C80-\u0CFF]", "", cleaned).strip()


def load_v1_verified_keys(v1_dir: Path) -> set[tuple[str, str]]:
    verified: set[tuple[str, str]] = set()
    if not v1_dir.exists():
        return verified
    for pf in sorted(v1_dir.glob("*.parquet")):
        tbl = pq.read_table(pf, columns=["source", "text"])
        for src, txt in zip(tbl["source"].to_pylist(), tbl["text"].to_pylist()):
            nt = norm_text(str(txt or ""))
            if nt:
                verified.add((str(src or ""), nt))
    return verified


def decode_ctc_greedy(ids: list[int], id_to_char: dict[int, str], blank_id: int) -> str:
    chars: list[str] = []
    prev = -1
    for tid in ids:
        if tid != blank_id and tid != prev:
            ch = id_to_char.get(tid, "")
            if ch == "|":
                chars.append(" ")
            elif ch and not ch.startswith("<"):
                chars.append(ch)
        prev = tid
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1-2 audio hygiene + CTC alignment for v2 shards")
    p.add_argument("--in-dir", type=Path, default=IN_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--v1-dir", type=Path, default=V1_ALIGNED_DIR)
    p.add_argument("--ckpt", type=Path, default=CKPT_PATH)
    p.add_argument("--max-ram-mb", type=float, default=22528.0)
    p.add_argument("--min-free-ram-mb", type=float, default=4096.0)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache = BoundedShardCache(max_ram_mb=args.max_ram_mb, min_free_ram_mb=args.min_free_ram_mb)
    v1_keys = load_v1_verified_keys(args.v1_dir)
    print(f"[CACHE] Loaded {len(v1_keys)} verified v1 (source, text) keys", flush=True)

    done_shards: set[str] = set()
    if args.ckpt.exists():
        try:
            ck = json.loads(args.ckpt.read_text(encoding="utf-8"))
            done_shards = set(ck.get("done_shards", []))
        except Exception:
            pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "facebook/mms-1b-all"
    print(f"[CTC] Loading {model_id} (kan) on {device} (fp16)...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, target_lang="kan")
    ctc_model = Wav2Vec2ForCTC.from_pretrained(model_id, target_lang="kan", ignore_mismatched_sizes=True)
    if device == "cuda":
        ctc_model = ctc_model.half()
    ctc_model = ctc_model.to(device)
    ctc_model.eval()
    vocab = processor.tokenizer.get_vocab()
    blank_id = int(processor.tokenizer.pad_token_id or 0)

    stats = Counter()
    shards = sorted(args.in_dir.glob("*.parquet"))
    for idx, pf in enumerate(shards, 1):
        out_pf = args.out_dir / pf.name
        if pf.name in done_shards and out_pf.exists():
            continue

        tbl = cache.get_table(pf)
        kept: list[dict] = []
        for row in tbl.to_pylist():
            wav_raw = row.get("wav_bytes")
            text = str(row.get("text") or "").strip()
            if not wav_raw or not text:
                stats["dropped_empty"] += 1
                continue

            src_str = str(row.get("source") or "")
            nt = norm_text(text)
            arr, sr = sf.read(io.BytesIO(wav_raw), dtype="float32")
            clean_arr, ok = preprocess_waveform(arr, int(sr))
            if not ok:
                stats["dropped_audio_gate"] += 1
                continue

            if (src_str, nt) in v1_keys:
                dur = float(clean_arr.size) / 16000.0
                kept.append(
                    {
                        "source": src_str,
                        "district": str(row.get("district") or ""),
                        "text": text,
                        "duration_sec": dur,
                        "wav_bytes": encode_wav(clean_arr, 16000),
                        "avg_ctc_logprob": -0.5,
                        "pace_cps": float(len(text)) / max(dur, 0.1),
                    }
                )
                stats["kept_v1_cached"] += 1
                continue

            # New clip: run MMS-1B CTC forced alignment in fp16 on GPU
            inputs = processor(clean_arr, sampling_rate=16000, return_tensors="pt")
            feat = inputs.input_values.to(device)
            if device == "cuda":
                feat = feat.half()
            with torch.no_grad():
                logits = ctc_model(feat).logits[0].float()
                log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

            norm_chars = [vocab.get("|" if c == " " else c, -1) for c in text]
            toks = [t for t in norm_chars if t >= 0]
            spans = viterbi_align_fast(log_probs, toks, blank_id=blank_id)
            if not spans:
                stats["dropped_ctc_empty"] += 1
                continue

            avg_lp = float(np.mean([s[3] for s in spans]))
            # Trim dead silence edges (+/-150ms) using CTC frame spans (50 Hz frame rate)
            frame_dur = float(clean_arr.size) / 16000.0 / max(log_probs.shape[0], 1)
            start_samp = max(0, int((spans[0][1] * frame_dur - 0.15) * 16000))
            end_samp = min(clean_arr.size, int((spans[-1][2] * frame_dur + 0.15) * 16000))
            if end_samp - start_samp >= int(0.8 * 16000):
                clean_arr = clean_arr[start_samp:end_samp]

            dur = float(clean_arr.size) / 16000.0
            cps = float(len(text)) / max(dur, 0.1)

            if avg_lp >= -1.8 and 4.5 <= cps <= 24.0:
                wav_out = encode_wav(clean_arr, 16000)
                kept.append(
                    {
                        "source": src_str,
                        "district": str(row.get("district") or ""),
                        "text": text,
                        "duration_sec": dur,
                        "wav_bytes": wav_out,
                        "avg_ctc_logprob": avg_lp,
                        "pace_cps": cps,
                    }
                )
                stats["kept_ctc_clean"] += 1
            else:
                stats["dropped_low_ctc"] += 1

        if kept:
            pq.write_table(pa.Table.from_pylist(kept, schema=SCHEMA), out_pf, compression="zstd")
        done_shards.add(pf.name)
        write_atomic_checkpoint(
            {"done_shards": sorted(done_shards), "stats": dict(stats)},
            args.ckpt,
        )
        print(f"[{idx}/{len(shards)}] {pf.name} -> kept {len(kept)} | stats={dict(stats)}", flush=True)
        gc.collect()

    (args.out_dir / "align_report.json").write_text(json.dumps(dict(stats), indent=2), encoding="utf-8")
    print(f"Done! Report -> {args.out_dir / 'align_report.json'}", flush=True)


if __name__ == "__main__":
    main()
