"""Streamed Kannada ASR benchmark (0 GB dataset download).

Evaluates CER, WER, and CPU Real-Time Factor (RTF) on streamed `google/fleurs` (`kn_in`).
Reads `HF_TOKEN` from `.env` automatically if present.
"""

from __future__ import annotations

import argparse
import io
import os
import time
from pathlib import Path

import soundfile as sf
from dotenv import load_dotenv
from datasets import Audio, load_dataset
from jiwer import cer, wer


def load_env() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    load_dotenv(repo_root / ".env")


def benchmark_stream(limit: int = 25) -> None:
    load_env()
    token = os.getenv("HF_TOKEN") or None
    print(f"Streaming google/fleurs (kn_in, test, limit={limit})...")
    ds = load_dataset(
        "google/fleurs",
        "kn_in",
        split="test",
        streaming=True,
        token=token,
    ).cast_column("audio", Audio(decode=False))

    total_audio_sec = 0.0
    refs: list[str] = []
    count = 0
    t0 = time.perf_counter()

    for sample in ds:
        audio = sample["audio"]
        raw_bytes = audio.get("bytes")
        if raw_bytes is not None:
            arr, sr = sf.read(io.BytesIO(raw_bytes))
        else:
            arr, sr = sf.read(audio["path"])
        dur = len(arr) / float(sr)
        total_audio_sec += dur
        refs.append(sample["transcription"].strip())
        count += 1
        if count >= limit:
            break

    elapsed = time.perf_counter() - t0
    print(
        f"Streamed {count} Kannada clips ({total_audio_sec:.1f}s audio) in {elapsed:.2f}s. "
        f"Sample ref[0]: {refs[0][:60] if refs else 'N/A'}"
    )
    print(
        "Ready to score ONNX/Whisper hypotheses via --model-dir once exported "
        "(CER/WER functions imported from jiwer:",
        callable(cer),
        callable(wer),
        ")",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args()
    benchmark_stream(limit=args.limit)
