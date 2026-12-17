"""Benchmark the SPRINGLab Kannada streaming Zipformer on a JSONL ASR manifest.

Uses the model's exported TorchScript submodules and the Icefall greedy RNN-T
decode path. Input manifest rows must contain wav_path and ref fields.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime  # Keep Windows DLL load order stable before torch/torchaudio.
import soundfile as sf
import torch
import torchaudio


def normalize(text: str) -> str:
    import unicodedata
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[.,!?;:\"'`~@#$%^&*()_+=\[\]{}<>/\\|।॥\-–—]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def greedy_search(decoder, joiner, enc, decoder_out, hyp, device):
    context = int(decoder.context_size)
    blank = int(decoder.blank_id)
    if decoder_out is None:
        hyp = [blank] * context
        y = torch.tensor(hyp, dtype=torch.int32, device=device).unsqueeze(0)
        decoder_out = decoder(y, torch.tensor([False], device=device)).squeeze(1)
    for t in range(enc.shape[0]):
        logits = joiner(enc[t:t + 1], decoder_out).squeeze(0)
        token = int(logits.argmax(dim=0).item())
        if token != blank:
            hyp.append(token)
            y = torch.tensor(hyp[-context:], dtype=torch.int32, device=device).unsqueeze(0)
            decoder_out = decoder(y, torch.tensor([False], device=device)).squeeze(1)
    return hyp, decoder_out


class Zipformer:
    def __init__(self, model_path: Path, tokens_path: Path, device: torch.device):
        self.device = device
        self.model = torch.jit.load(str(model_path), map_location="cpu").eval().to(device)
        self.encoder = self.model.encoder
        self.decoder = self.model.decoder
        self.joiner = self.model.joiner
        self.symbols = {}
        for line in tokens_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) == 2:
                self.symbols[int(fields[1])] = fields[0]
        self.chunk_frames = int(self.encoder.chunk_size) * 2
        self.window_frames = self.chunk_frames + int(self.encoder.pad_length)

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray) -> str:
        wave = torch.from_numpy(np.asarray(audio, dtype=np.float32).copy())
        if wave.ndim > 1:
            wave = wave.mean(dim=-1)
        if wave.numel() < 400:
            return ""
        wave = torch.cat((wave, torch.zeros(int(0.3 * 16000), dtype=torch.float32)))
        feats = torchaudio.compliance.kaldi.fbank(
            wave.unsqueeze(0), num_mel_bins=80, sample_frequency=16000,
            frame_length=25.0, frame_shift=10.0, dither=0.0,
            low_freq=20.0, high_freq=-400.0, snip_edges=False,
            window_type="povey", use_energy=False,
        )
        states = self.encoder.get_init_states(device=self.device)
        hyp, decoder_out = None, None
        start = 0
        while start < feats.shape[0]:
            frames = feats[start:start + self.window_frames]
            valid = frames.shape[0]
            if valid < self.window_frames:
                frames = torch.nn.functional.pad(frames, (0, 0, 0, self.window_frames - valid))
            frames = frames.unsqueeze(0).to(self.device)
            lengths = torch.tensor([self.window_frames], dtype=torch.int32, device=self.device)
            enc, out_lens, states = self.encoder(features=frames, feature_lengths=lengths, states=states)
            n = min(int(out_lens[0]), enc.shape[1])
            hyp, decoder_out = greedy_search(self.decoder, self.joiner, enc[0, :n], decoder_out, hyp, self.device)
            start += self.chunk_frames
        if hyp is None:
            return ""
        return "".join(self.symbols.get(i, "") for i in hyp[int(self.decoder.context_size):]).replace("▁", " ").strip()


def load_rows(path: Path, limit: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit > 0:
        rows = rows[:limit]
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("ml/data/multi_accent_bench/multi_accent_manifest.jsonl"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch._C._jit_set_profiling_executor(False)
    torch._C._jit_set_profiling_mode(False)
    torch._C._set_graph_executor_optimize(False)
    device = torch.device("cuda:0" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    rows = load_rows(args.manifest, args.limit)
    model = Zipformer(args.model, args.tokens, device)
    start = time.time()
    char_err = char_len = word_err = word_len = 0
    outputs = []
    for i, row in enumerate(rows):
        wave, sr = sf.read(row["wav_path"], dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != 16000:
            wave = torchaudio.functional.resample(torch.from_numpy(wave), sr, 16000).numpy()
        ref = normalize(row.get("ref", row.get("transcription", "")))
        hyp = normalize(model.transcribe(wave))
        ce = edit_distance(list(ref), list(hyp))
        we = edit_distance(ref.split(), hyp.split())
        char_err += ce; char_len += max(1, len(ref)); word_err += we; word_len += max(1, len(ref.split()))
        outputs.append({"idx": i, "split": row.get("split", "unknown"), "district": row.get("district", ""),
                        "ref": ref, "hyp": hyp, "cer": ce / max(1, len(ref)), "wer": we / max(1, len(ref.split()))})
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(f"[{i+1}/{len(rows)}] CER={char_err/char_len:.4f} WER={word_err/word_len:.4f} elapsed={time.time()-start:.1f}s", flush=True)
    summary = {"n": len(rows), "cer": char_err / max(1, char_len), "wer": word_err / max(1, word_len),
               "elapsed_sec": time.time() - start, "device": str(device)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "samples": outputs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
