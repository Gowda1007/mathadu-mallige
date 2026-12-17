"""Conservative English-only discovery pass over clean, non-YouTube v3 shards.

Whisper multilingual tiny gates each short audio window. Whisper tiny.en runs only
when the gate is confident that the window is English. Uncertain windows produce
no words, preventing Kannada speech from being rendered as English gibberish.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import onnxruntime  # Windows DLL load order guard before torch/pyarrow.
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ml" / "data"
SHARDS = DATA / "v3_master_balanced"
EVAL_GUARD = DATA / "shards_asr_ready" / "eval_exclusion_hashes.json"
OUT_DIR = DATA / "asr_model_corpus_eval"
LATIN_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
PUNCT = re.compile(r"[^\w\s']", re.UNICODE)


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower()
    return re.sub(r"\s+", " ", PUNCT.sub(" ", text)).strip()


def load_eval_guard() -> tuple[set[str], set[str]]:
    if not EVAL_GUARD.is_file():
        return set(), set()
    guard = json.loads(EVAL_GUARD.read_text(encoding="utf-8"))
    audio = {str(x).lower() for x in guard.get("audio_md5", [])}
    refs = set()
    for x in guard.get("normalized_references", []):
        if isinstance(x, str) and len(x) != 64:
            refs.add(norm(x))
    return audio, refs


def load_audio(raw: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = torchaudio.functional.resample(torch.from_numpy(audio), sr, 16000).numpy()
    return audio


class EnglishGate:
    def __init__(self, device: torch.device, threshold: float):
        self.device = device
        self.threshold = threshold
        self.lid_processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
        self.lid_model = WhisperForConditionalGeneration.from_pretrained(
            "openai/whisper-tiny", torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
        ).eval().to(device)
        self.en_processor = WhisperProcessor.from_pretrained("openai/whisper-tiny.en")
        self.en_model = WhisperForConditionalGeneration.from_pretrained(
            "openai/whisper-tiny.en", torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
        ).eval().to(device)
        self.en_prompt = self.en_processor.get_decoder_prompt_ids(language="english", task="transcribe")
        self.no_speech_id = self.lid_processor.tokenizer.convert_tokens_to_ids("<|nospeech|>")
        self.language_ids = {
            language: self.lid_processor.tokenizer.convert_tokens_to_ids(f"<|{language}|>")
            for language in ("en", "kn")
        }

    @torch.inference_mode()
    def classify(self, audio: np.ndarray) -> tuple[float, float]:
        dtype = next(self.lid_model.parameters()).dtype
        features = self.lid_processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(self.device, dtype=dtype)
        start = torch.full((1, 1), self.lid_model.config.decoder_start_token_id,
                           dtype=torch.long, device=self.device)
        logits = self.lid_model(input_features=features, decoder_input_ids=start).logits[:, -1, :].float()
        probs = torch.softmax(logits, dim=-1)[0]
        return float(probs[self.language_ids["en"]]), float(probs[self.no_speech_id])

    @torch.inference_mode()
    def transcribe_if_english(self, audio: np.ndarray, p_en: float, p_silence: float) -> tuple[str, float]:
        if p_en < self.threshold or p_silence > 0.10:
            return "", float("nan")
        dtype = next(self.en_model.parameters()).dtype
        features = self.en_processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(self.device, dtype=dtype)
        gen = self.en_model.generate(
            features, forced_decoder_ids=self.en_prompt, max_new_tokens=64,
            num_beams=1, do_sample=False, output_scores=True, return_dict_in_generate=True,
        )
        text = self.en_processor.batch_decode(gen.sequences, skip_special_tokens=True)[0].strip()
        words = LATIN_WORD.findall(text)
        if not words or not gen.scores:
            return "", float("nan")
        # The first scores can include forced prompt tokens; only score the
        # generated continuation tokens present in the returned sequence.
        scores = []
        for step, logits in enumerate(gen.scores):
            seq_index = max(0, gen.sequences.shape[1] - len(gen.scores) + step)
            token_id = int(gen.sequences[0, seq_index])
            scores.append(float(torch.log_softmax(logits[0].float(), dim=-1)[token_id]))
        avg_logprob = sum(scores) / max(1, len(scores))
        if avg_logprob < -0.75:
            return "", avg_logprob
        return " ".join(words), avg_logprob


def windows(audio: np.ndarray, size: int = 5 * 16000):
    if len(audio) <= size:
        if len(audio):
            yield 0.0, audio
        return
    for start in range(0, len(audio), size):
        part = audio[start:start + size]
        if len(part) >= 16000:
            yield start / 16000.0, part


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0, help="0 processes all eligible clips")
    p.add_argument("--threshold", type=float, default=0.90, help="Whisper English probability gate")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda:0" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "english_windows.jsonl"
    progress = args.out_dir / "english_progress.json"
    completed_path = args.out_dir / "english_processed_ids.txt"
    seen = set(completed_path.read_text(encoding="utf-8").splitlines()) if completed_path.is_file() else set()
    excluded_audio, excluded_refs = load_eval_guard()
    gate = EnglishGate(device, args.threshold)
    totals = Counter()
    total_audio_sec = 0.0
    started = time.time()
    processed = 0
    if progress.is_file():
        previous = json.loads(progress.read_text(encoding="utf-8"))
        if previous.get("threshold") == args.threshold:
            totals.update(previous.get("totals", {}))
            total_audio_sec = float(previous.get("audio_sec", 0.0))
            processed = int(previous.get("processed_clips_total", 0))
    run_processed = 0
    with output.open("a", encoding="utf-8") as out:
      with completed_path.open("a", encoding="utf-8") as done:
        for shard in sorted(SHARDS.glob("v3_balanced_*.parquet")):
            pf = pq.ParquetFile(shard)
            base = 0
            columns = ["source", "pool_origin", "text", "duration_sec", "audio_md5", "wav_bytes"]
            for batch in pf.iter_batches(columns=columns, batch_size=16):
                rows = batch.to_pydict()
                for j, raw in enumerate(rows["wav_bytes"]):
                    origin, source = rows["pool_origin"][j], rows["source"][j]
                    if origin != "v2_clean" or source == "youtube_region":
                        continue
                    clip_id = f"{shard.name}:{base+j}"
                    if clip_id in seen:
                        continue
                    ref = str(rows["text"][j] or "")
                    if (str(rows["audio_md5"][j] or "").lower() in excluded_audio
                            or norm(ref) in excluded_refs):
                        totals["excluded_eval"] += 1
                        done.write(clip_id + "\n"); done.flush(); seen.add(clip_id)
                        continue
                    audio = load_audio(raw)
                    duration = len(audio) / 16000.0
                    total_audio_sec += duration
                    totals["clips"] += 1
                    totals["audio_sec"] += round(duration, 3)
                    ref_words = {w.lower() for w in LATIN_WORD.findall(ref)}
                    for offset, window in windows(audio):
                        p_en, p_silence = gate.classify(window)
                        totals["windows"] += 1
                        if p_en < args.threshold or p_silence > 0.10:
                            continue
                        totals["english_candidates"] += 1
                        words, avg_lp = gate.transcribe_if_english(window, p_en, p_silence)
                        if not words:
                            totals["rejected_english_outputs"] += 1
                            continue
                        found = [w.lower() for w in LATIN_WORD.findall(words)]
                        hit = sum(w in ref_words for w in found)
                        totals["accepted_windows"] += 1
                        totals["accepted_words"] += len(found)
                        totals["reference_word_hits"] += hit
                        out.write(json.dumps({"id": clip_id, "source": source, "start_sec": round(offset, 3),
                                              "p_english": round(p_en, 4), "avg_logprob": round(avg_lp, 4),
                                              "words": words, "reference_english_word_hits": hit}, ensure_ascii=False) + "\n")
                    out.flush()
                    processed += 1
                    run_processed += 1
                    done.write(clip_id + "\n"); done.flush(); seen.add(clip_id)
                    if run_processed % 250 == 0:
                        state = {"processed_clips_total": processed, "processed_clips_this_run": run_processed,
                                 "totals": dict(totals), "audio_sec": round(total_audio_sec, 3),
                                 "elapsed_sec": round(time.time() - started, 1), "device": str(device),
                                 "threshold": args.threshold, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                        progress.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
                        print(f"[{processed}] clips={totals['clips']} accepted_English_windows={totals['accepted_windows']} "
                              f"elapsed={state['elapsed_sec']}s", flush=True)
                    if args.limit and run_processed >= args.limit:
                        break
                base += batch.num_rows
                if args.limit and run_processed >= args.limit:
                    break
            if args.limit and run_processed >= args.limit:
                break
    state = {"processed_clips_total": processed, "processed_clips_this_run": run_processed,
             "totals": dict(totals), "audio_sec": round(total_audio_sec, 3),
             "elapsed_sec": round(time.time() - started, 1), "audio_hours": round(total_audio_sec / 3600, 3),
             "device": str(device), "threshold": args.threshold, "complete": not bool(args.limit),
             "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    progress.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY", json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
