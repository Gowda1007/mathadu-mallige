"""Local HTTP Server & UI for testing `kannada-asr-int8` + 32-district Lexicon/AI Suite.

Serves `ml/asr_test_ui.html` on `http://127.0.0.1:8765` with endpoints for:
- Transcribing uploaded/mic WAVs or 827-clip held-out benchmark samples
  across all 4 modes (`unprompted`, `formal`, `casual`, `kanglish`)
- Dialect-aware spellchecking + Alar/KannadaRoots/Halegannada lookup
- Live latency + WER/CER comparison against benchmark reference text
"""

from __future__ import annotations

import argparse
import io
import json
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly
from transformers import WhisperProcessor

from kannada_ai_suite import KannadaAISuite
from kannada_spellcheck import KannadaSpellChecker

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "kaggle_output" / "export" / "kannada-asr-int8"
MANIFEST_PATH = ROOT / "data" / "multi_accent_bench" / "multi_accent_manifest.jsonl"
OPENSLR_BASE = Path(r"C:\Users\Nithyananda\Desktop\mallige tts & asr")
OPENSLR_MANIFEST = OPENSLR_BASE / "manifests" / "openslr79_manifest.jsonl"
UI_PATH = ROOT / "asr_test_ui.html"
LEX_DB = ROOT / "data" / "kannada_32district_lexicon.db"


def edit_distance(a: list[str], b: list[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


class KannadaAsrEngine:
    """Runs quantized INT8 ONNX Whisper encoder+decoder with prompt_tokens.json."""

    def __init__(self, model_dir: Path = MODEL_DIR) -> None:
        self.model_dir = model_dir
        self.processor = WhisperProcessor.from_pretrained(str(model_dir))
        self.prompt_tokens: dict[str, list[int]] = json.loads(
            (model_dir / "prompt_tokens.json").read_text(encoding="utf-8")
        )
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.decoder_start_id = int(cfg.get("decoder_start_token_id", 50258))
        self.eos_id = int(cfg.get("eos_token_id", 50257))
        self.kn_id = int(self.processor.tokenizer.convert_tokens_to_ids("<|kn|>"))
        self.transcribe_id = int(self.processor.tokenizer.convert_tokens_to_ids("<|transcribe|>"))
        self.notimestamps_id = int(self.processor.tokenizer.convert_tokens_to_ids("<|notimestamps|>"))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.enc = ort.InferenceSession(
            str(model_dir / "encoder_model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.dec = ort.InferenceSession(
            str(model_dir / "decoder_model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        past_path = model_dir / "decoder_with_past_model_quantized.onnx"
        self.dec_past = (
            ort.InferenceSession(str(past_path), opts, providers=["CPUExecutionProvider"])
            if past_path.exists()
            else None
        )
        self.dec_out_names = [o.name for o in self.dec.get_outputs()]
        self.dec_past_out_names = [o.name for o in self.dec_past.get_outputs()] if self.dec_past else []

    def decode_wav(self, wav_bytes: bytes, mode: str = "unprompted", max_tokens: int = 256) -> dict:
        t0 = time.perf_counter()
        arr, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000:
            g = int(np.gcd(sr, 16000))
            arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
            sr = 16000
        audio_sec = round(len(arr) / float(sr), 2)

        feats = self.processor.feature_extractor(arr, sampling_rate=16000, return_tensors="np").input_features
        enc_hidden = self.enc.run(None, {"input_features": feats.astype(np.float32)})[0]

        prompt = list(self.prompt_tokens.get(mode, []))
        prefix = [self.decoder_start_id, self.kn_id, self.transcribe_id, self.notimestamps_id]
        tokens = prompt + prefix
        generated: list[int] = []

        if self.dec_past is not None:
            # First pass with full prefix populates encoder & decoder KV-cache
            outs = self.dec.run(
                None,
                {"input_ids": np.array([tokens], dtype=np.int64), "encoder_hidden_states": enc_hidden},
            )
            logits = outs[0]
            kv: dict[str, np.ndarray] = {}
            for name, arr_out in zip(self.dec_out_names[1:], outs[1:]):
                kv[name.replace("present.", "past_key_values.", 1)] = arr_out

            next_id = int(np.argmax(logits[0, -1]))
            while next_id != self.eos_id and len(generated) < max_tokens:
                generated.append(next_id)
                feed = {"input_ids": np.array([[next_id]], dtype=np.int64), **kv}
                p_outs = self.dec_past.run(None, feed)
                logits = p_outs[0]
                for name, arr_out in zip(self.dec_past_out_names[1:], p_outs[1:]):
                    kv[name.replace("present.", "past_key_values.", 1)] = arr_out
                next_id = int(np.argmax(logits[0, -1]))
        else:
            for _ in range(max_tokens):
                inp_ids = np.array([tokens], dtype=np.int64)
                logits = self.dec.run(
                    None,
                    {"input_ids": inp_ids, "encoder_hidden_states": enc_hidden},
                )[0]
                next_id = int(np.argmax(logits[0, -1]))
                if next_id == self.eos_id:
                    break
                tokens.append(next_id)
                generated.append(next_id)

        text = self.processor.tokenizer.decode(generated, skip_special_tokens=True).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"text": text, "latency_ms": latency_ms, "audio_sec": audio_sec}


def load_bench_samples() -> list[dict]:
    out = []
    if MANIFEST_PATH.exists():
        for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            out.append({
                "idx": len(out),
                "district": obj.get("district", ""),
                "source": obj.get("source", "bench"),
                "duration_sec": round(float(obj.get("duration_sec") or 0.0), 2),
                "ref": obj.get("ref", ""),
                "wav_path": obj.get("wav_path", ""),
            })
    if OPENSLR_MANIFEST.exists():
        added = 0
        for line in OPENSLR_MANIFEST.read_text(encoding="utf-8").splitlines():
            if not line.strip() or added >= 100:
                continue
            obj = json.loads(line)
            wp = OPENSLR_BASE / obj.get("audio_path", "")
            if not wp.exists():
                continue
            out.append({
                "idx": len(out),
                "district": obj.get("dialect", "OpenSLR-79"),
                "source": "openslr79",
                "duration_sec": round(float(obj.get("duration_s") or 0.0), 2),
                "ref": obj.get("text", ""),
                "wav_path": str(wp),
            })
            added += 1
    return out


def load_districts() -> list[str]:
    if not LEX_DB.exists():
        return []
    conn = sqlite3.connect(str(LEX_DB))
    rows = [r[0] for r in conn.execute("SELECT DISTINCT district FROM district_vocab ORDER BY district").fetchall()]
    conn.close()
    return rows


ENGINE: KannadaAsrEngine | None = None
SPELLCHECK: KannadaSpellChecker | None = None
SUITE: KannadaAISuite | None = None
BENCH: list[dict] = []
DISTRICTS: list[str] = []


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, code: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html = UI_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/info":
            bench_preview = [b for b in BENCH[:40]] + [b for b in BENCH if b["source"] == "openslr79"][:40]
            self._send_json({
                "model_dir": str(MODEL_DIR),
                "modes": list(ENGINE.prompt_tokens.keys()) if ENGINE else [],
                "districts": DISTRICTS,
                "bench_total": len(BENCH),
                "bench_samples": bench_preview,
            })
            return

        if parsed.path == "/api/bench_audio":
            qs = parse_qs(parsed.query)
            idx = int(qs.get("idx", ["0"])[0])
            if 0 <= idx < len(BENCH):
                wp = Path(BENCH[idx]["wav_path"])
                if wp.exists():
                    data = wp.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self._send_json({"error": "Audio not found"}, 404)
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)

        if parsed.path == "/api/spellcheck":
            req = json.loads(body.decode("utf-8"))
            txt = req.get("text", "")
            dist = req.get("district") or None
            res = SPELLCHECK.check_text(txt, district=dist) if SPELLCHECK else {"corrected": txt, "issues": []}
            rag = SUITE.llm_rag_context(txt, district=dist) if SUITE else ""
            self._send_json({**res, "rag_context": rag})
            return

        if parsed.path == "/api/transcribe":
            qs = parse_qs(parsed.query)
            mode = qs.get("mode", ["unprompted"])[0]
            dist = qs.get("district", [""])[0] or None
            bench_idx_str = qs.get("bench_idx", [""])[0]
            ref_txt = ""

            if bench_idx_str != "":
                idx = int(bench_idx_str)
                if not (0 <= idx < len(BENCH)):
                    self._send_json({"error": "Invalid bench_idx"}, 400)
                    return
                wp = Path(BENCH[idx]["wav_path"])
                wav_bytes = wp.read_bytes()
                ref_txt = BENCH[idx]["ref"]
                if not dist and BENCH[idx]["district"] not in ("Formal-Read", "Unknown", ""):
                    dist = BENCH[idx]["district"]
            else:
                wav_bytes = body

            asr = ENGINE.decode_wav(wav_bytes, mode=mode)
            sc = SPELLCHECK.check_text(asr["text"], district=dist) if SPELLCHECK else {"corrected": asr["text"], "issues": []}
            rag = SUITE.llm_rag_context(sc["corrected"], district=dist) if SUITE else ""

            wer_val = cer_val = None
            if ref_txt:
                ref_w, hyp_w = ref_txt.split(), sc["corrected"].split()
                if ref_w:
                    wer_val = round(edit_distance(ref_w, hyp_w) / len(ref_w), 4)
                ref_c, hyp_c = list(ref_txt), list(sc["corrected"])
                if ref_c:
                    cer_val = round(edit_distance(ref_c, hyp_c) / len(ref_c), 4)

            self._send_json({
                "mode": mode,
                "district": dist or "",
                "raw_asr": asr["text"],
                "corrected": sc["corrected"],
                "issues": sc["issues"],
                "rag_context": rag,
                "latency_ms": asr["latency_ms"],
                "audio_sec": asr["audio_sec"],
                "ref": ref_txt,
                "wer": wer_val,
                "cer": cer_val,
            })
            return

        self._send_json({"error": "Not found"}, 404)


def main() -> None:
    global ENGINE, SPELLCHECK, SUITE, BENCH, DISTRICTS
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    print("Loading INT8 ONNX Kannada ASR + 32-District Lexicon & Suite...", flush=True)
    ENGINE = KannadaAsrEngine()
    SPELLCHECK = KannadaSpellChecker()
    SUITE = KannadaAISuite()
    BENCH = load_bench_samples()
    DISTRICTS = load_districts()
    print(f"Ready on http://{args.host}:{args.port} | bench_clips={len(BENCH)} | districts={len(DISTRICTS)}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
