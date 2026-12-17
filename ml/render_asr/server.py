"""Lightweight INT8 ONNX Kannada ASR server for Render deployment."""

from __future__ import annotations

import io
import json
import os
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly
from transformers import WhisperProcessor

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "nithyanandagowda/mathadu-mallige-checkpoints-v2").strip()
HF_SUBDIR = os.environ.get("HF_MODEL_SUBDIR", "export/kannada-asr-int8").strip().strip("/")
ASR_TOKEN = os.environ.get("RENDER_ASR_TOKEN", "").strip()
ASR_SEMAPHORE = threading.Semaphore(2)


def resolve_model_dir() -> Path:
    if (MODEL_DIR / "encoder_model_quantized.onnx").exists():
        return MODEL_DIR
    if HF_SUBDIR and (MODEL_DIR / HF_SUBDIR / "encoder_model_quantized.onnx").exists():
        return MODEL_DIR / HF_SUBDIR
    return MODEL_DIR


def ensure_model_files() -> Path:
    resolved = resolve_model_dir()
    if (resolved / "encoder_model_quantized.onnx").exists():
        return resolved
    if not HF_MODEL_REPO:
        raise RuntimeError("MODEL_DIR missing ONNX files and HF_MODEL_REPO is not set.")
    from huggingface_hub import snapshot_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    patterns = [f"{HF_SUBDIR}/*"] if HF_SUBDIR else None
    snapshot_download(
        repo_id=HF_MODEL_REPO,
        local_dir=str(MODEL_DIR),
        allow_patterns=patterns,
        token=os.environ.get("HF_TOKEN") or None,
    )
    resolved = resolve_model_dir()
    if not (resolved / "encoder_model_quantized.onnx").exists():
        raise RuntimeError(f"ONNX model files not found under {resolved}")
    return resolved


class OnnxKannadaAsr:
    def __init__(self) -> None:
        model_path = ensure_model_files()
        self.processor = WhisperProcessor.from_pretrained(str(model_path))
        prompt_path = model_path / "prompt_tokens.json"
        self.prompt_tokens = (
            json.loads(prompt_path.read_text(encoding="utf-8")) if prompt_path.exists() else {}
        )
        cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        self.decoder_start_id = int(cfg.get("decoder_start_token_id", 50258))
        self.eos_id = int(cfg.get("eos_token_id", 50257))
        self.kn_id = int(self.processor.tokenizer.convert_tokens_to_ids("<|kn|>"))
        self.transcribe_id = int(self.processor.tokenizer.convert_tokens_to_ids("<|transcribe|>"))
        self.notimestamps_id = int(self.processor.tokenizer.convert_tokens_to_ids("<|notimestamps|>"))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
        self.enc = ort.InferenceSession(
            str(model_path / "encoder_model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.dec = ort.InferenceSession(
            str(model_path / "decoder_model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        past = model_path / "decoder_with_past_model_quantized.onnx"
        self.dec_past = (
            ort.InferenceSession(str(past), opts, providers=["CPUExecutionProvider"])
            if past.exists()
            else None
        )
        self.dec_out_names = [o.name for o in self.dec.get_outputs()]
        self.dec_past_out_names = [o.name for o in self.dec_past.get_outputs()] if self.dec_past else []

    def transcribe_wav(self, wav_bytes: bytes, mode: str = "casual", max_tokens: int = 128) -> str:
        arr, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if arr.ndim > 1:
            arr = arr[:, 0]
        if sr != 16000:
            g = int(np.gcd(sr, 16000))
            arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
        if len(arr) < 1600 or float(np.sqrt(np.mean(arr * arr))) < 0.001:
            return ""

        feats = self.processor.feature_extractor(arr, sampling_rate=16000, return_tensors="np").input_features
        enc_hidden = self.enc.run(None, {"input_features": feats.astype(np.float32)})[0]

        prompt = list(self.prompt_tokens.get(mode, []))
        tokens = prompt + [self.decoder_start_id, self.kn_id, self.transcribe_id, self.notimestamps_id]
        generated: list[int] = []

        if self.dec_past is not None:
            outs = self.dec.run(
                None,
                {"input_ids": np.array([tokens], dtype=np.int64), "encoder_hidden_states": enc_hidden},
            )
            logits = outs[0]
            kv = {
                name.replace("present.", "past_key_values.", 1): val
                for name, val in zip(self.dec_out_names[1:], outs[1:])
            }
            next_id = int(np.argmax(logits[0, -1]))
            while next_id != self.eos_id and len(generated) < max_tokens:
                generated.append(next_id)
                p_outs = self.dec_past.run(None, {"input_ids": np.array([[next_id]], dtype=np.int64), **kv})
                logits = p_outs[0]
                for name, val in zip(self.dec_past_out_names[1:], p_outs[1:]):
                    kv[name.replace("present.", "past_key_values.", 1)] = val
                next_id = int(np.argmax(logits[0, -1]))
        else:
            for _ in range(max_tokens):
                logits = self.dec.run(
                    None,
                    {"input_ids": np.array([tokens], dtype=np.int64), "encoder_hidden_states": enc_hidden},
                )[0]
                next_id = int(np.argmax(logits[0, -1]))
                if next_id == self.eos_id:
                    break
                tokens.append(next_id)
                generated.append(next_id)

        return self.processor.tokenizer.decode(generated, skip_special_tokens=True).strip()


ENGINE: OnnxKannadaAsr | None = None


class Handler(BaseHTTPRequestHandler):
    def _json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if urlparse(self.path).path == "/health":
            self._json({"ok": True})
            return
        self._json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/transcribe":
            self._json({"error": "Not found"}, 404)
            return
        if ASR_TOKEN:
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {ASR_TOKEN}":
                self._json({"error": "Unauthorized"}, 401)
                return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 3 * 1024 * 1024:
            self._json({"error": "Invalid audio size"}, 400)
            return
        body = self.rfile.read(length)
        mode = parse_qs(urlparse(self.path).query).get("mode", ["casual"])[0]
        assert ENGINE is not None
        if not ASR_SEMAPHORE.acquire(timeout=15):
            self._json({"error": "Server busy"}, 503)
            return
        try:
            text = ENGINE.transcribe_wav(body, mode=mode)
            self._json({"text": text})
        except Exception as exc:
            self._json({"error": f"Transcription failed: {type(exc).__name__}"}, 400)
        finally:
            ASR_SEMAPHORE.release()


def main() -> None:
    global ENGINE
    ENGINE = OnnxKannadaAsr()
    port = int(os.environ.get("PORT", "10000"))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
