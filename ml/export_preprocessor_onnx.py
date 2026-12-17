"""Export ONNX-compatible preprocessor.onnx matching NeMo AudioToMelSpectrogramPreprocessor."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "ml/data/indic_conformer_ctc_int8"
TS_PATH = BUNDLE / "preprocessor.ts"


class OnnxMelPreprocessor(nn.Module):
    def __init__(self, fb: torch.Tensor, window: torch.Tensor, n_fft: int = 512, win_len: int = 400, hop: int = 160):
        super().__init__()
        self.hop = hop
        self.pad = n_fft // 2  # 256
        # Build DFT basis matrices [n_fft//2 + 1, 1, n_fft] windowed by padded hann window
        w_pad = torch.zeros(n_fft, dtype=torch.float32)
        off = (n_fft - win_len) // 2
        w_pad[off : off + win_len] = window.float()
        n = torch.arange(n_fft, dtype=torch.float32)
        k = torch.arange(n_fft // 2 + 1, dtype=torch.float32).unsqueeze(1)
        angles = 2.0 * np.pi * k * n.unsqueeze(0) / float(n_fft)
        cos_k = (torch.cos(angles) * w_pad.unsqueeze(0)).unsqueeze(1)  # [257, 1, 512]
        sin_k = (-torch.sin(angles) * w_pad.unsqueeze(0)).unsqueeze(1)
        self.register_buffer("cos_kernel", cos_k)
        self.register_buffer("sin_kernel", sin_k)
        self.register_buffer("fb", fb.squeeze(0).float())  # [80, 257]

    def forward(self, input_signal: torch.Tensor, length: torch.Tensor):
        # Pre-emphasis 0.97 (matching NeMo default)
        x = input_signal
        x_pre = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], dim=1)
        x_pad = F.pad(x_pre.unsqueeze(1), (self.pad, self.pad), mode="constant", value=0.0)
        re = F.conv1d(x_pad, self.cos_kernel, stride=self.hop)
        im = F.conv1d(x_pad, self.sin_kernel, stride=self.hop)
        power = re * re + im * im
        mel = torch.matmul(self.fb, power)
        log_mel = torch.log(mel + (2.0 ** -24))

        out_len = torch.div(length, self.hop, rounding_mode="floor") + 1
        # Mask out padded tail frames, then per-band mean/std norm
        t_idx = torch.arange(log_mel.shape[2], device=log_mel.device).unsqueeze(0)
        valid = (t_idx < out_len.unsqueeze(1)).unsqueeze(1).float()
        denom = valid.sum(dim=2, keepdim=True).clamp(min=1.0)
        mean = (log_mel * valid).sum(dim=2, keepdim=True) / denom
        var = (((log_mel - mean) * valid) ** 2).sum(dim=2, keepdim=True) / (denom - 1.0).clamp(min=1.0)
        std = torch.sqrt(var) + 1e-5
        normed = ((log_mel - mean) / std) * valid
        return normed, out_len


def main() -> None:
    import librosa
    ts = torch.jit.load(str(TS_PATH), map_location="cpu").eval()
    fb_np = librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, fmin=0.0, fmax=8000.0, htk=False, norm="slaney")
    fb = torch.from_numpy(fb_np).unsqueeze(0).float()
    win = torch.hann_window(400, periodic=False).float()
    mod = OnnxMelPreprocessor(fb, win).eval()

    wav = torch.randn(1, 24000, dtype=torch.float32)
    ln = torch.tensor([24000], dtype=torch.int64)
    with torch.no_grad():
        ref_sig, ref_len = ts(input_signal=wav, length=ln)
        got_sig, got_len = mod(wav, ln)
        diff = (ref_sig - got_sig).abs().mean().item()
        print(f"[Preprocessor] ref={tuple(ref_sig.shape)} got={tuple(got_sig.shape)} mean_abs_diff={diff:.4f}")

    out_onnx = BUNDLE / "preprocessor.onnx"
    torch.onnx.export(
        mod,
        (wav, ln),
        str(out_onnx),
        input_names=["input_signal", "length"],
        output_names=["audio_signal", "audio_length"],
        dynamic_axes={
            "input_signal": {0: "batch", 1: "samples"},
            "length": {0: "batch"},
            "audio_signal": {0: "batch", 2: "frames"},
            "audio_length": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    o1, o2 = sess.run(None, {"input_signal": wav.numpy(), "length": ln.numpy()})
    print(f"[Preprocessor] Exported & verified ORT output shape={o1.shape} len={o2}")

    arpa_src = ROOT / "ml/data/kenlm_v3/kannada_v3_5gram.arpa"
    if arpa_src.is_file():
        shutil.copy2(arpa_src, BUNDLE / "kannada_5gram.arpa")
        print(f"[Bundle] Copied {arpa_src.name} -> {BUNDLE / 'kannada_5gram.arpa'}")


if __name__ == "__main__":
    main()
