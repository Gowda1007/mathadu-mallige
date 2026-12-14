"""Expressive Kannada TTS (`ai4bharat/indic-parler-tts`) & privacy/speaker-leakage check (Stage 3).

Key design principles:
- Base weights: `ai4bharat/indic-parler-tts` (prompt-conditioned Indian TTS supporting Kannada
  emotions & demographic/prosody descriptions without reference-audio voice cloning).
- Style conditioning: uses English descriptive captions (`gender`, `pitch`, `pace`, `emotion`,
  and regional cadence tags) + Kannada text.
- Evaluation: never rely solely on Stage 1 ASR as a circular critic; pair clean-anchor ASR WER
  with human listening checks and speaker-verification leakage checks.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def ensure_deps() -> None:
    try:
        __import__("parler_tts")
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/huggingface/parler-tts.git"])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Expressive Kannada Indic-Parler-TTS & Privacy Check")
    p.add_argument("--base-model", default="ai4bharat/indic-parler-tts")
    p.add_argument("--manifest", default="./data/kannada_tts_manifest.jsonl")
    p.add_argument("--output-dir", default="./export/kannada-tts")
    p.add_argument(
        "--style-prompt",
        default="A female speaker delivers an expressive, warm speech with a moderate pace and clear pronunciation. The recording is very clear audio.",
    )
    p.add_argument("--sample-text", default="ನಮಸ್ಕಾರ, ಮಾತಾಡು ಮಲ್ಲಿಗೆಗೆ ಸ್ವಾಗತ.")
    args, _ = p.parse_known_args()
    return args


def evaluate_speaker_leakage(reference_wavs: list[Path], synthesized_wavs: list[Path]) -> dict[str, float]:
    """Computes mean spectral cosine similarity as a lightweight leakage sanity check.

    For full privacy auditing, replace with a pretrained speaker-verification embedding model
    (e.g. ECAPA-TDNN) and report EER alongside clean-anchor intelligibility checks.
    """
    import numpy as np
    import soundfile as sf

    def feat(path: Path) -> np.ndarray:
        arr, _ = sf.read(path)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        spec = np.abs(np.fft.rfft(arr[:16000])) + 1e-6
        return np.log(spec[:128])

    sims = []
    for r, s in zip(reference_wavs, synthesized_wavs):
        vr, vs = feat(r), feat(s)
        denom = (np.linalg.norm(vr) * np.linalg.norm(vs)) + 1e-8
        sims.append(float(np.dot(vr, vs) / denom))
    return {"mean_spectral_cosine": sum(sims) / len(sims) if sims else 0.0}


def main() -> None:
    ensure_deps()
    args = parse_args()
    import soundfile as sf
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    hf_token = os.getenv("HF_TOKEN") or None
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Indic-Parler-TTS base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token)
    model = ParlerTTSForConditionalGeneration.from_pretrained(args.base_model, token=hf_token)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    desc_ids = tokenizer(args.style_prompt, return_tensors="pt").input_ids.to(device)
    text_ids = tokenizer(args.sample_text, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        waveform = model.generate(input_ids=desc_ids, prompt_input_ids=text_ids).cpu().numpy().squeeze()

    sample_out = out_dir / "sample_kannada.wav"
    sf.write(sample_out, waveform, model.config.sampling_rate)
    (out_dir / "tts_config.json").write_text(
        json.dumps(
            {
                "base_model": args.base_model,
                "sampling_rate": model.config.sampling_rate,
                "emotions": ["Neutral", "Happy", "Sad", "Anger", "Fear", "Disgust", "Narration", "News", "Command", "Conversation"],
                "manifest_expected": args.manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Synthesized baseline Kannada sample -> {sample_out}")


if __name__ == "__main__":
    main()
