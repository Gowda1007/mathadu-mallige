"""Create a CPU-first dynamic-int8 CTC bundle from the cached IndicConformer ONNX graphs."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "ai4bharat/indic-conformer-600m-multilingual"
DEFAULT_OUT = ROOT / "ml/data/indic_conformer_ctc_int8"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    import os
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    token = os.environ.get("HF_TOKEN")
    repo = Path(snapshot_download(MODEL_ID, token=token, local_files_only=args.local_files_only))
    assets = repo / "assets"
    required = ("encoder.onnx", "ctc_decoder.onnx", "vocab.json", "language_masks.json", "preprocessor.ts")
    missing = [name for name in required if not (assets / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Cached IndicConformer assets are incomplete: {missing}")

    from onnxruntime.quantization import QuantType, quantize_dynamic

    args.out_dir.mkdir(parents=True, exist_ok=True)
    quantized = []
    for name in ("encoder", "ctc_decoder"):
        source = assets / f"{name}.onnx"
        target = args.out_dir / f"{name}_int8.onnx"
        quantize_dynamic(
            model_input=str(source),
            model_output=str(target),
            per_channel=True,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
            use_external_data_format=True,
        )
        quantized.append(target.name)

    for name in ("vocab.json", "language_masks.json", "preprocessor.ts"):
        shutil.copy2(assets / name, args.out_dir / name)
    shutil.copy2(repo / "config.json", args.out_dir / "config.json")
    import torch

    frontend = torch.jit.load(str(assets / "preprocessor.ts"), map_location="cpu").eval()
    example_audio = torch.zeros(1, 16_000, dtype=torch.float32)
    example_length = torch.tensor([16_000], dtype=torch.int64)
    torch.onnx.export(
        frontend,
        (example_audio, example_length),
        str(args.out_dir / "preprocessor.onnx"),
        input_names=["input_signal", "length"],
        output_names=["audio_signal", "audio_length"],
        dynamic_axes={"input_signal": {1: "samples"}, "length": {0: "batch"},
                      "audio_signal": {2: "frames"}, "audio_length": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    manifest = {
        "base_model": MODEL_ID,
        "decoder_type": "ctc",
        "quantization": "dynamic per-channel int8 weights; float activations",
        "sample_rate": 16000,
        "n_mels": 80,
        "fft_size": 512,
        "hop_length": 160,
        "window_size": 400,
        "window": "hann",
        "center_padding": 256,
        "mel_power": 2,
        "log_offset": 2**-24,
        "normalization": "per-band mean and standard deviation",
        "encoder_input_names": ["audio_signal", "length"],
        "ctc_decoder_input_names": ["encoder_output"],
        "language": "kn",
        "graphs": ["preprocessor.onnx", *quantized],
        "trainable_checkpoint_available": False,
    }
    (args.out_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    import onnxruntime as ort
    for name in quantized:
        session = ort.InferenceSession(str(args.out_dir / name), providers=["CPUExecutionProvider"])
        print(name, "inputs=", [x.name for x in session.get_inputs()], "outputs=", [x.name for x in session.get_outputs()])
    print(f"Wrote int8 CTC bundle: {args.out_dir}")


if __name__ == "__main__":
    main()
