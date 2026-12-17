"""Export the verified final Mallige LoRA checkpoint without retraining."""

from __future__ import annotations

import gc
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path


REPO_ID = "nithyanandagowda/mathadu-mallige-checkpoints"
BASE_MODEL = "vasista22/whisper-kannada-small"
CHECKPOINT_STEP = 3500
TRANSFORMERS_VERSION = "4.57.6"


def ensure_export_stack() -> None:
    try:
        torchao_version = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError:
        torchao_version = ""
    if torchao_version:
        from packaging.version import Version

        if Version(torchao_version) < Version("0.16.0"):
            print(
                f"Removing incompatible optional torchao {torchao_version} before export setup",
                flush=True,
            )
            subprocess.check_call(
                [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"]
            )

    missing = []
    for module, package in (
        ("peft", "peft"),
        ("optimum", "optimum[onnxruntime]"),
        ("onnxruntime", "optimum[onnxruntime]"),
        ("onnx", "optimum[onnxruntime]"),
    ):
        if importlib.util.find_spec(module) is None:
            missing.append(package)

    try:
        transformers_version = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        transformers_version = ""

    install = []
    if transformers_version != TRANSFORMERS_VERSION:
        install.append(f"transformers=={TRANSFORMERS_VERSION}")
    # Kaggle's base image has diffusers 0.42, which requires Hub 1.32+
    # while Transformers 4.57 requires Hub <1.0. Pin a compatible diffusers.
    install.append("diffusers==0.35.2")
    install.extend(dict.fromkeys(missing))
    if install:
        print("Installing export dependencies:", install, flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", *install]
        )


def get_hf_tokens() -> tuple[str, str]:
    read_token = os.environ.get("HF_TOKEN")
    write_token = os.environ.get("HF_TOKEN_II")
    if not read_token or not write_token:
        from kaggle_secrets import UserSecretsClient

        client = UserSecretsClient()
        for name in ("HF_TOKEN", "HF_TOKEN_II"):
            if name == "HF_TOKEN" and not read_token:
                read_token = client.get_secret(name)
            elif name == "HF_TOKEN_II" and not write_token:
                write_token = client.get_secret(name)
    if not read_token or not write_token:
        raise RuntimeError("Both HF_TOKEN (read) and HF_TOKEN_II (write) must be enabled for this notebook.")
    read_token = read_token.strip()
    write_token = write_token.strip()
    os.environ["HF_TOKEN"] = read_token
    os.environ["HF_TOKEN_II"] = write_token
    return read_token, write_token


def write_prompt_tokens(processor, *folders: Path) -> None:
    prompts = {
        mode: [
            int(token_id)
            for token_id in processor.get_prompt_ids(mode, return_tensors="np").tolist()
        ]
        for mode in ("formal", "casual", "kanglish")
    }
    prompts["unprompted"] = []
    for folder in folders:
        with (folder / "prompt_tokens.json").open("w", encoding="utf-8") as file:
            json.dump(prompts, file, ensure_ascii=False, indent=2)


def main() -> None:
    ensure_export_stack()

    from huggingface_hub import HfApi, snapshot_download
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    read_token, write_token = get_hf_tokens()
    read_api = HfApi(token=read_token)
    write_api = HfApi(token=write_token)
    write_api.create_repo(REPO_ID, repo_type="model", private=True, exist_ok=True)
    remote_files = read_api.list_repo_files(REPO_ID, repo_type="model")
    checkpoint_prefix = f"checkpoint-{CHECKPOINT_STEP}/"
    required = {
        checkpoint_prefix + "adapter_config.json",
        checkpoint_prefix + "adapter_model.safetensors",
        checkpoint_prefix + "trainer_state.json",
    }
    missing = sorted(required.difference(remote_files))
    if missing:
        raise RuntimeError(f"The final HF checkpoint is incomplete: {missing}")

    work = Path("/kaggle/working")
    checkpoint_root = work / "mallige_hf_checkpoint_3500"
    downloaded_root = Path(
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="model",
            allow_patterns=[f"checkpoint-{CHECKPOINT_STEP}/*"],
            local_dir=str(checkpoint_root),
            token=read_token,
            force_download=True,
        )
    )
    checkpoint = downloaded_root / f"checkpoint-{CHECKPOINT_STEP}"
    with (checkpoint / "trainer_state.json").open(encoding="utf-8") as file:
        state = json.load(file)
    global_step = int(state.get("global_step", -1))
    if global_step != CHECKPOINT_STEP:
        raise RuntimeError(
            f"Expected checkpoint {CHECKPOINT_STEP}, got {global_step}; stopping without training."
        )
    print(f"Verified exact final checkpoint: step {global_step}.", flush=True)

    processor = WhisperProcessor.from_pretrained(
        BASE_MODEL,
        language="Kannada",
        task="transcribe",
        token=read_token,
    )
    base = WhisperForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        token=read_token,
        dtype="float32",
        low_cpu_mem_usage=True,
    )
    adapted = PeftModel.from_pretrained(base, str(checkpoint), is_trainable=False)
    merged = adapted.merge_and_unload()
    merged.eval()
    merged.generation_config.language = "kannada"
    merged.generation_config.task = "transcribe"
    merged.generation_config.forced_decoder_ids = None

    export_root = work / "export" / "recovered-step3500"
    merged_dir = export_root / "hf_merged"
    onnx_dir = export_root / "kannada-asr-onnx"
    int8_dir = export_root / "kannada-asr-int8"
    for folder in (merged_dir, onnx_dir, int8_dir):
        folder.mkdir(parents=True, exist_ok=True)

    merged.save_pretrained(merged_dir, safe_serialization=True)
    processor.save_pretrained(merged_dir)
    write_prompt_tokens(processor, merged_dir, int8_dir)
    print(f"Saved merged model: {merged_dir}", flush=True)

    del adapted, base, merged
    gc.collect()

    ort_model = ORTModelForSpeechSeq2Seq.from_pretrained(str(merged_dir), export=True)
    ort_model.save_pretrained(onnx_dir)
    processor.save_pretrained(onnx_dir)
    onnx_files = sorted(onnx_dir.glob("*.onnx"))
    if not onnx_files:
        raise RuntimeError("ONNX export produced no graphs.")

    quant_config = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
    for onnx_file in onnx_files:
        quantizer = ORTQuantizer.from_pretrained(str(onnx_dir), file_name=onnx_file.name)
        quantizer.quantize(save_dir=str(int8_dir), quantization_config=quant_config)
    processor.save_pretrained(int8_dir)
    write_prompt_tokens(processor, int8_dir)

    quantized_graphs = [path.name.lower() for path in int8_dir.glob("*.onnx")]
    has_encoder = any("encoder_model" in name for name in quantized_graphs)
    has_decoder = any(
        "decoder_model" in name and "with_past" not in name
        for name in quantized_graphs
    )
    if not has_encoder or not has_decoder or not (int8_dir / "tokenizer.json").is_file():
        raise RuntimeError(f"Incomplete int8 export. Files: {sorted(p.name for p in int8_dir.iterdir())}")

    write_api.upload_folder(
        folder_path=str(merged_dir),
        path_in_repo="export/kannada-asr-merged",
        repo_id=REPO_ID,
        repo_type="model",
    )
    write_api.upload_folder(
        folder_path=str(int8_dir),
        path_in_repo="export/kannada-asr-int8",
        repo_id=REPO_ID,
        repo_type="model",
    )

    uploaded = read_api.list_repo_files(REPO_ID, repo_type="model")
    final_graphs = [
        name for name in uploaded
        if name.startswith("export/kannada-asr-int8/") and name.lower().endswith(".onnx")
    ]
    if not final_graphs:
        raise RuntimeError("ONNX files were generated but are not yet visible in the HF repo.")

    print("Export complete; verified uploaded int8 graphs:", flush=True)
    for name in final_graphs:
        print(name, flush=True)


if __name__ == "__main__":
    main()
