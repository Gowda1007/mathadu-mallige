"""Multi-dataset, 2x-T4 DDP Kannada ASR trainer & int8 ONNX exporter.

Reads packed 16 kHz Parquet shards from `--shards-dir` (e.g. Kaggle Private Dataset
`/kaggle/input/mathadu-mallige-kannada-shards`) when available, with automatic fallback
to Hugging Face streaming. Strictly excludes all 827 held-out benchmark `ref` texts
from `--exclude-manifest` so evaluation stays 100% unseen.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_KAGGLE_SECONDS = 10 * 3600 + 30 * 60
TRANSFORMERS_TRAINER_VERSION = "4.57.6"


def ensure_deps() -> None:
    if os.environ.get("MALLIGE_DEPS_READY") == "1":
        return

    from importlib.util import find_spec

    needed = [
        "peft",
        "jiwer",
        "soundfile",
        "optimum",
        "optimum.onnxruntime",
        "onnxruntime",
        "pyarrow",
        "transformers",
        "datasets",
        "accelerate",
    ]
    missing = []
    for pkg in needed:
        try:
            available = find_spec(pkg) is not None
        except (ImportError, ValueError):
            available = False
        if not available:
            missing.append(pkg)
    if missing:
        print("Installing missing packages:", missing, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "diffusers"], check=False)
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "peft",
                "jiwer",
                "soundfile",
                "pyarrow",
                "optimum[onnxruntime]",
                "optimum-onnx[onnxruntime]",
                f"transformers=={TRANSFORMERS_TRAINER_VERSION}",
                "datasets",
                "accelerate",
            ]
        )

    # Recent Kaggle images and optional package installs can leave Transformers
    # files from different releases in the same site-packages directory. In
    # particular, Trainer imports is_tf_available from transformers.utils. Pin
    # and verify the full trainer import before launching GPUs or loading data.
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed_transformers = version("transformers")
    except PackageNotFoundError:
        installed_transformers = None

    def trainer_import_probe() -> subprocess.CompletedProcess[str]:
        probe = (
            "import numpy, pyarrow, soundfile, torch; "
            "import torch.distributed; "
            "from datasets import Audio, load_dataset; "
            "from huggingface_hub import HfApi, snapshot_download; "
            "from jiwer import cer, wer; "
            "from peft import LoraConfig, get_peft_model; "
            "from optimum.onnxruntime import ORTModelForSpeechSeq2Seq, ORTQuantizer; "
            "from optimum.onnxruntime.configuration import AutoQuantizationConfig; "
            "from torch.utils.data import IterableDataset; "
            "from transformers.utils import is_tf_available; "
            "from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, "
            "TrainerCallback, WhisperForConditionalGeneration, WhisperProcessor"
        )
        return subprocess.run(
            [sys.executable, "-c", probe],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    probe_result = None
    if installed_transformers == TRANSFORMERS_TRAINER_VERSION:
        probe_result = trainer_import_probe()

    if probe_result is None or probe_result.returncode != 0:
        print(
            f"Repairing Transformers to {TRANSFORMERS_TRAINER_VERSION} before trainer imports",
            flush=True,
        )
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--force-reinstall",
                "--no-deps",
                f"transformers=={TRANSFORMERS_TRAINER_VERSION}",
            ]
        )
        probe_result = trainer_import_probe()

    if probe_result.returncode != 0:
        details = (probe_result.stdout or "").strip().splitlines()
        details = "\n".join(details[-12:])
        raise RuntimeError(
            "Transformers trainer import preflight failed after reinstalling "
            f"{TRANSFORMERS_TRAINER_VERSION}. Check the final import lines:\n{details}"
        )

    # Kaggle Draft Sessions can retain modules imported by an earlier run even
    # after pip repairs their files on disk. Drop those cached modules so the
    # trainer imports the verified package set in this process.
    package_prefixes = (
        "transformers",
        "peft",
        "accelerate",
        "datasets",
        "optimum",
        "huggingface_hub",
        "tokenizers",
    )
    stale_modules = [
        name
        for name in sys.modules
        if any(name == prefix or name.startswith(prefix + ".") for prefix in package_prefixes)
    ]
    for name in stale_modules:
        sys.modules.pop(name, None)

    # Kaggle's current image may include an old optional torchao package. PEFT
    # raises during get_peft_model when torchao is present below 0.16.1, even
    # though this LoRA training path does not use torchao.
    try:
        from importlib.metadata import PackageNotFoundError, version

        torchao_version = version("torchao")
    except PackageNotFoundError:
        torchao_version = None
    if torchao_version:
        version_parts = []
        for part in torchao_version.split("."):
            digits = ""
            for char in part:
                if not char.isdigit():
                    break
                digits += char
            if not digits:
                break
            version_parts.append(int(digits))
        version_parts = (version_parts + [0, 0, 0])[:3]
        if tuple(version_parts) <= (0, 16, 0):
            print(
                f"Removing incompatible optional torchao {torchao_version} before PEFT setup",
                flush=True,
            )
            subprocess.check_call(
                [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"]
            )

    os.environ["MALLIGE_DEPS_READY"] = "1"


def resolve_hf_token() -> str | None:
    # Prefer the newly rotated token if both the old and new Kaggle secret
    # labels are present. Keep HF_TOKEN as a backwards-compatible fallback.
    for name in ("HF_TOKEN_II", "HF_TOKEN"):
        token = os.getenv(name)
        if token:
            os.environ["HF_TOKEN"] = token.strip()
            return token.strip()
    try:
        from kaggle_secrets import UserSecretsClient

        secrets = UserSecretsClient()
        for name in ("HF_TOKEN_II", "HF_TOKEN"):
            try:
                secret = secrets.get_secret(name)
            except Exception:
                continue
            if secret:
                os.environ["HF_TOKEN"] = secret.strip()
                return secret.strip()
    except Exception:
        pass
    return None


def validate_hf_checkpoint_access(token: str, repo_id: str) -> None:
    """Verify checkpoint repo creation and write access before launching GPUs."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, private=True, exist_ok=True)
    probe = f".kaggle-write-check-{os.getpid()}"
    api.upload_file(
        path_or_fileobj=io.BytesIO(b"temporary checkpoint write access check\n"),
        path_in_repo=probe,
        repo_id=repo_id,
        repo_type="model",
    )
    api.delete_file(path_in_repo=probe, repo_id=repo_id, repo_type="model")


def _trainer_script_path() -> Path | None:
    """Find or materialize this source file when Kaggle runs a notebook cell."""
    candidates: list[Path] = []

    for value in (
        globals().get("__file__"),
        sys._getframe().f_code.co_filename,
        sys.argv[0] if sys.argv else None,
    ):
        if not value or str(value).startswith("<"):
            continue
        try:
            candidates.append(Path(value).expanduser())
        except (TypeError, ValueError, OSError):
            continue

    candidates.extend(
        [
            Path.cwd() / "kaggle_train_kannada_asr.py",
            Path("/kaggle/src/kaggle_train_kannada_asr.py"),
            Path("/kaggle/working/kaggle_train_kannada_asr.py"),
        ]
    )
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates.extend(kaggle_input.glob("*/kaggle_train_kannada_asr.py"))

    seen: set[str] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            key = str(resolved)
            if key in seen or not resolved.is_file() or resolved.suffix.lower() != ".py":
                continue
            seen.add(key)
            source = resolved.read_text(encoding="utf-8", errors="ignore")
            if "def maybe_relaunch_ddp" in source and "def main()" in source:
                return resolved
        except (OSError, RuntimeError, ValueError):
            continue

    # Kaggle often executes the uploaded trainer as an IPython cell, where
    # __file__ is absent. Recover this cell from IPython history so torchrun
    # can start one independent process per GPU.
    try:
        shell = get_ipython()  # noqa: F821 - available in notebook kernels
        history = shell.user_ns.get("In", [])
        for cell in reversed(history):
            if not isinstance(cell, str):
                continue
            if "def maybe_relaunch_ddp" not in cell or "def main()" not in cell:
                continue
            target = Path.cwd() / "kaggle_train_kannada_asr.py"
            target.write_text(cell, encoding="utf-8")
            return target
    except (NameError, AttributeError, OSError, RuntimeError, ValueError):
        pass
    return None


def checkpoint_step(path: Path) -> int:
    """Return a numeric Trainer step so checkpoint-1000 sorts after checkpoint-750."""
    try:
        return int(path.name.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return -1


def maybe_relaunch_ddp() -> None:
    if os.environ.get("LOCAL_RANK") is not None or os.environ.get("MALLIGE_NO_DDP") == "1":
        return
    import torch

    n_gpus = torch.cuda.device_count()
    if n_gpus > 1:
        trainer_path = _trainer_script_path()
        if trainer_path is None:
            raise RuntimeError(
                "Two GPUs are visible, but Kaggle could not recover the trainer source "
                "for torchrun. Refusing the high-memory single-process fallback. "
                "Run the complete trainer in one notebook code cell."
            )
        print(
            f"Detected {n_gpus} GPUs -> launching torchrun DDP across all {n_gpus} GPUs...",
            flush=True,
        )
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={n_gpus}",
            str(trainer_path),
            *sys.argv[1:],
        ]
        env = os.environ.copy()
        env["MALLIGE_NO_DDP"] = "1"
        raise SystemExit(subprocess.call(cmd, env=env))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-dataset Kannada ASR 2xT4 DDP Trainer")
    p.add_argument("--base-model", default="vasista22/whisper-kannada-small")
    p.add_argument("--shards-dir", default="/kaggle/input/mathadu-mallige-kannada-shards-v2")
    p.add_argument("--hf-dataset-repo", default="nithyanandagowda/mathadu-mallige-kannada-shards-v2")
    p.add_argument("--exclude-manifest", default="")
    p.add_argument("--hf-checkpoint-repo", default="nithyanandagowda/mathadu-mallige-checkpoints-v2")
    p.add_argument("--output-dir", default="./checkpoints/kannada-asr-v2")
    p.add_argument("--export-dir", default="./export-v2")
    p.add_argument("--max-steps", type=int, default=4500)
    # Keep the original effective global batch (8 * 2 * 2 = 32) while reducing
    # activation memory on each 16 GiB T4 (2 * 8 * 2 = 32).
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--prompt-ratio", type=float, default=0.0, help="Fraction of clips with style prompts (0.0 = 100% unprompted)")
    p.add_argument("--smoke-test", action="store_true")
    args, _ = p.parse_known_args()
    return args


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = []
        for feature in features:
            ids = list(feature["labels"])
            # Trainer shifts labels right and prepends decoder_start_token_id.
            # Remove Whisper's existing start token only for unprompted examples;
            # prompted examples begin with <|startofprev|> and keep their full target.
            if (
                int(feature.get("prompt_len", 0)) == 0
                and ids
                and ids[0] == self.decoder_start_token_id
            ):
                ids = ids[1:]
            label_features.append({"input_ids": ids})
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # Mask optional Whisper style prompt prefix from loss so model never emits style words
        if "prompt_len" in features[0]:
            for idx_b, f in enumerate(features):
                plen = int(f.get("prompt_len", 0))
                if plen > 0:
                    labels[idx_b, :plen] = -100

        batch["labels"] = labels
        return batch


def main() -> None:
    start_wall = time.monotonic()
    ensure_deps()
    hf_token = resolve_hf_token()
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is missing. Add a Hugging Face write token as a Kaggle secret "
            "named HF_TOKEN and enable it for this notebook before training."
        )
    args = parse_args()
    if os.environ.get("LOCAL_RANK") is None:
        from huggingface_hub import HfApi as _PreflightHfApi

        _pf_api = _PreflightHfApi(token=hf_token)
        if args.hf_dataset_repo:
            _pf_api.list_repo_files(args.hf_dataset_repo, repo_type="dataset")
            print(f"[HF SYNC] Dataset repo read access verified: {args.hf_dataset_repo}", flush=True)
        try:
            _pf_api.create_repo(args.hf_checkpoint_repo, repo_type="model", private=True, exist_ok=True)
            validate_hf_checkpoint_access(hf_token, args.hf_checkpoint_repo)
            print("[HF SYNC] Checkpoint repo write access verified.", flush=True)
        except Exception as exc:
            raise RuntimeError(
                "Hugging Face checkpoint repo write access failed. Create or select a "
                "write token, save it as HF_TOKEN or HF_TOKEN_II in Kaggle Secrets, and enable it "
                f"for this notebook. Details: {type(exc).__name__}: {exc}"
            ) from exc
    maybe_relaunch_ddp()
    if args.smoke_test:
        args.max_steps = 10

    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    import torch.distributed as dist
    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from jiwer import cer, wer
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import IterableDataset
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        TrainerCallback,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized() and torch.cuda.is_available():
        dist.init_process_group("nccl")
    is_main = local_rank == 0
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hf_api = HfApi(token=hf_token)
    if is_main and args.hf_checkpoint_repo:
        try:
            snapshot_download(
                repo_id=args.hf_checkpoint_repo,
                local_dir=str(out_dir),
                allow_patterns=["checkpoint-*/*"],
                token=hf_token,
            )
            print(f"[HF SYNC] Synced checkpoints from {args.hf_checkpoint_repo}", flush=True)
        except Exception as exc:
            print(f"[HF SYNC] Resume download skipped ({type(exc).__name__}): {exc}", flush=True)
    if world_size > 1 and dist.is_initialized():
        dist.barrier()

    processor = WhisperProcessor.from_pretrained(
        args.base_model, language="Kannada", task="transcribe", token=hf_token
    )
    model = WhisperForConditionalGeneration.from_pretrained(args.base_model, token=hf_token)
    model.generation_config.language = "kannada"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        lora_dropout=0.05,
    )
    model = get_peft_model(model, lora_cfg)
    if is_main:
        print(f"Base: {args.base_model} | GPUs: {torch.cuda.device_count()} | HF_TOKEN={bool(hf_token)}", flush=True)
        model.print_trainable_parameters()

    shards_dir = Path(args.shards_dir)
    parquet_files = sorted(shards_dir.rglob("*.parquet")) if shards_dir.exists() else []
    hf_shard_names: list[str] = []
    if not parquet_files and args.hf_dataset_repo:
        hf_shard_names = sorted(
            f for f in hf_api.list_repo_files(args.hf_dataset_repo, repo_type="dataset") if f.endswith(".parquet")
        )
    if not parquet_files and not hf_shard_names:
        raise RuntimeError(f"No Parquet shards found in {shards_dir} or HF repo {args.hf_dataset_repo}")

    # Load excluded benchmark texts so 827 eval clips never enter training
    exclude_refs: set[str] = set()
    manifest_candidates = [
        Path(args.exclude_manifest) if args.exclude_manifest else None,
        shards_dir / "multi_accent_manifest.jsonl",
    ]
    for cand in manifest_candidates:
        if cand and cand.is_file():
            for line in cand.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    exclude_refs.add(str(json.loads(line).get("ref", "")).strip())
            break
    if not exclude_refs and args.hf_dataset_repo:
        dl_manifest = hf_hub_download(
            repo_id=args.hf_dataset_repo,
            filename="multi_accent_manifest.jsonl",
            repo_type="dataset",
            token=hf_token,
            local_dir=f"/tmp/mallige_manifest_r{local_rank}",
        )
        for line in Path(dl_manifest).read_text(encoding="utf-8").splitlines():
            if line.strip():
                exclude_refs.add(str(json.loads(line).get("ref", "")).strip())
    if len(exclude_refs) < 800:
        raise RuntimeError(f"Expected >=800 held-out eval refs for leak guard, got {len(exclude_refs)}")
    if is_main:
        src_desc = f"{len(parquet_files)} local" if parquet_files else f"{len(hf_shard_names)} HF ({args.hf_dataset_repo})"
        print(f"Loaded {src_desc} Parquet shards | excluding {len(exclude_refs)} eval refs", flush=True)

    def augment_waveform_for_asr(arr: np.ndarray, sr: int, rng: random.Random) -> np.ndarray:
        """Apply real-world mic, Bluetooth 8kHz, reverb, and fan-noise perturbations to ~35% of clips."""
        if arr.size < sr // 2 or rng.random() >= 0.35:
            return arr
        x = arr.copy()
        if rng.random() < 0.4:
            rate = rng.uniform(0.90, 1.10)
            new_len = max(int(x.size / rate), 1)
            x = np.interp(np.linspace(0, x.size - 1, new_len), np.arange(x.size), x).astype(np.float32)
        if rng.random() < 0.45:
            half = x[::2]
            x = np.interp(np.linspace(0, half.size - 1, x.size), np.arange(half.size), half).astype(np.float32)
        if rng.random() < 0.35:
            ir_len = int(0.06 * sr)
            t = np.arange(ir_len, dtype=np.float32) / float(sr)
            ir = np.exp(-t / 0.018) * np.random.default_rng(rng.randint(0, 10**6)).normal(0.0, 0.25, ir_len).astype(np.float32)
            ir[0] = 1.0
            n_fft = 1 << int(np.ceil(np.log2(x.size + ir_len - 1)))
            x = np.fft.irfft(np.fft.rfft(x, n=n_fft) * np.fft.rfft(ir, n=n_fft), n=n_fft)[: x.size].astype(np.float32)
        if rng.random() < 0.65:
            sig_rms = float(np.sqrt(np.mean(x * x))) + 1e-6
            snr_db = rng.uniform(10.0, 20.0)
            noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            white = np.random.default_rng(rng.randint(0, 10**6)).normal(0.0, 1.0, x.size).astype(np.float32)
            pink = np.convolve(white, np.array([0.5, 0.3, 0.2], dtype=np.float32), mode="same")
            pink = pink * (noise_rms / (float(np.sqrt(np.mean(pink * pink))) + 1e-6))
            x = x + pink
        x = x * rng.uniform(0.25, 0.95)
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    class ParquetShardStream(IterableDataset):
        def __iter__(self):
            # Keep shard and row order identical across ranks before modulo sharding.
            # Style prompt randomness remains rank-local and cannot desynchronize that order.
            shuffle_rng = random.Random(42)
            prompt_rng = random.Random(42 + local_rank)
            idx = 0
            tmp_dir = Path(f"/tmp/mallige_shard_r{local_rank}")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            while True:
                items = list(parquet_files) if parquet_files else list(hf_shard_names)
                shuffle_rng.shuffle(items)
                for item in items:
                    cleanup_path = None
                    if parquet_files:
                        pf_path = item
                    else:
                        pf_path = Path(
                            hf_hub_download(
                                repo_id=args.hf_dataset_repo,
                                filename=item,
                                repo_type="dataset",
                                token=hf_token,
                                local_dir=str(tmp_dir),
                            )
                        )
                        cleanup_path = pf_path
                    try:
                        pfile = pq.ParquetFile(pf_path)
                        for batch in pfile.iter_batches(batch_size=64, columns=["text", "duration_sec", "wav_bytes", "source"]):
                            rows = batch.to_pylist()
                            shuffle_rng.shuffle(rows)
                            for r in rows:
                                idx += 1
                                if (idx % world_size) != local_rank:
                                    continue
                                text = str(r.get("text", "")).strip()
                                dur = float(r.get("duration_sec", 0.0))
                                if not text or text in exclude_refs or dur < 0.5 or dur > 30.0:
                                    continue
                                style = str(r.get("speech_style") or "casual")
                                if style not in ("formal", "casual", "kanglish"):
                                    style = "formal" if r.get("source") in ("shrutilipi", "fleurs") else "casual"
                                arr, sr = sf.read(io.BytesIO(r["wav_bytes"]))
                                if arr.ndim > 1:
                                    arr = arr.mean(axis=1)
                                arr = arr.astype(np.float32)
                                arr = augment_waveform_for_asr(arr, sr, prompt_rng)
                                feats = processor.feature_extractor(arr, sampling_rate=sr).input_features[0]
                                text_ids = processor.tokenizer(text).input_ids
                                prompt_ids = list(processor.get_prompt_ids(style, return_tensors="np").tolist())
                                use_prompt = prompt_rng.random() < args.prompt_ratio
                                labels = (prompt_ids + text_ids) if use_prompt else text_ids
                                if 0 < len(labels) <= 448:
                                    yield {
                                        "input_features": feats,
                                        "labels": labels,
                                        "prompt_len": len(prompt_ids) if use_prompt else 0,
                                    }
                    finally:
                        if cleanup_path and cleanup_path.exists():
                            cleanup_path.unlink(missing_ok=True)

    class TimeBudgetCallback(TrainerCallback):
        def on_step_end(self, _args, state, control, **_kwargs):
            if (time.monotonic() - start_wall) >= MAX_KAGGLE_SECONDS:
                if is_main:
                    print("Reached 11h15m safety budget; saving checkpoint and stopping cleanly.", flush=True)
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_save(self, _args, _state, _control, **_kwargs):
            if is_main and hf_api and args.hf_checkpoint_repo:
                ckpts_now = sorted(out_dir.glob("checkpoint-*"), key=checkpoint_step)
                if ckpts_now:
                    latest = ckpts_now[-1]
                    last_error = None
                    for attempt in range(1, 4):
                        try:
                            hf_api.upload_folder(
                                folder_path=str(latest),
                                path_in_repo=latest.name,
                                repo_id=args.hf_checkpoint_repo,
                            )
                            print(f"[HF SYNC] Uploaded {latest.name} -> {args.hf_checkpoint_repo}", flush=True)
                            break
                        except Exception as exc:
                            last_error = exc
                            if attempt < 3:
                                print(
                                    f"[HF SYNC] Upload attempt {attempt}/3 failed; retrying.",
                                    flush=True,
                                )
                                time.sleep(5 * attempt)
                    else:
                        print(
                            f"[HF SYNC] Could not upload {latest.name} after 3 attempts "
                            f"({type(last_error).__name__}); local checkpoint is retained.",
                            flush=True,
                        )

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=300,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        max_steps=args.max_steps,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        accelerator_config={"dispatch_batches": False},
        save_steps=250,
        logging_steps=25,
        save_total_limit=2,
        ddp_find_unused_parameters=False,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=ParquetShardStream(),
        data_collator=collator,
        processing_class=processor.feature_extractor,
        callbacks=[TimeBudgetCallback()],
    )

    last_ckpt = None
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=checkpoint_step)
    if ckpts:
        last_ckpt = str(ckpts[-1])
        if is_main:
            print(f"Resuming from checkpoint: {last_ckpt}", flush=True)

    trainer.train(resume_from_checkpoint=last_ckpt)

    if not is_main:
        return

    unwrapped = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    merged = unwrapped.merge_and_unload()
    export_dir = Path(args.export_dir)
    hf_merged_dir = export_dir / "hf_merged"
    hf_merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(hf_merged_dir)
    processor.save_pretrained(hf_merged_dir)
    print(f"Saved merged HF model to {hf_merged_dir}", flush=True)

    # Evaluate on unseen google/fleurs kn_in test split
    merged.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    merged.to(device)
    try:
        ds_eval = load_dataset("google/fleurs", "kn_in", split="test", streaming=True, token=hf_token).cast_column(
            "audio", Audio(decode=False)
        )
        preds, refs = [], []
        for i, item in enumerate(ds_eval):
            if i >= 40:
                break
            raw_b = item["audio"].get("bytes")
            arr, sr = sf.read(io.BytesIO(raw_b)) if raw_b is not None else sf.read(item["audio"]["path"])
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            inp = processor.feature_extractor(arr.astype(np.float32), sampling_rate=sr, return_tensors="pt").input_features.to(device)
            with torch.no_grad():
                gen_ids = merged.generate(inp, max_new_tokens=128)
            preds.append(processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip())
            refs.append(str(item["transcription"]).strip())
        if refs:
            print(f"[EVAL] google/fleurs kn_in ({len(refs)} clips) -> WER: {wer(refs, preds):.4f}, CER: {cer(refs, preds):.4f}", flush=True)
    except Exception as exc:
        print(f"[EVAL SKIP] {type(exc).__name__}: {exc}", flush=True)

    # Export FP32 ONNX + int8 quantized ONNX
    onnx_dir = export_dir / "kannada-asr-onnx"
    quant_dir = export_dir / "kannada-asr-int8"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    quant_dir.mkdir(parents=True, exist_ok=True)
    try:
        from optimum.onnxruntime import ORTModelForSpeechSeq2Seq, ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig

        ort_model = ORTModelForSpeechSeq2Seq.from_pretrained(str(hf_merged_dir), export=True)
        ort_model.save_pretrained(str(onnx_dir))
        processor.save_pretrained(str(onnx_dir))

        qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
        for onnx_file in onnx_dir.glob("*.onnx"):
            quantizer = ORTQuantizer.from_pretrained(str(onnx_dir), file_name=onnx_file.name)
            quantizer.quantize(save_dir=str(quant_dir), quantization_config=qconfig)
        processor.save_pretrained(str(quant_dir))
        print(f"Exported int8 ONNX model to {quant_dir}", flush=True)
        if hf_api and args.hf_checkpoint_repo:
            try:
                hf_api.upload_folder(
                    folder_path=str(quant_dir),
                    path_in_repo="export/kannada-asr-int8",
                    repo_id=args.hf_checkpoint_repo,
                )
                print(f"[HF SYNC] Uploaded int8 ONNX -> {args.hf_checkpoint_repo}", flush=True)
            except Exception as exc:
                print(f"[HF SYNC] ONNX upload skipped ({type(exc).__name__}): {exc}", flush=True)
    except Exception as exc:
        print(f"ONNX export/quantize failed ({type(exc).__name__}): {exc}", flush=True)
        raise RuntimeError("The merged model trained, but ONNX export/quantization failed.") from exc


if __name__ == "__main__":
    main()
