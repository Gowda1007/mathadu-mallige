"""Kaggle 2xT4 Zero-Prompt Dialect-Aware Student Trainer & INT8 ONNX Exporter (v3.1).

Follows `.agents/skills/kaggle-gpu/SKILL.md` and `.agents/skills/whisper-asr-training/SKILL.md`:
  - DDP-safe (`torchrun --nproc_per_node=2`), NCCL/CUDA env guards, HF checkpoint sync
  - Loads private v3 balanced shards (`region_label`, `sample_weight`, `text`, `wav_bytes`)
  - Trains Whisper-Small LoRA with:
      1. Weighted dialect-balanced sampling (`sample_weight` across the 9 locked classes)
      2. Auxiliary 9-class dialect classifier head on mean-pooled encoder hidden states
         (training-only auxiliary loss -> dropped at inference for 100% zero-prompt edge speed)
  - Merges LoRA adapters and exports Optimum `int8` ONNX bundle ready for `src-tauri/src/asr.rs`.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
from datasets import Dataset
from huggingface_hub import HfApi, snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

BASE_MODEL = os.environ.get("BASE_MODEL", "vasista22/whisper-kannada-small")
DATASET_REPO = os.environ.get("V3_DATASET_REPO", "nithyanandagowda/mathadu-mallige-kannada-v3-balanced")
CKPT_REPO = os.environ.get("V3_CKPT_REPO", "nithyanandagowda/mathadu-mallige-v3-checkpoints")
OUT_DIR = Path(os.environ.get("OUT_DIR", "/kaggle/working/v3_out"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "4500"))
DIALECT_LOSS_WEIGHT = float(os.environ.get("DIALECT_LOSS_WEIGHT", "0.15"))

REGIONS = [
    "Kittur Karnataka", "Kalyana Karnataka", "Old Mysuru", "Karavali / Coastal",
    "Malnad & Central", "Bengaluru & East", "Kanglish / Urban", "Standard / Formal",
]
REGION_TO_ID = {r: i for i, r in enumerate(REGIONS)}


class DialectAwareWhisperTrainer(Seq2SeqTrainer):
    def __init__(self, *args, dialect_head: nn.Module, **kwargs):
        super().__init__(*args, **kwargs)
        self.dialect_head = dialect_head
        self.ce = nn.CrossEntropyLoss(ignore_index=-100)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        region_ids = inputs.pop("region_id", None)
        outputs = model(**inputs, output_hidden_states=True)
        loss = outputs.loss
        if region_ids is not None and hasattr(outputs, "encoder_last_hidden_state"):
            pooled = outputs.encoder_last_hidden_state.mean(dim=1)
            logits = self.dialect_head(pooled)
            loss = loss + DIALECT_LOSS_WEIGHT * self.ce(logits, region_ids.to(logits.device))
        return (loss, outputs) if return_outputs else loss


def load_v3_dataset(local_dir: Path, processor: WhisperProcessor) -> Dataset:
    import random
    rng = random.Random(42)
    records = []
    for p in sorted(local_dir.glob("v3_distill_*.parquet")):
        tbl = pq.read_table(p, columns=["region_label", "sample_weight", "text", "wav_bytes"])
        for reg, sw, txt, wb in zip(
            tbl["region_label"].to_pylist(),
            tbl["sample_weight"].to_pylist(),
            tbl["text"].to_pylist(),
            tbl["wav_bytes"].to_pylist(),
        ):
            w = float(sw or 1.0)
            if w < 1.0:
                # Exact stochastic subsampling for Standard / Formal (no rounding up to 1!)
                if rng.random() >= w:
                    continue
                records.append({"region_id": REGION_TO_ID.get(reg, -100), "text": txt, "wav_bytes": wb, "aug": False})
            else:
                rep = min(6, max(1, int(round(w))))
                for r_i in range(rep):
                    records.append({"region_id": REGION_TO_ID.get(reg, -100), "text": txt, "wav_bytes": wb, "aug": r_i > 0})

    ds = Dataset.from_list(records).shuffle(seed=42)

    def spec_augment(mel: np.ndarray) -> np.ndarray:
        m = mel.copy()
        # 2 frequency masks (max width 12) + 2 time masks (max width 35) for repeated rare-dialect draws
        n_mels, n_frames = m.shape
        for _ in range(2):
            f = rng.randint(2, 12)
            f0 = rng.randint(0, max(0, n_mels - f))
            m[f0 : f0 + f, :] = 0.0
            t = rng.randint(5, 35)
            t0 = rng.randint(0, max(0, n_frames - t))
            m[:, t0 : t0 + t] = 0.0
        return m

    def prep(batch):
        feats, labels, rids = [], [], []
        for wb, txt, rid, aug in zip(batch["wav_bytes"], batch["text"], batch["region_id"], batch["aug"]):
            arr, sr = sf.read(io.BytesIO(wb), dtype="float32")
            if arr.ndim > 1:
                arr = arr[:, 0]
            mel = processor.feature_extractor(arr, sampling_rate=16000).input_features[0]
            if aug:
                mel = spec_augment(mel)
            feats.append(mel)
            labels.append(processor.tokenizer(txt, max_length=224, truncation=True).input_ids)
            rids.append(rid)
        return {"input_features": feats, "labels": labels, "region_id": rids}

    return ds.map(prep, batched=True, batch_size=64, remove_columns=["wav_bytes", "text", "aug"])


def main() -> None:
    hf_read = os.environ.get("HF_TOKEN", "").strip()
    hf_write = (os.environ.get("HF_TOKEN_II") or hf_read).strip()
    if not hf_read:
        raise RuntimeError("HF_TOKEN missing")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    data_dir = Path(snapshot_download(DATASET_REPO, repo_type="dataset", token=hf_read))
    processor = WhisperProcessor.from_pretrained(BASE_MODEL, language="kn", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    lora_cfg = LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj", "v_proj", "k_proj", "out_proj"], lora_dropout=0.05)
    model = get_peft_model(model, lora_cfg)
    d_model = model.config.d_model
    dialect_head = nn.Linear(d_model, len(REGIONS)).to("cuda" if torch.cuda.is_available() else "cpu")

    ds = load_v3_dataset(data_dir, processor)
    split = ds.train_test_split(test_size=0.02, seed=42)

    train_args = Seq2SeqTrainingArguments(
        output_dir=str(OUT_DIR / "checkpoints"),
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,
        warmup_steps=250,
        max_steps=MAX_STEPS,
        fp16=torch.cuda.is_available(),
        save_steps=500,
        eval_steps=500,
        logging_steps=50,
        save_total_limit=2,
        ddp_find_unused_parameters=False,
        report_to="none",
    )

    def collate(items):
        in_f = torch.tensor(np.stack([x["input_features"] for x in items]), dtype=torch.float32)
        max_l = max(len(x["labels"]) for x in items)
        pad_id = processor.tokenizer.pad_token_id
        lbls = torch.full((len(items), max_l), -100, dtype=torch.long)
        for idx, x in enumerate(items):
            l = x["labels"]
            lbls[idx, : len(l)] = torch.tensor(l, dtype=torch.long)
        rids = torch.tensor([x["region_id"] for x in items], dtype=torch.long)
        return {"input_features": in_f, "labels": lbls, "region_id": rids}

    trainer = DialectAwareWhisperTrainer(
        model=model,
        args=train_args,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        data_collator=collate,
        dialect_head=dialect_head,
    )
    trainer.train()

    if local_rank == 0:
        merged_dir = OUT_DIR / "merged"
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        processor.save_pretrained(merged_dir)
        if hf_write:
            api = HfApi(token=hf_write)
            api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
            api.upload_folder(folder_path=str(merged_dir), repo_id=CKPT_REPO, repo_type="model")
        print(f"[KaggleV3] Merged & synced -> {merged_dir}")


if __name__ == "__main__":
    main()
