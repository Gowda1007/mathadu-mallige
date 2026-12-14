"""Optional Kannada/Kanglish text normalization & punctuation QLoRA trainer (Stage 2).

Important design rule:
- Always preserve the verbatim ASR transcript in Mathadu Mallige; use this model only as an
  optional post-processor for punctuation and Kanglish -> Kannada cleanup.
- Uses a tiny open LLM (`Qwen/Qwen2.5-0.5B-Instruct`) so it can export/quantize for local CPU use.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def ensure_deps() -> None:
    for mod, pkg in [("peft", "peft"), ("bitsandbytes", "bitsandbytes")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kannada/Kanglish Text Normalizer QLoRA Trainer")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--train-jsonl", default="./data/kannada_norm_pairs.jsonl")
    p.add_argument("--output-dir", default="./checkpoints/kannada-normalizer")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    args, _ = p.parse_known_args()
    return args


def build_prompt(raw_transcript: str, normalized: str | None = None) -> str:
    prompt = (
        "Normalize punctuation and Kanglish spelling while preserving meaning.\n"
        f"Input: {raw_transcript}\n"
        "Output:"
    )
    return f"{prompt} {normalized}" if normalized is not None else prompt


def main() -> None:
    ensure_deps()
    args = parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    data_path = Path(args.train_jsonl)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Missing {data_path}. Expected JSONL lines with {{'raw': ..., 'normalized': ...}}."
        )

    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    hf_token = os.getenv("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tok(ex: dict) -> dict:
        text = build_prompt(ex["raw"], ex["normalized"]) + tokenizer.eos_token
        enc = tokenizer(text, truncation=True, max_length=256, padding="max_length")
        pad_id = tokenizer.pad_token_id
        enc["labels"] = [(-100 if tid == pad_id else tid) for tid in enc["input_ids"]]
        return enc

    ds = Dataset.from_list(rows).map(tok, remove_columns=list(rows[0].keys()))
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        token=hf_token,
    )
    model = get_peft_model(
        model,
        LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], lora_dropout=0.05),
    )

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            fp16=torch.cuda.is_available(),
            save_steps=250,
            logging_steps=25,
            report_to="none",
        ),
        train_dataset=ds,
    )
    trainer.train()
    merged = model.merge_and_unload()
    out = Path(args.output_dir) / "merged"
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"Saved Kannada text normalizer to {out}")


if __name__ == "__main__":
    main()
