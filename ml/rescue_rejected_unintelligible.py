"""Rescore rejected v3 clips with IndicConformer CTC/RNNT agreement."""

from __future__ import annotations

import argparse
import io
import json
import re
import unicodedata
from pathlib import Path
from difflib import SequenceMatcher

import onnxruntime  # noqa: F401 - must load before torch/pyarrow on Windows
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "ml/data/v3_master_balanced"
MASTER_DIR = ROOT / "ml/data/v3_master_pool"
EVAL_MANIFEST = ROOT / "ml/data/multi_accent_bench/multi_accent_manifest.jsonl"
MODEL_ID = "ai4bharat/indic-conformer-600m-multilingual"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").casefold()
    text = re.sub(r"[^\w\u0c80-\u0cff\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def check_prune_complete(out_dir: Path) -> None:
    checkpoint = out_dir / "prune_checkpoint.json"
    inventory = out_dir / "inventory.json"
    if not checkpoint.is_file() or not inventory.is_file():
        raise RuntimeError("Balanced pruning must finish before rejected-clip rescue.")
    done = set(json.loads(checkpoint.read_text(encoding="utf-8")).get("done_shards", []))
    expected = {p.name for p in MASTER_DIR.glob("v3_master_*.parquet")}
    if not expected or done != expected:
        raise RuntimeError(f"Prune checkpoint is incomplete ({len(done)}/{len(expected)} shards).")


def infer(model, wav_bytes: bytes, agreement_threshold: float) -> tuple[str, bool]:
    audio, sample_rate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        import librosa

        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
    ctc_parts: list[str] = []
    rnnt_parts: list[str] = []
    max_samples = 28 * 16000
    for start in range(0, len(audio), max_samples):
        chunk = audio[start : start + max_samples]
        if chunk.size < 16000:
            continue
        waveform = torch.from_numpy(np.ascontiguousarray(chunk)).unsqueeze(0)
        with torch.no_grad():
            ctc_parts.append(str(model(waveform, "kn", "ctc")))
            rnnt_parts.append(str(model(waveform, "kn", "rnnt")))
    ctc = normalize(" ".join(ctc_parts))
    rnnt = normalize(" ".join(rnnt_parts))
    agreement = SequenceMatcher(None, ctc, rnnt).ratio() if ctc and rnnt else 0.0
    kannada_chars = sum("\u0c80" <= char <= "\u0cff" for char in rnnt)
    letter_chars = sum(char.isalpha() for char in rnnt)
    ratio = kannada_chars / max(1, letter_chars)
    return rnnt, len(rnnt) >= 6 and agreement >= agreement_threshold and ratio >= 0.65


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--agreement", type=float, default=0.78)
    args = parser.parse_args()
    check_prune_complete(args.out_dir)

    load_dotenv(ROOT / ".env")
    import os
    from transformers import AutoModel

    from train_kannada_kenlm import load_eval_guards

    refs, eval_audio_hashes, eval_count = load_eval_guards(EVAL_MANIFEST)
    if eval_count != 827:
        raise RuntimeError(f"Expected 827 held-out eval clips, found {eval_count}.")
    model = AutoModel.from_pretrained(
        MODEL_ID, trust_remote_code=True, token=os.getenv("HF_TOKEN")
    )
    model.eval()
    shards = sorted(args.out_dir.glob("v3_balanced_*.parquet"))
    for shard_idx, shard in enumerate(shards, start=1):
        table = pq.read_table(shard)
        if "pool_origin" not in table.column_names or "rejected_unintelligible" not in table["pool_origin"].to_pylist():
            continue
        origins = table["pool_origin"].to_pylist()
        texts = table["text"].to_pylist()
        audio_hashes = table["audio_md5"].to_pylist()
        statuses = table["rescue_status"].to_pylist() if "rescue_status" in table.column_names else ["pending"] * table.num_rows
        transcripts = table["rescue_transcript"].to_pylist() if "rescue_transcript" in table.column_names else [""] * table.num_rows
        changed = False
        for i, origin in enumerate(origins):
            if origin != "rejected_unintelligible" or statuses[i] != "pending":
                continue
            if normalize(str(texts[i] or "")) in refs or (audio_hashes[i] and audio_hashes[i] in eval_audio_hashes):
                statuses[i] = "held_out_eval_excluded"
                changed = True
                continue
            transcript, ok = infer(model, table["wav_bytes"][i].as_py(), args.agreement)
            statuses[i] = "rescued" if ok else "unresolved"
            transcripts[i] = transcript
            if ok:
                texts[i] = transcript
            changed = True
        if changed:
            table = table.set_column(table.schema.get_field_index("text"), "text", pa.array(texts))
            if "rescue_status" in table.column_names:
                table = table.set_column(table.schema.get_field_index("rescue_status"), "rescue_status", pa.array(statuses))
                table = table.set_column(table.schema.get_field_index("rescue_transcript"), "rescue_transcript", pa.array(transcripts))
            else:
                table = table.append_column("rescue_status", pa.array(statuses))
                table = table.append_column("rescue_transcript", pa.array(transcripts))
            tmp = shard.with_suffix(".rescue.tmp.parquet")
            pq.write_table(table, tmp, compression="zstd")
            tmp.replace(shard)
        print(f"[Rescue] shard {shard_idx}/{len(shards)} complete", flush=True)

    rescued = unresolved = excluded = 0
    for shard in sorted(args.out_dir.glob("v3_balanced_*.parquet")):
        pf = pq.ParquetFile(shard)
        if "rescue_status" not in pf.schema.names:
            continue
        for batch in pf.iter_batches(columns=["rescue_status"], batch_size=4096):
            for status in batch.column(0).to_pylist():
                rescued += status == "rescued"
                unresolved += status == "unresolved"
                excluded += status == "held_out_eval_excluded"
    report = {"rescued": rescued, "unresolved": unresolved, "held_out_eval_excluded": excluded}
    report_path = args.out_dir / "rejected_rescue_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
