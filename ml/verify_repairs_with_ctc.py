"""Stage 2-3: Morphological guard + GPU CTC A/B verification for Gemini transcript repairs."""

from __future__ import annotations

import argparse
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Wav2Vec2ForCTC

from audit_v2_with_gemini import KN_RE, load_lexicon

ROOT = Path(__file__).resolve().parent.parent
SHARDS_DIR = ROOT / "ml" / "data" / "shards_v2_aligned"
REPAIRS_JSONL = ROOT / "ml" / "data" / "v2_ai_repairs.jsonl"
VERIFIED_JSONL = ROOT / "ml" / "data" / "v2_verified_repairs.jsonl"
REPORT_JSON = ROOT / "ml" / "data" / "v2_repair_verification_report.json"


def score_text_ctc(log_probs_t: torch.Tensor, text: str, processor: AutoProcessor, blank_id: int) -> float:
    words = [w for w in text.split() if w]
    if not words:
        return -9.9
    flat_toks = [tid for w in words for tid in processor.tokenizer(w, add_special_tokens=False).input_ids]
    if not flat_toks or len(flat_toks) > log_probs_t.shape[0]:
        return -9.9
    targets = torch.tensor(flat_toks, dtype=torch.long)
    in_len = torch.tensor([log_probs_t.shape[0]], dtype=torch.long)
    tgt_len = torch.tensor([len(flat_toks)], dtype=torch.long)
    loss = F.ctc_loss(log_probs_t.unsqueeze(1), targets, in_len, tgt_len, blank=blank_id, reduction="sum", zero_infinity=True)
    val = float(-loss.item() / len(flat_toks))
    return val if np.isfinite(val) else -9.9


def main() -> None:
    p = argparse.ArgumentParser(description="CTC A/B verify Gemini repairs on v2 aligned shards")
    p.add_argument("--shards-dir", type=Path, default=SHARDS_DIR)
    p.add_argument("--repairs", type=Path, default=REPAIRS_JSONL)
    p.add_argument("--out-verified", type=Path, default=VERIFIED_JSONL)
    p.add_argument("--out-report", type=Path, default=REPORT_JSON)
    p.add_argument("--apply", action="store_true", help="Write accepted repairs back into parquet shards")
    args = p.parse_args()

    proposed: dict[str, dict] = {}
    for line in args.repairs.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("action") == "REPAIR" and str(item.get("fixed_text", "")).strip():
            proposed[item["id"]] = item

    by_shard: dict[str, dict[int, dict]] = defaultdict(dict)
    for cid, item in proposed.items():
        stem, idx_str = cid.rsplit(":", 1)
        by_shard[stem][int(idx_str)] = item

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lex = load_lexicon()
    print(f"Loaded {len(lex):,} lexicon words for dictionary-assisted verification.", flush=True)
    model_id = "facebook/mms-1b-all"
    processor = AutoProcessor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id)
    processor.tokenizer.set_target_lang("kan")
    model.load_adapter("kan")
    if device == "cuda":
        model = model.half()
    model.to(device).eval()
    blank_id = processor.tokenizer.pad_token_id or 0

    counts = Counter()
    by_source = defaultdict(Counter)
    samples_accepted: list[dict] = []
    samples_rejected: list[dict] = []
    verified_rows: list[dict] = []

    for stem in sorted(by_shard):
        pf = args.shards_dir / f"{stem}.parquet"
        if not pf.exists():
            continue
        tbl = pq.read_table(pf)
        rows = tbl.to_pylist()
        shard_modified = False

        for idx, item in sorted(by_shard[stem].items()):
            if idx >= len(rows):
                continue
            row = rows[idx]
            orig_text = str(row["text"])
            fixed_text = str(item["fixed_text"]).strip()
            dur = max(float(row["duration_sec"]), 0.1)
            pace_fixed = len(fixed_text) / dur

            arr, sr = sf.read(io.BytesIO(row["wav_bytes"]))
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            inputs = processor.feature_extractor(
                arr.astype(np.float32), sampling_rate=sr, return_tensors="pt"
            ).input_values.to(device)
            if device == "cuda":
                inputs = inputs.half()
            with torch.no_grad():
                logits = model(inputs).logits[0].float()
                log_probs_t = torch.log_softmax(logits, dim=-1).cpu()

            ctc_orig = score_text_ctc(log_probs_t, orig_text, processor, blank_id)
            ctc_fixed = score_text_ctc(log_probs_t, fixed_text, processor, blank_id)
            is_space_only = orig_text.replace(" ", "") == fixed_text.replace(" ", "")

            orig_words = KN_RE.findall(orig_text)
            fixed_words = KN_RE.findall(fixed_text)
            lex_orig = sum(1 for w in orig_words if w in lex) / max(len(orig_words), 1)
            lex_fixed = sum(1 for w in fixed_words if w in lex) / max(len(fixed_words), 1)

            if len(fixed_text) < 2 or not (4.0 <= pace_fixed <= 24.0):
                decision, why = "REJECT", "pace_or_length_out_of_bounds"
            elif lex_fixed < lex_orig and ctc_fixed < ctc_orig:
                decision, why = "REJECT", "lexicon_and_ctc_degraded"
            elif is_space_only and (lex_fixed >= lex_orig or ctc_fixed >= ctc_orig - 0.15):
                decision, why = "ACCEPT", "compound_orthography_lex"
            elif lex_fixed > lex_orig and ctc_fixed >= ctc_orig - 0.12:
                decision, why = "ACCEPT", "lexicon_plus_ctc"
            elif ctc_fixed >= ctc_orig - 0.05 and lex_fixed >= lex_orig - 0.15:
                decision, why = "ACCEPT", "ctc_verified"
            else:
                decision, why = "REJECT", "ctc_degraded"

            counts[decision] += 1
            counts[f"{decision}:{why}"] += 1
            by_source[str(row["source"])][decision] += 1

            rec = {
                "id": f"{stem}:{idx}",
                "source": str(row["source"]),
                "district": str(row["district"]),
                "decision": decision,
                "why": why,
                "ctc_orig": round(ctc_orig, 4),
                "ctc_fixed": round(ctc_fixed, 4),
                "lex_orig": round(lex_orig, 3),
                "lex_fixed": round(lex_fixed, 3),
                "orig_text": orig_text,
                "fixed_text": fixed_text,
                "reason": item.get("reason", ""),
            }
            verified_rows.append(rec)
            if len(verified_rows) % 500 == 0:
                print(f"Verified {len(verified_rows)}/{len(proposed)} repairs ({dict(counts)})", flush=True)
            if decision == "ACCEPT" and len(samples_accepted) < 15:
                samples_accepted.append(rec)
            elif decision == "REJECT" and len(samples_rejected) < 15:
                samples_rejected.append(rec)

            if args.apply and decision == "ACCEPT":
                row["text"] = fixed_text
                row["avg_ctc_logprob"] = round(ctc_fixed, 4)
                row["pace_cps"] = round(pace_fixed, 2)
                shard_modified = True

        if args.apply and shard_modified:
            pq.write_table(pa.Table.from_pylist(rows, schema=tbl.schema), pf, compression="zstd")

    with args.out_verified.open("w", encoding="utf-8") as fh:
        for r in verified_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "total_proposed": len(verified_rows),
        "counts": dict(counts),
        "by_source": {k: dict(v) for k, v in by_source.items()},
        "samples_accepted": samples_accepted,
        "samples_rejected": samples_rejected,
    }
    args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Verification complete: {dict(counts)} -> {args.out_report}", flush=True)


if __name__ == "__main__":
    main()
