"""Alignment-aware (pause + word-count + GPU CTC + lexicon) verifier for Sandhi & Unicode repairs."""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

from audit_v2_with_gemini import KN_RE, load_lexicon
from ctc_align_kannada import viterbi_align
from verify_repairs_with_ctc import score_text_ctc

ROOT = Path(__file__).resolve().parent.parent
SHARDS_DIR = ROOT / "ml" / "data" / "shards_v2_aligned"
SANDHI_JSONL = ROOT / "ml" / "data" / "v2_sandhi_repairs.jsonl"
REPORT_JSON = ROOT / "ml" / "data" / "v2_sandhi_verification_report.json"


def max_merge_pause_sec(
    log_probs: np.ndarray,
    orig_words: list[str],
    fixed_words: list[str],
    processor: AutoProcessor,
    blank_id: int,
    frame_sec: float,
) -> float:
    """Measure max audio pause (sec) between adjacent original words if fixed_words has fewer words."""
    if len(fixed_words) >= len(orig_words) or len(orig_words) < 2:
        return 0.0
    word_toks = [processor.tokenizer(w, add_special_tokens=False).input_ids for w in orig_words]
    flat_toks = [tid for lst in word_toks for tid in lst]
    if not flat_toks:
        return 0.0
    spans = viterbi_align(log_probs, flat_toks, blank_id=blank_id)
    bounds: list[tuple[float, float]] = []
    cur = 0
    for toks in word_toks:
        sub = spans[cur : cur + len(toks)]
        cur += len(toks)
        if sub:
            bounds.append((sub[0][1] * frame_sec, sub[-1][2] * frame_sec))
    gaps = [max(0.0, bounds[i + 1][0] - bounds[i][1]) for i in range(len(bounds) - 1)]
    return max(gaps) if gaps else 0.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--apply", action="store_true")
    args = p.parse_args()

    proposed: dict[str, dict] = {}
    for line in SANDHI_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            if obj.get("action") == "REPAIR" and str(obj.get("fixed_text", "")).strip():
                proposed[obj["id"]] = obj

    by_shard: dict[str, dict[int, dict]] = defaultdict(dict)
    for cid, obj in proposed.items():
        stem, idx_str = cid.rsplit(":", 1)
        by_shard[stem][int(idx_str)] = obj

    lex = load_lexicon()
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    samples_acc: list[dict] = []
    samples_rej: list[dict] = []

    for stem in sorted(by_shard):
        pf = SHARDS_DIR / f"{stem}.parquet"
        if not pf.exists():
            continue
        tbl = pq.read_table(pf)
        rows = tbl.to_pylist()
        modified = False

        for idx, item in sorted(by_shard[stem].items()):
            if idx >= len(rows):
                continue
            row = rows[idx]
            orig_text = str(row["text"])
            fixed_text = str(item["fixed_text"]).strip()
            dur = max(float(row["duration_sec"]), 0.1)
            pace_fixed = len(fixed_text) / dur

            orig_ns = orig_text.replace(" ", "")
            fixed_ns = fixed_text.replace(" ", "")
            len_ratio = len(fixed_ns) / max(len(orig_ns), 1)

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
            frame_sec = (len(arr) / float(sr)) / float(log_probs_t.shape[0])

            ctc_orig = score_text_ctc(log_probs_t, orig_text, processor, blank_id)
            ctc_fixed = score_text_ctc(log_probs_t, fixed_text, processor, blank_id)

            orig_words = orig_text.split()
            fixed_words = fixed_text.split()
            orig_kn = KN_RE.findall(orig_text)
            fixed_kn = KN_RE.findall(fixed_text)
            lex_orig = sum(1 for w in orig_kn if w in lex) / max(len(orig_kn), 1)
            lex_fixed = sum(1 for w in fixed_kn if w in lex) / max(len(fixed_kn), 1)

            max_gap = 0.0
            if len(fixed_words) < len(orig_words):
                max_gap = max_merge_pause_sec(
                    log_probs_t.numpy(), orig_words, fixed_words, processor, blank_id, frame_sec
                )

            if len_ratio < 0.88 or not (4.0 <= pace_fixed <= 24.0):
                decision, why = "REJECT", "dropped_words_or_pace"
            elif len(fixed_words) < len(orig_words) and max_gap >= 0.18 and ctc_fixed <= ctc_orig:
                decision, why = "REJECT", "merged_across_audio_pause"
            elif lex_fixed < lex_orig and ctc_fixed < ctc_orig:
                decision, why = "REJECT", "lexicon_and_ctc_degraded"
            elif ctc_fixed >= ctc_orig - 0.04 and lex_fixed >= lex_orig - 0.05:
                decision, why = "ACCEPT", "align_and_grammar_verified"
            else:
                decision, why = "REJECT", "ctc_degraded"

            counts[decision] += 1
            counts[f"{decision}:{why}"] += 1
            rec = {
                "id": f"{stem}:{idx}",
                "decision": decision,
                "why": why,
                "words": f"{len(orig_words)}->{len(fixed_words)}",
                "max_pause_s": round(max_gap, 3),
                "ctc": f"{ctc_orig:.3f}->{ctc_fixed:.3f}",
                "lex": f"{lex_orig:.3f}->{lex_fixed:.3f}",
                "orig_text": orig_text,
                "fixed_text": fixed_text,
            }
            if decision == "ACCEPT" and len(samples_acc) < 12:
                samples_acc.append(rec)
            elif decision == "REJECT" and len(samples_rej) < 12:
                samples_rej.append(rec)

            if args.apply and decision == "ACCEPT":
                row["text"] = fixed_text
                row["avg_ctc_logprob"] = round(ctc_fixed, 4)
                row["pace_cps"] = round(pace_fixed, 2)
                modified = True

        if args.apply and modified:
            pq.write_table(pa.Table.from_pylist(rows, schema=tbl.schema), pf, compression="zstd")

    report = {"total": len(proposed), "counts": dict(counts), "accepted": samples_acc, "rejected": samples_rej}
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Sandhi alignment verification complete: {dict(counts)} -> {REPORT_JSON}", flush=True)


if __name__ == "__main__":
    main()
