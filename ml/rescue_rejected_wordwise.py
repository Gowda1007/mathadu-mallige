"""Word-level CTC A/B + lexicon rescue on the 2,268 rejected Gemini proposals using BoundedShardCache."""

from __future__ import annotations

import difflib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

from audit_v2_with_gemini import KN_RE, load_lexicon
from kannada_grammar import normalize_kannada
from shard_cache import BoundedShardCache
from verify_repairs_with_ctc import score_text_ctc

ROOT = Path(__file__).resolve().parent.parent
SHARDS_DIR = ROOT / "ml" / "data" / "shards_v2_aligned"
VERIFIED_JSONL = ROOT / "ml" / "data" / "v2_verified_repairs.jsonl"
RESCUE_REPORT = ROOT / "ml" / "data" / "v2_rescue_report.json"


def main() -> None:
    rejected = [
        json.loads(l)
        for l in VERIFIED_JSONL.read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("decision") == "REJECT"
    ]
    by_shard: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in rejected:
        stem, idx_str = r["id"].rsplit(":", 1)
        by_shard[stem][int(idx_str)] = r

    lex = load_lexicon()
    cache = BoundedShardCache(max_ram_mb=20480.0, min_free_ram_mb=4096.0)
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

    stats = Counter()
    samples: list[dict] = []

    for stem in sorted(by_shard):
        pf = SHARDS_DIR / f"{stem}.parquet"
        if not pf.exists():
            continue
        tbl = cache.get_table(pf)
        rows = tbl.to_pylist()
        norm_map = {normalize_kannada(str(row["text"])): i for i, row in enumerate(rows)}
        modified = False

        for orig_idx, r in sorted(by_shard[stem].items()):
            norm_orig = normalize_kannada(str(r["orig_text"]))
            idx = norm_map.get(norm_orig)
            if idx is None:
                stats["SKIPPED_ALREADY_DROPPED_OR_CHANGED"] += 1
                continue
            orig_text = str(rows[idx]["text"])
            fixed_text = str(r["fixed_text"]).strip()
            orig_words = orig_text.split()
            fixed_words = fixed_text.split()
            sm = difflib.SequenceMatcher(None, orig_words, fixed_words)
            opcodes = [op for op in sm.get_opcodes() if op[0] != "equal"]
            if not opcodes or len(opcodes) > 12:
                stats["SKIPPED_TOO_COMPLEX"] += 1
                continue

            arr, sr = sf.read(io.BytesIO(rows[idx]["wav_bytes"]))
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            inputs = processor.feature_extractor(
                arr.astype("float32"), sampling_rate=sr, return_tensors="pt"
            ).input_values.to(device)
            if device == "cuda":
                inputs = inputs.half()
            with torch.no_grad():
                logits = model(inputs).logits[0].float()
                log_probs_t = torch.log_softmax(logits, dim=-1).cpu()

            base_ctc = score_text_ctc(log_probs_t, orig_text, processor, blank_id)
            cur_words = list(orig_words)
            cur_ctc = base_ctc
            offset = 0
            rescued_ops = 0

            for tag, i1, i2, j1, j2 in opcodes:
                cand_words = (
                    cur_words[: i1 + offset]
                    + fixed_words[j1:j2]
                    + cur_words[i2 + offset :]
                )
                cand_text = " ".join(cand_words).strip()
                if not cand_text:
                    continue
                cand_ctc = score_text_ctc(log_probs_t, cand_text, processor, blank_id)

                old_kn = KN_RE.findall(" ".join(orig_words[i1:i2]))
                new_kn = KN_RE.findall(" ".join(fixed_words[j1:j2]))
                lex_old = sum(1 for w in old_kn if w in lex) / max(len(old_kn), 1) if old_kn else 0.0
                lex_new = sum(1 for w in new_kn if w in lex) / max(len(new_kn), 1) if new_kn else 0.0

                if cand_ctc >= cur_ctc - 0.03 and lex_new >= lex_old:
                    cur_words = cand_words
                    cur_ctc = cand_ctc
                    offset += (j2 - j1) - (i2 - i1)
                    rescued_ops += 1

            final_text = " ".join(cur_words).strip()
            if rescued_ops > 0 and final_text != orig_text:
                dur = max(float(rows[idx]["duration_sec"]), 0.1)
                pace = len(final_text) / dur
                if 4.0 <= pace <= 24.0:
                    rows[idx]["text"] = final_text
                    rows[idx]["avg_ctc_logprob"] = round(cur_ctc, 4)
                    rows[idx]["pace_cps"] = round(pace, 2)
                    modified = True
                    stats["RESCUED_CLIPS"] += 1
                    stats["RESCUED_WORD_OPS"] += rescued_ops
                    if len(samples) < 15:
                        samples.append({
                            "id": f"{stem}:{idx}",
                            "ctc_before": round(base_ctc, 4),
                            "ctc_after": round(cur_ctc, 4),
                            "orig_text": orig_text,
                            "rescued_text": final_text,
                        })
            else:
                stats["UNCHANGED_REJECTS"] += 1

        if modified:
            pq.write_table(pa.Table.from_pylist(rows, schema=tbl.schema), pf, compression="zstd")

    report = {"total_rejected_scanned": len(rejected), "stats": dict(stats), "samples": samples}
    RESCUE_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
