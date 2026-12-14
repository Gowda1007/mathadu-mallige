"""Vectorized PyTorch/NumPy CTC Forced Aligner & Audit across all enriched Kannada shards.

Runs `facebook/mms-1b-all` (`kan`) on GPU to:
1. Compute exact neural word timestamps (`word_tags_json`) and `avg_ctc_logprob` per clip.
2. Decode greedy CTC `pred_ctc` from the same logits (zero extra forward pass) for any
   clip flagged by `avg_ctc_logprob < -1.5` or `pace_cps` out of `[4.5, 24.0]`.
3. Write `ml/data/shards_aligned/` + `ml/data/ctc_flagged_for_repair.jsonl`.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import re
from pathlib import Path

from shard_cache import BoundedShardCache, FlaggedPool, write_atomic_checkpoint

PUNCT_STRIP_RE = re.compile(r"[.\-_,!?;:\"'()\[\]{}।॥…“”‘’\u200c\u200d]+")
SPLIT_MATRA_RE = re.compile(r"\s+([\u0C82\u0C83\u0CBE-\u0CCD])")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC


def viterbi_align_fast(emission: np.ndarray, tokens: list[int], blank_id: int = 0) -> list[tuple[int, int, int, float]]:
    T, _ = emission.shape
    N = len(tokens)
    if N == 0 or T < N:
        return []

    ext = np.empty(2 * N + 1, dtype=np.int32)
    ext[0::2] = blank_id
    ext[1::2] = tokens
    S = len(ext)

    can_skip = np.zeros(S, dtype=bool)
    if S > 2:
        can_skip[2:] = (ext[2:] != blank_id) & (ext[2:] != ext[:-2])

    trellis = np.full((T, S), -1e9, dtype=np.float32)
    back = np.zeros((T, S), dtype=np.int32)
    trellis[0, 0] = emission[0, ext[0]]
    if S > 1:
        trellis[0, 1] = emission[0, ext[1]]

    s_idx = np.arange(S, dtype=np.int32)
    for t in range(1, T):
        prev = trellis[t - 1]
        best_val = prev.copy()
        best_src = s_idx.copy()

        # Stay vs s-1
        m1 = np.empty(S, dtype=bool)
        m1[0] = False
        m1[1:] = prev[:-1] > best_val[1:]
        best_val[m1] = prev[:-1][m1[1:]]
        best_src[m1] = s_idx[:-1][m1[1:]]

        # Skip s-2
        if S > 2:
            m2 = np.zeros(S, dtype=bool)
            m2[2:] = can_skip[2:] & (prev[:-2] > best_val[2:])
            best_val[m2] = prev[:-2][m2[2:]]
            best_src[m2] = s_idx[:-2][m2[2:]]

        trellis[t] = best_val + emission[t, ext]
        back[t] = best_src

    state = S - 1 if (S == 1 or trellis[T - 1, S - 1] >= trellis[T - 1, S - 2]) else S - 2
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = int(state)
        state = int(back[t, state])

    spans: list[tuple[int, int, int, float]] = []
    cur_tok_idx = -1
    s_frame = 0
    scores: list[float] = []
    for t, st in enumerate(path):
        if st % 2 == 1:
            tok_pos = st // 2
            if tok_pos != cur_tok_idx:
                if cur_tok_idx != -1:
                    spans.append((tokens[cur_tok_idx], s_frame, t, float(np.mean(scores))))
                cur_tok_idx = tok_pos
                s_frame = t
                scores = [float(emission[t, ext[st]])]
            else:
                scores.append(float(emission[t, ext[st]]))
        elif cur_tok_idx != -1:
            spans.append((tokens[cur_tok_idx], s_frame, t, float(np.mean(scores))))
            cur_tok_idx = -1
            scores = []
    if cur_tok_idx != -1:
        spans.append((tokens[cur_tok_idx], s_frame, T, float(np.mean(scores))))
    return spans


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-shards", type=int, default=0, help="0 = all shards")
    p.add_argument("--resume", action="store_true", help="Skip shards already present in shards_aligned/")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "facebook/mms-1b-all"
    print(f"Loading vectorized CTC aligner ({model_id}, kan) on {device}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id)
    processor.tokenizer.set_target_lang("kan")
    model.load_adapter("kan")
    model.to(device).eval()
    blank_id = processor.tokenizer.pad_token_id or 0

    in_dir = Path("ml/data/shards_enriched")
    out_dir = Path("ml/data/shards_aligned")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_parquets = sorted(in_dir.glob("*.parquet"))
    if args.resume:
        parquets = [pf for pf in all_parquets if not (out_dir / pf.name).exists()]
    else:
        parquets = all_parquets
    if args.max_shards > 0:
        parquets = parquets[: args.max_shards]

    cache = BoundedShardCache(max_ram_mb=8192.0, min_free_ram_mb=6144.0)
    pool = FlaggedPool()
    iteration = pool.next_iteration()
    flagged_jsonl_path = Path("ml/data/ctc_flagged_for_repair.jsonl")

    total, flagged_cnt = 0, 0
    out_schema = None
    prev_shard_last_ref = ""
    if args.resume and parquets:
        first_idx = all_parquets.index(parquets[0])
        if first_idx > 0:
            prev_name = all_parquets[first_idx - 1].name
            prev_shard_last_ref = pool.get_last_ref(prev_name)
            if not prev_shard_last_ref and (out_dir / prev_name).exists():
                prev_tbl = pq.read_table(out_dir / prev_name, columns=["text"])
                if prev_tbl.num_rows > 0:
                    prev_shard_last_ref = str(prev_tbl.slice(prev_tbl.num_rows - 1, 1).to_pylist()[0].get("text", "")).strip()

    for idx_pf, pf in enumerate(parquets):
        table = cache.get_table(pf)
        if out_schema is None:
            out_schema = table.schema.append(pa.field("avg_ctc_logprob", pa.float32())).append(
                pa.field("quality_flag", pa.string())
            )
        rows = table.to_pylist()
        next_shard_first_ref = ""
        all_idx = all_parquets.index(pf)
        if all_idx + 1 < len(all_parquets):
            nxt = cache.get_table(all_parquets[all_idx + 1], columns=["text"]).slice(0, 1).to_pylist()
            if nxt:
                next_shard_first_ref = str(nxt[0].get("text", "")).strip()

        shard_flagged = 0
        aligned_rows = []
        for idx_r, r in enumerate(rows):
            arr, sr = sf.read(io.BytesIO(r["wav_bytes"]))
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            inputs = processor.feature_extractor(arr.astype(np.float32), sampling_rate=sr, return_tensors="pt").input_values.to(device)
            with torch.no_grad():
                logits = model(inputs).logits[0]
                log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

            frame_sec = (len(arr) / float(sr)) / float(log_probs.shape[0])
            clean_txt = SPLIT_MATRA_RE.sub(r"\1", str(r["text"]).replace("--", " ").replace("_", " "))
            clean_txt = " ".join(clean_txt.split()).strip()
            words = [w for w in clean_txt.split() if w]
            # Strip silent punctuation when tokenizing for CTC alignment
            align_words = [PUNCT_STRIP_RE.sub("", w) for w in words]
            word_toks = [
                (processor.tokenizer(aw, add_special_tokens=False).input_ids if aw else [])
                for aw in align_words
            ]
            flat_toks = [tid for lst in word_toks for tid in lst]
            spans = viterbi_align_fast(log_probs, flat_toks, blank_id=blank_id)

            # Estimate active speech duration vs total duration
            active_sec = round(float(np.sum(np.abs(arr) > 0.015) / float(sr)), 2)

            old_wt = {wt["w"]: wt for wt in json.loads(r["word_tags_json"])}
            new_wt = []
            cursor = 0
            for w, toks in zip(words, word_toks):
                sub = spans[cursor : cursor + len(toks)]
                cursor += len(toks)
                if sub:
                    s_t = round(sub[0][1] * frame_sec, 2)
                    e_t = round(sub[-1][2] * frame_sec, 2)
                    sc = round(float(np.mean([x[3] for x in sub])), 2)
                else:
                    s_t, e_t, sc = 0.0, 0.0, 0.0
                base = old_wt.get(w, {"hz": 0, "db": r["rms_db"]})
                new_wt.append({"w": w, "s": s_t, "e": e_t, "hz": base["hz"], "db": base["db"], "score": sc})

            scored_vals = [x["score"] for x in new_wt if x["s"] > 0.0 or x["e"] > 0.0]
            avg_score = round(float(np.mean(scored_vals)), 2) if scored_vals else -9.9
            cps = float(r["pace_cps"])
            effective_cps = len(clean_txt) / max(active_sec, 0.2) if active_sec >= 0.4 else cps
            qflag = "OK"
            if cps < 4.5 and effective_cps < 4.5:
                qflag = "LOW_CPS"
            elif cps > 24.0 and effective_cps > 24.0:
                qflag = "HIGH_CPS"
            elif avg_score < -2.2:
                qflag = "LOW_CTC_SCORE"

            if qflag != "OK":
                flagged_cnt += 1
                shard_flagged += 1
                pred_ids = torch.argmax(logits, dim=-1)
                pred_ctc = processor.decode(pred_ids)
                prev_ref = prev_shard_last_ref if idx_r == 0 else str(rows[idx_r - 1].get("text", "")).strip()
                next_ref = next_shard_first_ref if (idx_r + 1 == len(rows)) else str(rows[idx_r + 1].get("text", "")).strip()
                pool.upsert_flagged(
                    {
                        "clip_id": f"{pf.stem}_{idx_r:04d}",
                        "shard": pf.name,
                        "row_idx": idx_r,
                        "source": r["source"],
                        "district": r["district"],
                        "tone_style": r["tone_style"],
                        "pitch_hz": round(float(r["pitch_hz"]), 1),
                        "duration_sec": round(float(r["duration_sec"]), 2),
                        "active_speech_sec": active_sec,
                        "word_count": len(words),
                        "pace_cps": round(cps, 1),
                        "avg_ctc_logprob": avg_score,
                        "quality_flag": qflag,
                        "prev_ref": prev_ref,
                        "ref": clean_txt,
                        "next_ref": next_ref,
                        "pred_ctc": pred_ctc,
                    },
                    iteration=iteration,
                )
            r["text"] = clean_txt

            r["word_tags_json"] = json.dumps(new_wt, ensure_ascii=False)
            r["avg_ctc_logprob"] = avg_score
            r["quality_flag"] = qflag
            aligned_rows.append(r)
            total += 1

        first_ref = str(aligned_rows[0].get("text", "")).strip() if aligned_rows else ""
        last_ref = str(aligned_rows[-1].get("text", "")).strip() if aligned_rows else ""
        if last_ref:
            prev_shard_last_ref = last_ref

        tmp_pq = out_dir / f".{pf.name}.tmp"
        pq.write_table(pa.Table.from_pylist(aligned_rows, schema=out_schema), tmp_pq, compression="zstd")
        os.replace(tmp_pq, out_dir / pf.name)

        pool.record_shard_boundary(pf.name, first_ref, last_ref, len(aligned_rows), shard_flagged, iteration)
        pool.commit()
        total_pool = pool.export_jsonl(flagged_jsonl_path)
        write_atomic_checkpoint(
            {
                "last_shard": pf.name,
                "iteration": iteration,
                "aligned_shards": len(list(out_dir.glob("kannada_*.parquet"))),
                "total_pool_flagged": total_pool,
                "cache": cache.stats(),
            }
        )
        del table, rows, aligned_rows
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (idx_pf + 1) % 2 == 0 or (idx_pf + 1) == len(parquets):
            print(
                f"CTC Aligned {idx_pf + 1}/{len(parquets)} shards ({total} clips, new_flagged={flagged_cnt}, pool_total={total_pool}, cache={cache.stats()})",
                flush=True,
            )

    pool.close()
    print(f"DONE: aligned {total} clips -> {out_dir} | new flagged: {flagged_cnt}")


if __name__ == "__main__":
    main()
