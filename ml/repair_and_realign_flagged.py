"""Re-transcribe and re-align `NEEDS_SUBTITLE_REPAIR` / `WRONG_SUBTITLE_MISMATCH` clips.

Runs `vasista22/whisper-kannada-small` + `facebook/mms-1b-all` (`kan`) on GPU
for the flagged clips, compares `ref` vs `whisper_text` CTC alignment scores,
and writes repaired transcripts + fresh word timestamps back to `flagged_pool.db`
and `ml/data/repaired_manual_report.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, Wav2Vec2ForCTC

from align_and_audit_shards import PUNCT_STRIP_RE, SPLIT_MATRA_RE, viterbi_align_fast
from shard_cache import FlaggedPool

WAV_DIR = Path("ml/data/flagged_preview/wavs")


def clean_special(s: str) -> str:
    s = re.sub(r"<\|[^>]+\|>", "", s or "").replace("", "")
    return " ".join(s.split()).strip()


def score_text_ctc(model, processor, log_probs: np.ndarray, duration_sec: float, text: str, blank_id: int) -> tuple[float, list[dict]]:
    clean_txt = SPLIT_MATRA_RE.sub(r"\1", text.replace("--", " ").replace("_", " "))
    clean_txt = " ".join(clean_txt.split()).strip()
    words = [w for w in clean_txt.split() if w]
    align_words = [PUNCT_STRIP_RE.sub("", w) for w in words]
    word_toks = [
        (processor.tokenizer(aw, add_special_tokens=False).input_ids if aw else [])
        for aw in align_words
    ]
    flat_toks = [tid for lst in word_toks for tid in lst]
    spans = viterbi_align_fast(log_probs, flat_toks, blank_id=blank_id)
    frame_sec = duration_sec / float(log_probs.shape[0])

    wt = []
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
        wt.append({"w": w, "s": s_t, "e": e_t, "score": sc})
    scored = [x["score"] for x in wt if x["s"] > 0.0 or x["e"] > 0.0]
    avg = round(float(np.mean(scored)), 2) if scored else -9.9
    return avg, wt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--statuses", nargs="+", default=["NEEDS_SUBTITLE_REPAIR", "WRONG_SUBTITLE_MISMATCH"])
    p.add_argument("--include-unresolved", action="store_true", help="Run on all unresolved clips (ai_action & manual_status empty)")
    p.add_argument("--rescore-existing", action="store_true", help="Reuse whisper_text from repaired_manual_report.jsonl")
    p.add_argument("--limit", type=int, default=0, help="0 = all matching")
    args = p.parse_args()

    pool = FlaggedPool()
    if args.include_unresolved:
        q = """
            SELECT * FROM flagged_clips
            WHERE (ai_action IS NULL OR ai_action = '')
              AND (manual_status IS NULL OR manual_status = '')
            ORDER BY avg_ctc_logprob ASC
        """
        if args.limit > 0:
            q += f" LIMIT {int(args.limit)}"
        rows = pool.conn.execute(q).fetchall()
    else:
        placeholders = ",".join("?" for _ in args.statuses)
        rows = pool.conn.execute(
            f"SELECT * FROM flagged_clips WHERE manual_status IN ({placeholders}) ORDER BY avg_ctc_logprob ASC",
            tuple(args.statuses),
        ).fetchall()
    if not rows:
        print("No clips matching statuses:", args.statuses)
        pool.close()
        return

    cached_whisper: dict[str, str] = {}
    report_path = Path("ml/data/repaired_manual_report.jsonl")
    if args.rescore_existing and report_path.exists():
        for line in report_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cached_whisper[obj["clip_id"]] = clean_special(obj.get("whisper_text", ""))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Processing {len(rows)} clips on {device} (rescore={args.rescore_existing})...", flush=True)

    if not args.rescore_existing:
        w_id = "vasista22/whisper-kannada-small"
        w_proc = AutoProcessor.from_pretrained(w_id)
        w_model = AutoModelForSpeechSeq2Seq.from_pretrained(
            w_id, dtype=torch.float16 if device == "cuda" else torch.float32
        ).to(device).eval()
    else:
        w_proc = w_model = None

    m_id = "facebook/mms-1b-all"
    m_proc = AutoProcessor.from_pretrained(m_id)
    m_model = Wav2Vec2ForCTC.from_pretrained(m_id)
    m_proc.tokenizer.set_target_lang("kan")
    m_model.load_adapter("kan")
    m_model.to(device).eval()
    blank_id = m_proc.tokenizer.pad_token_id or 0

    report_path = Path("ml/data/repaired_unresolved_report.jsonl" if args.include_unresolved else "ml/data/repaired_manual_report.jsonl")
    improved_ok = 0
    improved_partial = 0
    still_needs_review = 0

    with report_path.open("w", encoding="utf-8") as rf:
        for idx_r, r in enumerate(rows, 1):
            cid = r["clip_id"]
            wav_path = WAV_DIR / f"{cid}.wav"
            if not wav_path.exists():
                continue
            arr, sr = sf.read(wav_path, dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            dur = len(arr) / float(sr)

            # 1. Whisper Kannada decode (or cached)
            if args.rescore_existing and cid in cached_whisper:
                whisper_txt = cached_whisper[cid]
            else:
                w_in = w_proc.feature_extractor(arr, sampling_rate=sr, return_tensors="pt").input_features.to(
                    device, dtype=torch.float16 if device == "cuda" else torch.float32
                )
                with torch.no_grad():
                    gen_ids = w_model.generate(w_in, max_new_tokens=160)
                whisper_txt = clean_special(w_proc.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0])

            # 2. MMS-1b CTC logits & candidate comparison
            m_in = m_proc.feature_extractor(arr, sampling_rate=sr, return_tensors="pt").input_values.to(device)
            with torch.no_grad():
                logits = m_model(m_in).logits[0]
                log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

            ref_txt = r["ref"] or ""
            pred_ctc = r["pred_ctc"] or ""
            ref_score, _ = score_text_ctc(m_model, m_proc, log_probs, dur, ref_txt, blank_id)

            # Length-guarded Whisper candidate (cannot drop >25% of spoken text)
            min_len = int(0.75 * max(len(ref_txt.replace(" ", "")), len(pred_ctc.replace(" ", ""))))
            whisper_ok_len = len(whisper_txt.replace(" ", "")) >= min_len and len(whisper_txt) > 0
            w_score, _ = score_text_ctc(m_model, m_proc, log_probs, dur, whisper_txt, blank_id) if whisper_ok_len else (-9.9, [])

            # Candidate: trimmed trailing 1-2 char news initial if present
            ref_words = ref_txt.split()
            trim_init_txt = " ".join(ref_words[:-1]).strip() if (len(ref_words) >= 3 and len(ref_words[-1]) <= 2) else ""
            ti_score, _ = score_text_ctc(m_model, m_proc, log_probs, dur, trim_init_txt, blank_id) if trim_init_txt else (-9.9, [])

            # Also test ref without clicked wrong_words if present
            no_bad_txt = ""
            if r["manual_ref"]:
                try:
                    bad_w = set(json.loads(r["manual_ref"]).get("wrong_words") or [])
                    if bad_w:
                        no_bad_txt = " ".join(w for w in ref_words if w not in bad_w).strip()
                except Exception:
                    pass
            nb_score, _ = score_text_ctc(m_model, m_proc, log_probs, dur, no_bad_txt, blank_id) if no_bad_txt else (-9.9, [])

            best_cand, best_score, best_src = ref_txt, ref_score, "ref"
            if nb_score > best_score + 0.15 and no_bad_txt:
                best_cand, best_score, best_src = no_bad_txt, nb_score, "trimmed_wrong_words"
            if ti_score > best_score + 0.20 and trim_init_txt:
                best_cand, best_score, best_src = trim_init_txt, ti_score, "trimmed_trailing_initial"
            if w_score > best_score + 0.15 and whisper_ok_len:
                best_cand, best_score, best_src = whisper_txt, w_score, "whisper"

            if best_src != "ref" and best_score >= -2.2:
                action = "REPAIRED_ALIGNED_OK"
                improved_ok += 1
            elif best_src != "ref" and best_score > ref_score + 0.25:
                action = "REPAIRED_BETTER_CTC"
                improved_partial += 1
            else:
                action = "NEEDS_HUMAN_OR_AI_RECHECK"
                still_needs_review += 1

            consensus = json.dumps(
                {
                    "best_src": best_src,
                    "best_score": best_score,
                    "whisper_text": whisper_txt,
                    "whisper_ctc": w_score,
                    "trimmed_init_ctc": ti_score,
                    "trimmed_ctc": nb_score,
                    "ref_ctc": ref_score,
                    "old_manual_status": r["manual_status"],
                },
                ensure_ascii=False,
            )
            pool.update_ai_review(cid, action, best_cand if best_src != "ref" else "", consensus)
            rf.write(
                json.dumps(
                    {
                        "clip_id": cid,
                        "district": r["district"],
                        "manual_status": r["manual_status"],
                        "action": action,
                        "best_src": best_src,
                        "ref": r["ref"],
                        "ref_ctc": ref_score,
                        "best_cand": best_cand,
                        "best_score": best_score,
                        "whisper_text": whisper_txt,
                        "whisper_ctc": w_score,
                        "pred_ctc": r["pred_ctc"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if idx_r % 100 == 0:
                pool.commit()
            if idx_r % 250 == 0 or idx_r == len(rows):
                print(
                    f"Progress {idx_r}/{len(rows)} | OK={improved_ok} | BETTER={improved_partial} | CHECK={still_needs_review}",
                    flush=True,
                )

    pool.commit()
    pool.close()
    print(
        f"DONE {len(rows)} clips | REPAIRED_ALIGNED_OK={improved_ok} | "
        f"REPAIRED_BETTER_CTC={improved_partial} | STILL_NEEDS_CHECK={still_needs_review} -> {report_path}"
    )


if __name__ == "__main__":
    main()
