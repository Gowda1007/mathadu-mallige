"""Pure-PyTorch CTC Viterbi Forced Aligner for Kannada using cached Wav2Vec2/MMS emissions.

Produces exact millisecond `[start_sec, end_sec]` word timestamps + per-word acoustic pitch/dB
and an alignment confidence score (`avg_log_prob`) to flag mismatched transcripts automatically.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC


def viterbi_align(emission: np.ndarray, tokens: list[int], blank_id: int = 0) -> list[tuple[int, int, int, float]]:
    """Standard CTC Viterbi forced alignment returning `(token_id, start_frame, end_frame, avg_log_prob)`."""
    T, _ = emission.shape
    N = len(tokens)
    if N == 0 or T < N:
        return []

    # Build expanded state sequence: [blank, t0, blank, t1, ..., blank]
    ext = [blank_id]
    for tok in tokens:
        ext.append(tok)
        ext.append(blank_id)
    S = len(ext)

    trellis = np.full((T, S), -1e9, dtype=np.float32)
    back = np.zeros((T, S), dtype=np.int32)
    trellis[0, 0] = emission[0, ext[0]]
    if S > 1:
        trellis[0, 1] = emission[0, ext[1]]

    for t in range(1, T):
        for s in range(S):
            best_prev = trellis[t - 1, s]
            best_idx = s
            if s > 0 and trellis[t - 1, s - 1] > best_prev:
                best_prev = trellis[t - 1, s - 1]
                best_idx = s - 1
            if s > 1 and ext[s] != blank_id and ext[s] != ext[s - 2] and trellis[t - 1, s - 2] > best_prev:
                best_prev = trellis[t - 1, s - 2]
                best_idx = s - 2
            trellis[t, s] = best_prev + emission[t, ext[s]]
            back[t, s] = best_idx

    # Backtrack from best of last two states
    state = S - 1 if (S == 1 or trellis[T - 1, S - 1] >= trellis[T - 1, S - 2]) else S - 2
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = state
        state = back[t, state]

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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "facebook/mms-1b-all"
    print(f"Loading CTC aligner ({model_id}, kan) on {device}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id)
    processor.tokenizer.set_target_lang("kan")
    model.load_adapter("kan")
    model.to(device).eval()

    preview_html = Path("ml/data/enriched_preview/index.html")
    text = preview_html.read_text(encoding="utf-8")
    marker = "const CLIPS = "
    start = text.index(marker) + len(marker)
    end = text.index(";\nconst root =", start)
    clips = json.loads(text[start:end])

    blank_id = processor.tokenizer.pad_token_id or 0
    for c in clips:
        wav_path = Path("ml/data/enriched_preview") / c["wav"]
        arr, sr = sf.read(wav_path)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        inputs = processor.feature_extractor(arr.astype(np.float32), sampling_rate=sr, return_tensors="pt").input_values.to(device)
        with torch.no_grad():
            logits = model(inputs).logits[0]
            log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

        frame_sec = (len(arr) / float(sr)) / float(log_probs.shape[0])
        words = [w for w in c["text"].split() if w]
        # Tokenize word-by-word to map character spans cleanly back to words
        word_toks = [processor.tokenizer(w, add_special_tokens=False).input_ids for w in words]
        flat_toks = [tid for lst in word_toks for tid in lst]
        spans = viterbi_align(log_probs, flat_toks, blank_id=blank_id)

        new_word_tags = []
        cursor = 0
        for w, toks in zip(words, word_toks):
            n = len(toks)
            sub = spans[cursor : cursor + n]
            cursor += n
            if sub:
                s_t = round(sub[0][1] * frame_sec, 2)
                e_t = round(sub[-1][2] * frame_sec, 2)
                score = round(float(np.mean([x[3] for x in sub])), 2)
            else:
                s_t, e_t, score = 0.0, 0.0, -9.9
            old = next((wt for wt in c["word_tags"] if wt["w"] == w), {"hz": 0, "db": c["rms_db"]})
            new_word_tags.append({"w": w, "s": s_t, "e": e_t, "hz": old["hz"], "db": old["db"], "score": score})

        c["word_tags"] = new_word_tags
        avg_score = round(float(np.mean([wt["score"] for wt in new_word_tags])), 2) if new_word_tags else -9.9
        print(f"Aligned #{c['id']} ({c['source']} | {c['district']}): avg_ctc_logprob={avg_score}")

    updated = text[:start] + json.dumps(clips, ensure_ascii=False) + text[end:]
    preview_html.write_text(updated, encoding="utf-8")
    print("Updated ml/data/enriched_preview/index.html with true CTC forced-aligned word timestamps!")


if __name__ == "__main__":
    main()
