"""Build an interactive audio + word-timestamp HTML preview for v2 repair spot-checking."""

from __future__ import annotations

import io
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

from ctc_align_kannada import viterbi_align

ROOT = Path(__file__).resolve().parent.parent
SHARDS_DIR = ROOT / "ml" / "data" / "shards_v2_aligned"
VERIFIED_JSONL = ROOT / "ml" / "data" / "v2_verified_repairs.jsonl"
OUT_DIR = ROOT / "ml" / "data" / "repair_preview"
CLIPS_DIR = OUT_DIR / "clips"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in VERIFIED_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    random.seed(42)
    picked: list[dict] = []
    for why in ("compound_orthography_lex", "lexicon_plus_ctc", "ctc_verified"):
        pool = [r for r in rows if r["decision"] == "ACCEPT" and r["why"] == why]
        picked.extend(random.sample(pool, min(4, len(pool))))
    rej_pool = [r for r in rows if r["decision"] == "REJECT"]
    picked.extend(random.sample(rej_pool, min(4, len(rej_pool))))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "facebook/mms-1b-all"
    processor = AutoProcessor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id)
    processor.tokenizer.set_target_lang("kan")
    model.load_adapter("kan")
    model.to(device).eval()
    blank_id = processor.tokenizer.pad_token_id or 0

    shard_cache: dict[str, list[dict]] = {}
    cards: list[dict] = []

    for r in picked:
        stem, idx_str = r["id"].rsplit(":", 1)
        idx = int(idx_str)
        if stem not in shard_cache:
            shard_cache[stem] = pq.read_table(SHARDS_DIR / f"{stem}.parquet", columns=["wav_bytes", "duration_sec"]).to_pylist()
        wav_bytes = shard_cache[stem][idx]["wav_bytes"]
        wav_name = f"{stem}_{idx}.wav"
        (CLIPS_DIR / wav_name).write_bytes(wav_bytes)

        arr, sr = sf.read(io.BytesIO(wav_bytes))
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        inputs = processor.feature_extractor(arr.astype(np.float32), sampling_rate=sr, return_tensors="pt").input_values.to(device)
        with torch.no_grad():
            logits = model(inputs).logits[0]
            log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

        frame_sec = (len(arr) / float(sr)) / float(log_probs.shape[0])
        target_text = r["fixed_text"] if r["decision"] == "ACCEPT" else r["orig_text"]
        words = [w for w in target_text.split() if w]
        word_toks = [processor.tokenizer(w, add_special_tokens=False).input_ids for w in words]
        flat_toks = [tid for lst in word_toks for tid in lst]
        spans = viterbi_align(log_probs, flat_toks, blank_id=blank_id)

        word_tags = []
        cursor = 0
        for w, toks in zip(words, word_toks):
            sub = spans[cursor : cursor + len(toks)]
            cursor += len(toks)
            if sub:
                word_tags.append({
                    "w": w,
                    "s": round(sub[0][1] * frame_sec, 2),
                    "e": round(sub[-1][2] * frame_sec, 2),
                })
            else:
                word_tags.append({"w": w, "s": 0.0, "e": 0.0})

        cards.append({
            **r,
            "wav": f"clips/{wav_name}",
            "duration_sec": round(len(arr) / float(sr), 2),
            "word_tags": word_tags,
        })

    html = f"""<!doctype html>
<html lang="kn">
<head>
<meta charset="utf-8" />
<title>Mathadu Mallige v2 — Audio & Timestamp Repair Spot-Check</title>
<style>
  body {{ font-family: system-ui, "Noto Sans Kannada", sans-serif; background: #0b1412; color: #e7f3ef; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 20px; color: #5ef2c8; }}
  p.sub {{ margin: 0 0 20px; color: #9ab8b0; font-size: 13px; }}
  .card {{ background: #111f1c; border: 1px solid #1f3832; border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
  .meta {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; font-size: 12px; color: #9ab8b0; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-weight: 600; font-size: 11px; }}
  .ACCEPT {{ background: #103d31; color: #5ef2c8; border: 1px solid #247861; }}
  .REJECT {{ background: #3d161b; color: #ff8b94; border: 1px solid #7d2c36; }}
  audio {{ width: 100%; margin: 8px 0 12px; height: 36px; }}
  .diff {{ font-size: 14px; line-height: 1.6; margin-bottom: 10px; }}
  .old {{ color: #f5a3a9; }}
  .new {{ color: #8ff7d7; }}
  .words {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .w {{ background: #172b26; border: 1px solid #28473f; border-radius: 6px; padding: 4px 8px; cursor: pointer; font-size: 13px; }}
  .w small {{ color: #7ca399; font-size: 10px; margin-left: 4px; }}
  .w.active {{ background: #1e6b56; border-color: #5ef2c8; color: #ffffff; }}
</style>
</head>
<body>
<h1>Mathadu Mallige v2 — Audio &amp; Word-Timestamp Spot-Check (16 Clips)</h1>
<p class="sub">Click any word pill to jump audio to that exact CTC timestamp; words highlight live during playback.</p>
<div id="root"></div>
<script>
const CARDS = {json.dumps(cards, ensure_ascii=False)};
const root = document.getElementById("root");
CARDS.forEach((c, idx) => {{
  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `
    <div class="meta">
      <span class="badge ${{c.decision}}">${{c.decision}} · ${{c.why}}</span>
      <span><b>${{c.id}}</b></span>
      <span>${{c.source}} ${{c.district ? "· " + c.district : ""}}</span>
      <span>${{c.duration_sec}}s</span>
      <span>CTC: ${{c.ctc_orig}} → ${{c.ctc_fixed}}</span>
      <span>Lex: ${{c.lex_orig}} → ${{c.lex_fixed}}</span>
    </div>
    <audio id="aud-${{idx}}" controls preload="none" src="${{c.wav}}"></audio>
    <div class="diff">
      <div class="old"><b>OLD:</b> ${{c.orig_text}}</div>
      <div class="new"><b>NEW:</b> ${{c.fixed_text}}</div>
    </div>
    <div class="words" id="words-${{idx}}"></div>
  `;
  root.appendChild(card);
  const aud = document.getElementById(`aud-${{idx}}`);
  const wbox = document.getElementById(`words-${{idx}}`);
  const pills = c.word_tags.map((wt) => {{
    const btn = document.createElement("button");
    btn.className = "w";
    btn.innerHTML = `${{wt.w}}<small>${{wt.s.toFixed(2)}}s</small>`;
    btn.onclick = () => {{ aud.currentTime = wt.s; aud.play(); }};
    wbox.appendChild(btn);
    return {{ btn, s: wt.s, e: wt.e }};
  }});
  aud.addEventListener("timeupdate", () => {{
    const t = aud.currentTime;
    pills.forEach((p) => {{
      p.btn.classList.toggle("active", t >= p.s && t <= Math.max(p.e, p.s + 0.15));
    }});
  }});
}});
</script>
</body>
</html>"""
    (OUT_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"Built preview -> {OUT_DIR / 'index.html'} ({len(cards)} clips)", flush=True)


if __name__ == "__main__":
    main()
