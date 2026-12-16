"""Build an interactive audio + word-timestamp preview for rescued repairs + regional accents."""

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
RESCUE_REPORT = ROOT / "ml" / "data" / "v2_rescue_report.json"
OUT_DIR = ROOT / "ml" / "data" / "repair_preview"
CLIPS_DIR = OUT_DIR / "clips"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    rescue_data = json.loads(RESCUE_REPORT.read_text(encoding="utf-8"))
    picked: list[dict] = []
    for s in rescue_data.get("samples", []):
        stem, idx_str = s["id"].rsplit(":", 1)
        picked.append({
            "id": s["id"],
            "stem": stem,
            "idx": int(idx_str),
            "badge": "RESCUED",
            "why": f"ctc {s['ctc_before']} -> {s['ctc_after']}",
            "orig_text": s["orig_text"],
            "fixed_text": s["rescued_text"],
        })

    target_districts = [
        "Dakshina Kannada",
        "Udupi",
        "Mysore",
        "Mandya",
        "Gulbarga",
        "Bidar",
        "Dharwad",
        "Chamarajanagar",
    ]
    found_districts: set[str] = set()
    random.seed(7)
    for pf in sorted(SHARDS_DIR.glob("v2_combined_*.parquet")):
        if len(found_districts) >= len(target_districts):
            break
        tbl = pq.read_table(pf, columns=["source", "district", "text", "avg_ctc_logprob"])
        rows = tbl.to_pylist()
        for idx, r in enumerate(rows):
            d = (r["district"] or "").strip()
            if d in target_districts and d not in found_districts and float(r["avg_ctc_logprob"]) > -1.0:
                found_districts.add(d)
                picked.append({
                    "id": f"{pf.stem}:{idx}",
                    "stem": pf.stem,
                    "idx": idx,
                    "badge": "ACCENT",
                    "why": f"{d} ({r['source']})",
                    "orig_text": r["text"],
                    "fixed_text": r["text"],
                })
                if len(found_districts) >= len(target_districts):
                    break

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

    for item in picked:
        stem, idx = item["stem"], item["idx"]
        if stem not in shard_cache:
            shard_cache[stem] = pq.read_table(
                SHARDS_DIR / f"{stem}.parquet", columns=["source", "district", "wav_bytes", "duration_sec"]
            ).to_pylist()
        row = shard_cache[stem][idx]
        wav_bytes = row["wav_bytes"]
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
        words = [w for w in item["fixed_text"].split() if w]
        word_toks = [processor.tokenizer(w, add_special_tokens=False).input_ids for w in words]
        flat_toks = [tid for lst in word_toks for tid in lst]
        spans = viterbi_align(log_probs, flat_toks, blank_id=blank_id)

        word_tags = []
        cursor = 0
        for w, toks in zip(words, word_toks):
            sub = spans[cursor : cursor + len(toks)]
            cursor += len(toks)
            if sub:
                word_tags.append({"w": w, "s": round(sub[0][1] * frame_sec, 2), "e": round(sub[-1][2] * frame_sec, 2)})
            else:
                word_tags.append({"w": w, "s": 0.0, "e": 0.0})

        cards.append({
            "id": item["id"],
            "badge": item["badge"],
            "why": item["why"],
            "source": row["source"],
            "district": row["district"],
            "orig_text": item["orig_text"],
            "fixed_text": item["fixed_text"],
            "wav": f"clips/{wav_name}",
            "duration_sec": round(len(arr) / float(sr), 2),
            "word_tags": word_tags,
        })

    html = f"""<!doctype html>
<html lang="kn">
<head>
<meta charset="utf-8" />
<title>Mathadu Mallige v2 — Rescued Repairs & Regional Accents</title>
<style>
  body {{ font-family: system-ui, "Noto Sans Kannada", sans-serif; background: #0b1412; color: #e7f3ef; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 20px; color: #5ef2c8; }}
  p.sub {{ margin: 0 0 20px; color: #9ab8b0; font-size: 13px; }}
  .card {{ background: #111f1c; border: 1px solid #1f3832; border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
  .meta {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; font-size: 12px; color: #9ab8b0; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-weight: 600; font-size: 11px; }}
  .RESCUED {{ background: #103d31; color: #5ef2c8; border: 1px solid #247861; }}
  .ACCENT {{ background: #192d45; color: #8ec5ff; border: 1px solid #2e5685; }}
  audio {{ width: 100%; margin: 8px 0 12px; height: 36px; }}
  .diff {{ font-size: 14px; line-height: 1.6; margin-bottom: 10px; }}
  .old {{ color: #f5a3a9; }}
  .new {{ color: #8ff7d7; }}
  .words {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .w {{ background: #172b26; border: 1px solid #28473f; border-radius: 6px; padding: 4px 8px; cursor: pointer; font-size: 13px; }}
  .w small {{ color: #7ca399; font-size: 10px; margin-left: 4px; }}
  .w.active {{ background: #1e6b56; border-color: #5ef2c8; color: #ffffff; }}
  .w.changed {{ border-color: #f6c445; box-shadow: 0 0 0 1px rgba(246, 196, 69, 0.35); }}
  .hl-old {{ background: #5a1f26; color: #ffd6da; padding: 1px 5px; border-radius: 4px; text-decoration: line-through; }}
  .hl-new {{ background: #3b330c; color: #ffe27a; border: 1px solid #d4a62a; padding: 1px 5px; border-radius: 4px; font-weight: 700; }}
</style>
</head>
<body>
<h1>Mathadu Mallige v2 — Rescued Repairs &amp; Regional Accents ({len(cards)} Clips)</h1>
<p class="sub">Top 8 word-rescued repairs + 8 regional accents across Karnataka. Click any word pill to jump audio to its exact CTC timestamp.</p>
<div id="root"></div>
<script>
const CARDS = {json.dumps(cards, ensure_ascii=False)};
const root = document.getElementById("root");
function diffWords(oldStr, newStr) {{
  const a = oldStr.trim().split(/\\s+/), b = newStr.trim().split(/\\s+/);
  const m = a.length, n = b.length;
  const dp = Array.from({{length: m + 1}}, () => new Int32Array(n + 1));
  for (let i = m - 1; i >= 0; i--)
    for (let j = n - 1; j >= 0; j--)
      dp[i][j] = a[i] === b[j] ? 1 + dp[i + 1][j + 1] : Math.max(dp[i + 1][j], dp[i][j + 1]);
  let i = 0, j = 0;
  const oldHtml = [], newHtml = [], changedNew = new Set();
  while (i < m && j < n) {{
    if (a[i] === b[j]) {{
      oldHtml.push(a[i]); newHtml.push(b[j]); i++; j++;
    }} else if (dp[i + 1][j] >= dp[i][j + 1]) {{
      oldHtml.push(`<span class="hl-old">${{a[i++]}}</span>`);
    }} else {{
      changedNew.add(j);
      newHtml.push(`<span class="hl-new">${{b[j++]}}</span>`);
    }}
  }}
  while (i < m) oldHtml.push(`<span class="hl-old">${{a[i++]}}</span>`);
  while (j < n) {{ changedNew.add(j); newHtml.push(`<span class="hl-new">${{b[j++]}}</span>`); }}
  return {{ oldHtml: oldHtml.join(" "), newHtml: newHtml.join(" "), changedNew }};
}}
CARDS.forEach((c, idx) => {{
  const card = document.createElement("div");
  card.className = "card";
  const showDiff = c.orig_text !== c.fixed_text;
  const d = showDiff ? diffWords(c.orig_text, c.fixed_text) : {{ oldHtml: "", newHtml: c.fixed_text, changedNew: new Set() }};
  card.innerHTML = `
    <div class="meta">
      <span class="badge ${{c.badge}}">${{c.badge}} · ${{c.why}}</span>
      <span><b>${{c.id}}</b></span>
      <span>${{c.source}} ${{c.district ? "· " + c.district : ""}}</span>
      <span>${{c.duration_sec}}s</span>
    </div>
    <audio id="aud-${{idx}}" controls preload="none" src="${{c.wav}}"></audio>
    ${{showDiff ? `<div class="diff"><div class="old"><b>OLD:</b> ${{d.oldHtml}}</div><div class="new"><b>RESCUED:</b> ${{d.newHtml}}</div></div>` : `<div class="diff"><div class="new">${{c.fixed_text}}</div></div>`}}
    <div class="words" id="words-${{idx}}"></div>
  `;
  root.appendChild(card);
  const aud = document.getElementById(`aud-${{idx}}`);
  const wbox = document.getElementById(`words-${{idx}}`);
  const pills = c.word_tags.map((wt, wi) => {{
    const btn = document.createElement("button");
    btn.className = d.changedNew.has(wi) ? "w changed" : "w";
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
    print(f"Built rescued+accent preview -> {OUT_DIR / 'index.html'} ({len(cards)} clips)", flush=True)


if __name__ == "__main__":
    main()
