"""Build an interactive HTML preview of enriched Kannada clips with live word-level subtitle highlighting.

Removes old `ml/data/multi_accent_bench/review_bench.html` and writes 12 diverse normalized
WAVs + `ml/data/enriched_preview/index.html` showing all enrichment tags and live synced subtitles.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    old_html = Path("ml/data/multi_accent_bench/review_bench.html")
    if old_html.exists():
        old_html.unlink()

    preview_dir = Path("ml/data/enriched_preview")
    wav_dir = preview_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Pick 5 vaani + 5 indicvoices + 1 fleurs + 1 shrutilipi (mostly conversational/regional)
    quotas = {"vaani": 5, "indicvoices": 5, "fleurs": 1, "shrutilipi": 1}
    got = {"vaani": 0, "indicvoices": 0, "fleurs": 0, "shrutilipi": 0}
    picked = []
    seen_dists = set()
    for pf_name in ["kannada_0020.parquet", "kannada_0025.parquet", "kannada_0030.parquet", "kannada_0001.parquet"]:
        pf = Path("ml/data/shards_enriched") / pf_name
        if not pf.exists():
            continue
        for r in pq.read_table(pf).to_pylist():
            src = r["source"]
            if got.get(src, 0) >= quotas.get(src, 0):
                continue
            dist = r.get("district") or ""
            if dist and dist in seen_dists and len(seen_dists) < 8:
                continue
            seen_dists.add(dist)
            got[src] += 1
            idx = len(picked)
            wav_name = f"clip_{idx:02d}_{r['source']}.wav"
            (wav_dir / wav_name).write_bytes(r["wav_bytes"])
            picked.append(
                {
                    "id": idx + 1,
                    "wav": f"wavs/{wav_name}",
                    "source": r["source"],
                    "district": r["district"] or "Formal",
                    "text": r["text"],
                    "duration_sec": round(float(r["duration_sec"]), 2),
                    "rms_db": round(float(r["rms_db"]), 1),
                    "pitch_hz": round(float(r["pitch_hz"]), 1),
                    "pitch_std_hz": round(float(r["pitch_std_hz"]), 1),
                    "voice_register": r["voice_register"],
                    "tone_style": r["tone_style"],
                    "multi_speaker_cue": bool(r["multi_speaker_cue"]),
                    "pace_cps": round(float(r["pace_cps"]), 1),
                    "pace_band": r["pace_band"],
                    "domain_tag": r["domain_tag"],
                    "register_tag": r["register_tag"],
                    "word_tags": json.loads(r["word_tags_json"]),
                }
            )
            if len(picked) >= 12:
                break
        if len(picked) >= 12:
            break

    data_json = json.dumps(picked, ensure_ascii=False)
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Mathadu Mallige — Enriched Audio & Live Subtitle Tags ({len(picked)} Clips)</title>
<style>
  body {{ font-family: system-ui, "Noto Sans Kannada", sans-serif; max-width: 980px; margin: 24px auto; padding: 0 16px; background: #0b1120; color: #e2e8f0; }}
  h1 {{ font-size: 20px; margin-bottom: 4px; }}
  .note {{ font-size: 13px; color: #94a3b8; margin-bottom: 18px; }}
  .card {{ background: #162032; border: 1px solid #293548; border-radius: 12px; padding: 14px 16px; margin: 14px 0; }}
  .meta {{ font-size: 13px; color: #94a3b8; margin-bottom: 8px; }}
  .tags {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 10px; }}
  .pill {{ font-size: 12px; padding: 3px 9px; border-radius: 999px; background: #0b1120; border: 1px solid #3b4b63; color: #cbd5e1; }}
  .pill.hi {{ border-color: #14b8a6; color: #5eead4; }}
  .pill.warn {{ border-color: #f59e0b; color: #fcd34d; }}
  audio {{ width: 100%; margin: 6px 0 10px; }}
  .subs {{ line-height: 2.0; font-size: 17px; background: #0b1120; padding: 10px 12px; border-radius: 8px; border: 1px solid #293548; }}
  .w {{ display: inline-block; padding: 1px 5px; margin: 1px 2px; border-radius: 5px; transition: background 0.1s; }}
  .w.active {{ background: #0d9488; color: #ffffff; }}
  .w small {{ font-size: 10px; color: #94a3b8; display: block; line-height: 1.1; }}
  .w.active small {{ color: #ccfbf1; }}
</style>
</head>
<body>
<h1>Mathadu Mallige — Enriched Audio & Subtitle Preview ({len(picked)} Clips)</h1>
<div class="note">Audio is RMS-normalized. Word timestamps below are active-speech proportional estimates (approximate, not forced neural alignment) so you can inspect how accurate they feel as the audio plays.</div>
<div id="root"></div>
<script>
const CLIPS = {data_json};
const root = document.getElementById("root");
root.innerHTML = CLIPS.map((c, idx) => `
  <div class="card">
    <div class="meta">#${{c.id}} · <b>${{c.source}}</b> · District: <b>${{c.district}}</b> · ${{c.duration_sec}}s</div>
    <div class="tags">
      <span class="pill hi">Orig RMS: ${{c.rms_db}} dB (Normalized)</span>
      <span class="pill">Pitch: ${{c.pitch_hz}} Hz (${{c.voice_register}})</span>
      <span class="pill">Tone: ${{c.tone_style}} (std=${{c.pitch_std_hz}} Hz)</span>
      <span class="pill">Pace: ${{c.pace_cps}} c/s (${{c.pace_band}})</span>
      <span class="pill hi">Domain: ${{c.domain_tag}}</span>
      <span class="pill">Register: ${{c.register_tag}}</span>
      ${{c.multi_speaker_cue ? '<span class="pill warn">Multi-Speaker / Pitch-Jump Cue</span>' : ''}}
    </div>
    <audio id="aud_${{idx}}" controls src="${{c.wav}}" ontimeupdate="syncSubs(${{idx}})"></audio>
    <div class="subs" id="subs_${{idx}}">
      ${{c.word_tags.map((wt, wi) => `<span class="w" id="w_${{idx}}_${{wi}}">${{wt.w}}<small>${{wt.s}}–${{wt.e}}s · ${{wt.hz}}Hz</small></span>`).join(" ")}}
    </div>
  </div>
`).join("");

function syncSubs(idx) {{
  const t = document.getElementById("aud_" + idx).currentTime;
  const words = CLIPS[idx].word_tags;
  for (let i = 0; i < words.length; i++) {{
    const el = document.getElementById(`w_${{idx}}_${{i}}`);
    if (t >= words[i].s && t <= words[i].e) el.classList.add("active");
    else el.classList.remove("active");
  }}
}}
</script>
</body>
</html>"""
    out_html = preview_dir / "index.html"
    out_html.write_text(html_doc, encoding="utf-8")
    print(f"Created {out_html} with {len(picked)} clips; removed old review_bench.html={not old_html.exists()}")


if __name__ == "__main__":
    main()
