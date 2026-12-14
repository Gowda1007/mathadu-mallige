"""Generate a standalone HTML audio + acoustic-tag review page for Kannada ASR clips.

Open `ml/data/multi_accent_bench/review_bench.html` in any browser to listen to clips,
inspect RMS volume, F0 pitch, speaking pace, district/Kanglish tags, and compare
Ground Truth vs. Whisper-Kannada vs. MMS-1b.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf


def estimate_pitch_hz(arr: np.ndarray, sr: int = 16000) -> float:
    frame_len, hop = int(0.03 * sr), int(0.015 * sr)
    min_lag, max_lag = sr // 360, sr // 70
    pitches = []
    for start in range(0, max(1, len(arr) - frame_len), hop):
        frame = arr[start : start + frame_len]
        if np.sqrt(np.mean(frame * frame)) < 0.015:
            continue
        frame = frame - np.mean(frame)
        corr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
        if corr[0] <= 1e-8:
            continue
        seg = corr[min_lag:max_lag]
        if len(seg) == 0:
            continue
        best = int(np.argmax(seg))
        if seg[best] / corr[0] > 0.35:
            pitches.append(sr / float(min_lag + best))
    return float(np.median(pitches)) if pitches else 0.0


def analyze_audio(wav_path: Path, text: str, duration_sec: float) -> dict:
    arr, sr = sf.read(wav_path)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = arr.astype(np.float32)
    rms = float(np.sqrt(np.mean(arr * arr)) + 1e-9)
    rms_db = round(20.0 * float(np.log10(rms)), 1)
    f0 = round(estimate_pitch_hz(arr, sr))
    pitch_band = "unknown" if f0 == 0 else ("low" if f0 < 145 else ("medium" if f0 < 210 else "high"))
    cps = round(len(text) / max(0.1, duration_sec), 1)
    pace_band = "slow" if cps < 9 else ("moderate" if cps <= 14 else "fast")
    return {
        "rms_db": rms_db,
        "low_vol": rms_db < -25.0,
        "pitch_hz": f0,
        "pitch_band": pitch_band,
        "cps": cps,
        "pace_band": pace_band,
    }


def main() -> None:
    bench_dir = Path("ml/data/multi_accent_bench")
    manifest = {
        (r["split"], r["district"], r["ref"]): r
        for r in (
            json.loads(l)
            for l in (bench_dir / "multi_accent_manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    failures = [
        json.loads(l)
        for l in (bench_dir / "hard_failures_top100.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    selected = []
    seen_wavs = set()
    for row in failures:
        if row["duration_sec"] < 1.5:
            continue
        m = manifest.get((row["split"], row["district"], row["ref"]))
        if not m:
            continue
        wav_path = Path(m["wav_path"])
        rel_wav = wav_path.relative_to(bench_dir).as_posix()
        if rel_wav in seen_wavs:
            continue
        seen_wavs.add(rel_wav)
        tags = analyze_audio(wav_path, row["ref"], float(row["duration_sec"]))
        selected.append({**row, **tags, "rel_wav": rel_wav})
        if len(selected) >= 50:
            break

    cards_json = json.dumps(selected, ensure_ascii=False)
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Mathadu Mallige — Audio, Acoustic Tags & Transcript Review ({len(selected)} Clips)</title>
<style>
  body {{ font-family: system-ui, "Noto Sans Kannada", sans-serif; max-width: 1020px; margin: 24px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }}
  .topbar {{ position: sticky; top: 0; background: #1e293b; padding: 12px 16px; border-radius: 10px; display: flex; justify-content: space-between; align-items: center; gap: 12px; z-index: 10; border: 1px solid #334155; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; margin: 14px 0; }}
  .meta {{ font-size: 13px; color: #94a3b8; margin-bottom: 8px; }}
  .tags {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 10px; }}
  .pill {{ font-size: 12px; padding: 3px 9px; border-radius: 999px; background: #0f172a; border: 1px solid #475569; color: #cbd5e1; }}
  .pill.warn {{ border-color: #f59e0b; color: #fcd34d; }}
  .pill.ok {{ border-color: #14b8a6; color: #5eead4; }}
  .pill.kanglish {{ border-color: #818cf8; color: #c7d2fe; }}
  audio {{ width: 100%; margin: 6px 0 10px; }}
  .pred {{ font-size: 13px; color: #cbd5e1; background: #0f172a; padding: 8px 10px; border-radius: 6px; margin: 6px 0; line-height: 1.5; }}
  textarea {{ width: 100%; box-sizing: border-box; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 8px; font-size: 15px; font-family: inherit; }}
  .actions {{ display: flex; gap: 8px; margin-top: 8px; flex-wrap: wrap; }}
  button {{ cursor: pointer; border: 1px solid #475569; background: #334155; color: #f8fafc; padding: 6px 12px; border-radius: 6px; font-size: 13px; }}
  button.active-good {{ background: #15803d; border-color: #22c55e; }}
  button.active-fix {{ background: #b45309; border-color: #f59e0b; }}
  button.active-bad {{ background: #b91c1c; border-color: #ef4444; }}
  .export {{ background: #0d9488; border-color: #14b8a6; font-weight: 600; }}
</style>
</head>
<body>
<div class="topbar">
  <div><strong>Mathadu Mallige — Audio + Acoustic Tags</strong> · <span id="stats">0 / {len(selected)} reviewed</span></div>
  <button class="export" onclick="exportReviewed()">Download reviewed_gold.json</button>
</div>
<div id="list"></div>
<script>
const ITEMS = {cards_json};
const state = JSON.parse(localStorage.getItem("mallige_review_v1") || "{{}}");

function save() {{
  localStorage.setItem("mallige_review_v1", JSON.stringify(state));
  document.getElementById("stats").textContent = `${{Object.keys(state).length}} / ${{ITEMS.length}} reviewed`;
}}

function setStatus(idx, status) {{
  const cur = state[idx] || {{ status, corrected_ref: document.getElementById("ref_" + idx).value }};
  cur.status = status;
  cur.corrected_ref = document.getElementById("ref_" + idx).value;
  state[idx] = cur;
  save();
  render();
}}

function onEdit(idx) {{
  const cur = state[idx] || {{ status: "fix", corrected_ref: "" }};
  cur.corrected_ref = document.getElementById("ref_" + idx).value;
  if (!cur.status) cur.status = "fix";
  state[idx] = cur;
  save();
}}

function exportReviewed() {{
  const out = ITEMS.map((it, i) => ({{
    ...it,
    review_status: state[i]?.status || "unreviewed",
    human_ref: state[i]?.corrected_ref ?? it.ref
  }}));
  const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "reviewed_gold.json";
  a.click();
}}

function render() {{
  const root = document.getElementById("list");
  root.innerHTML = ITEMS.map((it, i) => {{
    const st = state[i]?.status || "";
    const val = (state[i]?.corrected_ref ?? it.ref).replace(/</g, "&lt;");
    const volClass = it.low_vol ? "warn" : "ok";
    const volLabel = it.low_vol ? `RMS ${{it.rms_db}} dB (Low Vol -> Needs Norm)` : `RMS ${{it.rms_db}} dB`;
    const kanglishPill = it.ref_kanglish !== it.ref ? `<span class="pill kanglish">Kanglish: ${{(it.ref_kanglish || "").replace(/</g, "&lt;")}}</span>` : "";
    return `
      <div class="card">
        <div class="meta">#${{i + 1}} · <b>${{it.split}}</b> · District: <b>${{it.district || "-"}}</b> · ${{it.duration_sec.toFixed(2)}}s · Avg CER: ${{it.avg_cer}}</div>
        <div class="tags">
          <span class="pill ${{volClass}}">${{volLabel}}</span>
          <span class="pill">Pitch: ${{it.pitch_hz}} Hz (${{it.pitch_band}})</span>
          <span class="pill">Pace: ${{it.cps}} chars/s (${{it.pace_band}})</span>
          ${{kanglishPill}}
        </div>
        <audio controls preload="none" src="${{it.rel_wav}}"></audio>
        <label style="font-size:12px;color:#94a3b8;">Clean Kannada Subtitle / Reference (edit if needed):</label>
        <textarea id="ref_${{i}}" rows="2" oninput="onEdit(${{i}})">${{val}}</textarea>
        <div class="pred"><b>Whisper-kn-small:</b> ${{it.pred_whisper_kn.replace(/</g, "&lt;")}}<br/><b>MMS-1b:</b> ${{it.pred_mms.replace(/</g, "&lt;")}}</div>
        <div class="actions">
          <button class="${{st === 'good' ? 'active-good' : ''}}" onclick="setStatus(${{i}}, 'good')">Good Ref</button>
          <button class="${{st === 'fix' ? 'active-fix' : ''}}" onclick="setStatus(${{i}}, 'fix')">Fixed Ref</button>
          <button class="${{st === 'bad' ? 'active-bad' : ''}}" onclick="setStatus(${{i}}, 'bad')">Bad / Noisy Audio</button>
        </div>
      </div>`;
  }}).join("");
  save();
}}
render();
</script>
</body>
</html>"""
    out_html = bench_dir / "review_bench.html"
    out_html.write_text(page, encoding="utf-8")
    print(f"Generated {out_html} ({len(selected)} clips with acoustic tags)")


if __name__ == "__main__":
    main()
