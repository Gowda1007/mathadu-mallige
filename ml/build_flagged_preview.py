"""Build fast interactive HTML review UI for all CTC-flagged & auto-revived clips.

Features:
- Dedicated `Auto-Revived` tab first (plus `All`, `Extreme < -3.0`, `Borderline`, `CPS`, `Unreviewed`)
- Side-by-side `prev_ref`, `REF` (clickable words to flag + Shift+Click to seek audio to timestamp),
  `PRED_CTC` (MMS-1b acoustic decode), `next_ref`, and `phonetic_sim` / `lexicon_cov` badges
- Keyboard shortcuts (`Space` play/pause, `J`/`K` next/prev, `1` Keep Dialect + next,
  `2` Mismatch + next, `3` Edit, `R` replay) + 50-clip pagination for zero browser lag
"""

import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from shard_cache import BoundedShardCache, FlaggedPool

ROOT = Path(__file__).resolve().parent
ALIGNED_DIR = ROOT / "data" / "shards_aligned"
FLAGGED_JSONL = ROOT / "data" / "ctc_flagged_for_repair.jsonl"
OUT_DIR = ROOT / "data" / "flagged_preview"
WAV_DIR = OUT_DIR / "wavs"


def normalize_audio(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes and peak-normalize to float32 [-0.95, 0.95]."""
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 1e-6:
        audio = audio * (0.95 / peak)
    return audio, sr


def load_flagged_lookup() -> dict[tuple[str, str], dict]:
    """Load pred_ctc, prev_ref, next_ref, and active_speech_sec metadata."""
    lookup: dict[tuple[str, str], dict] = {}
    if not FLAGGED_JSONL.exists():
        return lookup
    with FLAGGED_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (row.get("shard", ""), row.get("ref", ""))
            lookup[key] = row
    return lookup


def build_clips() -> tuple[list[dict], Counter]:
    """Extract all flagged rows from shards_aligned and export normalized WAVs if needed."""
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    flagged_lookup = load_flagged_lookup()
    pool_rows: dict[str, dict] = {}
    if Path("ml/data/flagged_pool.db").exists():
        pool = FlaggedPool()
        for r in pool.conn.execute("SELECT * FROM flagged_clips").fetchall():
            pool_rows[str(r["clip_id"])] = dict(r)
        pool.close()

    cache = BoundedShardCache(max_ram_mb=8192.0, min_free_ram_mb=6144.0)
    clips: list[dict] = []
    flag_counts: Counter = Counter()

    shard_paths = sorted(ALIGNED_DIR.glob("kannada_*.parquet"))
    for shard_path in shard_paths:
        table = cache.get_table(shard_path)
        cols = table.column_names
        rows = table.to_pylist()
        for row_idx, row in enumerate(rows):
            flag = row.get("quality_flag") or "OK"
            if flag == "OK":
                continue

            flag_counts[flag] += 1
            text = row.get("text", "")
            meta = flagged_lookup.get((shard_path.name, text), {})
            clip_id = f"{shard_path.stem}_{row_idx:04d}"
            p_info = pool_rows.get(clip_id, {})

            wav_name = f"{clip_id}.wav"
            wav_path = WAV_DIR / wav_name
            if not wav_path.exists():
                audio, sr = normalize_audio(row["wav_bytes"])
                sf.write(wav_path, audio, sr)

            word_tags = []
            raw_tags = row.get("word_tags_json")
            if raw_tags:
                try:
                    word_tags = json.loads(raw_tags)
                except json.JSONDecodeError:
                    word_tags = []

            # Normalize word tag keys to {word, start, end, score}
            norm_words = []
            for wt in word_tags if "word_tags_json" in cols else []:
                norm_words.append({
                    "word": wt.get("w", wt.get("word", "")),
                    "start": wt.get("s", wt.get("start", 0.0)),
                    "end": wt.get("e", wt.get("end", 0.0)),
                    "score": wt.get("score", 0.0),
                })

            consensus_obj = {}
            if p_info.get("ai_consensus"):
                try:
                    consensus_obj = json.loads(p_info["ai_consensus"])
                except json.JSONDecodeError:
                    consensus_obj = {}

            ctc_score = float(row.get("avg_ctc_logprob") or 0.0)
            clips.append({
                "id": clip_id,
                "shard": shard_path.name,
                "iteration": int(p_info.get("iteration") or 1),
                "wav": f"wavs/{wav_name}",
                "source": row.get("source", ""),
                "district": row.get("district", ""),
                "tone_style": row.get("tone_style", ""),
                "pitch_hz": round(float(row.get("pitch_hz") or 0.0), 1),
                "duration_sec": round(float(row.get("duration_sec") or 0.0), 2),
                "active_speech_sec": round(
                    float(p_info.get("active_speech_sec") or meta.get("active_speech_sec") or row.get("duration_sec") or 0.0), 2
                ),
                "pace_cps": round(float(row.get("pace_cps") or 0.0), 2),
                "avg_ctc_logprob": round(ctc_score, 3),
                "quality_flag": flag,
                "prev_ref": p_info.get("prev_ref") or meta.get("prev_ref") or "",
                "ref": text,
                "next_ref": p_info.get("next_ref") or meta.get("next_ref") or "",
                "pred_ctc": p_info.get("pred_ctc") or meta.get("pred_ctc") or "",
                "ai_action": p_info.get("ai_action") or "",
                "ai_fixed_ref": p_info.get("ai_fixed_ref") or "",
                "whisper_text": consensus_obj.get("whisper_text", ""),
                "revived_by": consensus_obj.get("revived_by", ""),
                "phonetic_sim": consensus_obj.get("phonetic_sim"),
                "lexicon_cov": consensus_obj.get("lexicon_cov"),
                "words": norm_words,
            })

    # Worst CTC mismatches first
    clips.sort(key=lambda c: (c["avg_ctc_logprob"], -c["duration_sec"]))
    return clips, flag_counts


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="kn">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Mathadu Mallige — Fast Audit UI (__TOTAL__ clips)</title>
  <style>
    :root {
      --bg: #0f1117;
      --card: #181b24;
      --border: #2a2f3d;
      --text: #e8ecf4;
      --muted: #9aa3b2;
      --accent: #38bdf8;
      --danger: #f87171;
      --warn: #fbbf24;
      --ok: #34d399;
      --pill: #232836;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 18px 24px 60px;
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .header, .controls, .pager {
      max-width: 1180px;
      margin: 0 auto 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
    }
    .header { border-bottom: 1px solid var(--border); padding-bottom: 12px; }
    h1 { margin: 0; font-size: 1.3rem; }
    .sub { color: var(--muted); font-size: 0.85rem; margin-top: 3px; }
    .shortcuts {
      max-width: 1180px;
      margin: 0 auto 14px;
      padding: 8px 12px;
      border-radius: 8px;
      background: #131722;
      border: 1px solid var(--border);
      font-size: 0.82rem;
      color: var(--muted);
    }
    kbd {
      background: #232836;
      border: 1px solid #394155;
      border-radius: 4px;
      padding: 1px 6px;
      color: var(--text);
      font-size: 0.78rem;
    }
    .tabs { display: flex; flex-wrap: wrap; gap: 6px; }
    button {
      background: var(--pill);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 11px;
      cursor: pointer;
      font-size: 0.83rem;
    }
    button:hover { border-color: var(--accent); }
    button.active { background: var(--accent); color: #081018; font-weight: 600; border-color: var(--accent); }
    button.btn-ok.selected { background: var(--ok); color: #052016; border-color: var(--ok); font-weight: 600; }
    button.btn-bad.selected { background: var(--danger); color: #240808; border-color: var(--danger); font-weight: 600; }
    input[type="search"] {
      background: var(--card);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 6px 12px;
      min-width: 240px;
      font-size: 0.86rem;
    }
    .list { max-width: 1180px; margin: 0 auto; display: grid; gap: 12px; }
    .card {
      background: var(--card);
      border: 2px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
    }
    .card.focused { border-color: var(--accent); box-shadow: 0 0 0 1px rgba(56,189,248,0.25); }
    .card-top { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; margin-bottom: 8px; }
    .badges { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    .badge {
      font-size: 0.75rem;
      padding: 2px 8px;
      border-radius: 999px;
      background: var(--pill);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .badge.danger { color: #fecaca; border-color: #7f1d1d; background: #3b1214; }
    .badge.warn { color: #fde68a; border-color: #78350f; background: #36200b; }
    .badge.ok { color: #a7f3d0; border-color: #065f46; background: #072c21; }
    .badge.info { color: #bae6fd; border-color: #0c4a6e; background: #0c2436; }
    audio { width: 100%; height: 36px; margin: 4px 0 10px; }
    .ctx-row { font-size: 0.82rem; color: var(--muted); margin-bottom: 6px; }
    .compare-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    @media (max-width: 820px) { .compare-grid { grid-template-columns: 1fr; } }
    .row-label { font-size: 0.73rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 4px; }
    .words-box, .pred-box {
      font-size: 1.04rem;
      background: #12151d;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 11px;
      min-height: 48px;
    }
    .pred-box { border-style: dashed; color: #cbd5e1; }
    .word {
      display: inline-block;
      padding: 1px 5px;
      border-radius: 4px;
      margin: 1px 2px;
      cursor: pointer;
      user-select: none;
    }
    .word:hover { background: #262d3d; }
    .word.active { background: var(--accent); color: #081018; font-weight: 600; }
    .word.low { border-bottom: 2px dotted var(--danger); }
    .word.flagged { background: #7f1d1d; color: #fecaca; outline: 1px solid var(--danger); }
    .word .ts { font-size: 0.68rem; color: var(--muted); margin-left: 3px; }
    .review-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; }
    .edit-input {
      flex: 1;
      min-width: 240px;
      background: #10131a;
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 0.9rem;
    }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Mathadu Mallige — Fast Transcript &amp; Dialect Audit</h1>
      <div class="sub">__TOTAL__ flagged clips | Reviewed: <strong id="reviewCount">0</strong></div>
    </div>
    <div style="display:flex; gap:8px;">
      <label style="font-size:0.84rem; display:flex; align-items:center; gap:5px;">
        <input type="checkbox" id="autoPlayChk" checked /> Auto-play on next
      </label>
      <button onclick="exportReviews()">Export Reviews JSON</button>
    </div>
  </div>

  <div class="shortcuts">
    Shortcuts: <kbd>Space</kbd> Play/Pause &bull; <kbd>J</kbd>/<kbd>K</kbd> Next/Prev &bull;
    <kbd>1</kbd> Keep Dialect &amp; Next &bull; <kbd>2</kbd> Mismatch &amp; Next &bull;
    <kbd>3</kbd> Focus Edit &bull; <kbd>R</kbd> Replay &bull;
    <strong>Click word</strong> to flag bad word &bull; <strong>Shift+Click word</strong> to seek audio to its timestamp
  </div>

  <div class="controls">
    <div class="tabs" id="tabs"></div>
    <input type="search" id="searchBox" placeholder="Search district, ref, pred_ctc, id..." oninput="page=0; renderList()" />
  </div>

  <div class="pager" id="pagerTop"></div>
  <div class="list" id="clipList"></div>
  <div class="pager" id="pagerBottom" style="margin-top:14px;"></div>

  <script>
    const CLIPS = __CLIPS_JSON__;
    const STORAGE_KEY = "mallige_flagged_reviews_v2";
    const PAGE_SIZE = 50;
    let reviews = {};
    try { reviews = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}"); } catch {}
    let activeTab = "RECHECK";
    let page = 0;
    let focusedVisibleIdx = 0;
    let currentFiltered = [];

    function categoryOf(c) {
      if (c.quality_flag.includes("CPS")) return "CPS";
      if (c.avg_ctc_logprob < -3.0) return "EXTREME";
      return "BORDERLINE";
    }

    function updateTabs() {
      const isRecheck = c => ["NEEDS_HUMAN_OR_AI_RECHECK", "REPAIRED_BETTER_CTC"].includes(c.ai_action) || c.ai_action === "REPAIRED_ALIGNED_OK" && false;
      const counts = {
        RECHECK: CLIPS.filter(c => ["NEEDS_HUMAN_OR_AI_RECHECK", "REPAIRED_BETTER_CTC"].includes(c.ai_action) || c.id === "kannada_0026_0422" || c.id === "kannada_0046_0345").length,
        REPAIRED: CLIPS.filter(c => c.ai_action === "REPAIRED_ALIGNED_OK").length,
        REVIVED: CLIPS.filter(c => c.revived_by === "phonetic_dialect_filter").length,
        UNREVIEWED: CLIPS.filter(c => !reviews[c.id]?.status).length,
        ALL: CLIPS.length,
        EXTREME: CLIPS.filter(c => categoryOf(c) === "EXTREME").length,
        BORDERLINE: CLIPS.filter(c => categoryOf(c) === "BORDERLINE").length,
        CPS: CLIPS.filter(c => categoryOf(c) === "CPS").length,
      };
      const defs = [
        ["RECHECK", `Needs Recheck (${counts.RECHECK})`],
        ["REPAIRED", `Whisper Repaired (${counts.REPAIRED})`],
        ["REVIVED", `Auto-Revived (${counts.REVIVED})`],
        ["UNREVIEWED", `Unreviewed (${counts.UNREVIEWED})`],
        ["ALL", `All Flagged (${counts.ALL})`],
        ["EXTREME", `Extreme < -3.0 (${counts.EXTREME})`],
        ["BORDERLINE", `Borderline (${counts.BORDERLINE})`],
        ["CPS", `CPS (${counts.CPS})`],
      ];
      document.getElementById("tabs").innerHTML = defs.map(([k, label]) =>
        `<button class="${activeTab === k ? "active" : ""}" onclick="setTab('${k}')">${label}</button>`
      ).join("");
    }

    function setTab(tab) {
      activeTab = tab;
      page = 0;
      focusedVisibleIdx = 0;
      updateTabs();
      renderList();
    }

    function esc(s) {
      return String(s || "").replace(/[&<>"']/g, m => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[m]));
    }

    function persist() {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(reviews));
      document.getElementById("reviewCount").textContent = Object.keys(reviews).length;
    }

    function saveReview(id, status, advance = false) {
      const prev = reviews[id] || {};
      reviews[id] = { ...prev, status };
      persist();
      updateTabs();
      if (advance) {
        const nextIdx = Math.min(focusedVisibleIdx + 1, Math.min(PAGE_SIZE, currentFiltered.length - page * PAGE_SIZE) - 1);
        focusedVisibleIdx = nextIdx;
        renderList(true);
      } else {
        renderList(false);
      }
    }

    function updateEdit(id, val) {
      const prev = reviews[id] || {};
      reviews[id] = { ...prev, status: prev.status || "EDITED", editedRef: val };
      persist();
    }

    function setEditFrom(id, idx, mode) {
      const c = CLIPS.find(x => x.id === id);
      const inp = document.getElementById(`edit-${idx}`);
      if (!c || !inp) return;
      let val = "";
      if (mode === "ref") val = c.ref || "";
      else if (mode === "whisper") val = c.whisper_text || "";
      else if (mode === "ctc") val = c.pred_ctc || "";
      else if (mode === "drop_clicked") {
        const flagged = new Set(reviews[id]?.flaggedWords || []);
        val = (c.words && c.words.length)
          ? c.words.filter((_, wi) => !flagged.has(wi)).map(w => w.word).join(" ")
          : (c.ref || "");
      }
      inp.value = val;
      updateEdit(id, val);
      inp.focus();
    }

    function toggleFlagWord(event, clipId, wordIdx, startSec, visibleIdx) {
      const audio = document.getElementById(`audio-${visibleIdx}`);
      if (event.shiftKey && audio && !Number.isNaN(startSec)) {
        audio.currentTime = Math.max(0, startSec - 0.1);
        audio.play();
        return;
      }
      const prev = reviews[clipId] || {};
      const arr = new Set(prev.flaggedWords || []);
      if (arr.has(wordIdx)) arr.delete(wordIdx); else arr.add(wordIdx);
      reviews[clipId] = { ...prev, flaggedWords: Array.from(arr).sort((a,b) => a - b) };
      persist();
      renderList(false);
    }

    function exportReviews() {
      const payload = Object.entries(reviews).map(([id, r]) => {
        const clip = CLIPS.find(c => c.id === id) || {};
        const badWords = (r.flaggedWords || []).map(wi => clip.words?.[wi]?.word).filter(Boolean);
        return { id, shard: clip.shard, ref: clip.ref, pred_ctc: clip.pred_ctc, badWords, ...r };
      });
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "flagged_reviewed.json";
      a.click();
    }

    function syncSubs(idx) {
      const audio = document.getElementById(`audio-${idx}`);
      const box = document.getElementById(`words-${idx}`);
      if (!audio || !box) return;
      const t = audio.currentTime;
      box.querySelectorAll(".word").forEach(el => {
        const s = parseFloat(el.dataset.start);
        const e = parseFloat(el.dataset.end);
        el.classList.toggle("active", !Number.isNaN(s) && t >= s && t <= e);
      });
    }

    function renderPager(total) {
      const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
      const html = `
        <div class="sub">Showing ${total ? page * PAGE_SIZE + 1 : 0}–${Math.min((page + 1) * PAGE_SIZE, total)} of ${total}</div>
        <div style="display:flex; gap:6px;">
          <button ${page === 0 ? "disabled" : ""} onclick="page--; focusedVisibleIdx=0; renderList()">&larr; Prev 50</button>
          <span class="badge">Page ${page + 1} / ${totalPages}</span>
          <button ${(page + 1) >= totalPages ? "disabled" : ""} onclick="page++; focusedVisibleIdx=0; renderList()">Next 50 &rarr;</button>
        </div>`;
      document.getElementById("pagerTop").innerHTML = html;
      document.getElementById("pagerBottom").innerHTML = html;
    }

    function focusCard(idx, autoPlay = false) {
      focusedVisibleIdx = idx;
      document.querySelectorAll(".card").forEach((el, i) => el.classList.toggle("focused", i === idx));
      const card = document.getElementById(`card-${idx}`);
      if (card) card.scrollIntoView({ block: "nearest" });
      if (autoPlay && document.getElementById("autoPlayChk").checked) {
        document.querySelectorAll("audio").forEach((a, i) => { if (i !== idx) a.pause(); });
        const audio = document.getElementById(`audio-${idx}`);
        if (audio) audio.play().catch(() => {});
      }
    }

    function renderList(autoPlayFocused = false) {
      const q = document.getElementById("searchBox").value.trim().toLowerCase();
      currentFiltered = CLIPS.filter(c => {
        if (activeTab === "RECHECK" && !(["NEEDS_HUMAN_OR_AI_RECHECK", "REPAIRED_BETTER_CTC"].includes(c.ai_action) || c.id === "kannada_0026_0422" || c.id === "kannada_0046_0345")) return false;
        else if (activeTab === "REPAIRED" && c.ai_action !== "REPAIRED_ALIGNED_OK") return false;
        else if (activeTab === "REVIVED" && c.revived_by !== "phonetic_dialect_filter") return false;
        else if (activeTab === "UNREVIEWED" && reviews[c.id]?.status) return false;
        else if (["EXTREME", "BORDERLINE", "CPS"].includes(activeTab) && categoryOf(c) !== activeTab) return false;
        if (!q) return true;
        return (c.id + " " + c.district + " " + c.ref + " " + c.pred_ctc + " " + c.quality_flag).toLowerCase().includes(q);
      });

      document.getElementById("reviewCount").textContent = Object.keys(reviews).length;
      renderPager(currentFiltered.length);

      const slice = currentFiltered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
      if (focusedVisibleIdx >= slice.length) focusedVisibleIdx = Math.max(0, slice.length - 1);

      document.getElementById("clipList").innerHTML = slice.map((c, idx) => {
        const rev = reviews[c.id] || {};
        const flaggedSet = new Set(rev.flaggedWords || []);
        const ctcClass = c.avg_ctc_logprob < -3.0 ? "danger" : "warn";
        const wordsHtml = (c.words && c.words.length)
          ? c.words.map((w, wi) => {
              const score = typeof w.score === "number" ? w.score.toFixed(2) : "";
              const lowCls = (typeof w.score === "number" && w.score < -3.0) ? "low" : "";
              const flagCls = flaggedSet.has(wi) ? "flagged" : "";
              const tsTxt = (typeof w.start === "number" && w.end > 0) ? `<span class="ts">${w.start.toFixed(1)}–${w.end.toFixed(1)}s</span>` : "";
              return `<span class="word ${lowCls} ${flagCls}" data-start="${w.start ?? ""}" data-end="${w.end ?? ""}" title="CTC: ${score} (${w.start ?? ""}s-${w.end ?? ""}s) | Click=Flag, Shift+Click=Seek" onclick="toggleFlagWord(event, '${c.id}', ${wi}, ${w.start ?? 0}, ${idx})">${esc(w.word)}${tsTxt}</span>`;
            }).join(" ")
          : esc(c.ref);

        return `
          <div class="card ${idx === focusedVisibleIdx ? "focused" : ""}" id="card-${idx}" onclick="focusedVisibleIdx=${idx}; document.querySelectorAll('.card').forEach((el,i)=>el.classList.toggle('focused',i===${idx}))">
            <div class="card-top">
              <div class="badges">
                <span class="badge ${ctcClass}">${esc(c.quality_flag)} | ctc=${c.avg_ctc_logprob}</span>
                <span class="badge info">${esc(c.district || "Unknown")} (${esc(c.source)})</span>
                <span class="badge">${esc(c.tone_style)} | ${c.pitch_hz} Hz</span>
                <span class="badge">active ${c.active_speech_sec}s / ${c.duration_sec}s | ${c.pace_cps} cps</span>
                <span class="badge">${esc(c.id)} (iter ${c.iteration})</span>
                ${c.revived_by ? `<span class="badge ok">Revived: psim=${c.phonetic_sim} | lex=${c.lexicon_cov}</span>` : ""}
              </div>
              <span class="badge">#${page * PAGE_SIZE + idx + 1}</span>
            </div>
            <audio id="audio-${idx}" controls preload="none" src="${esc(c.wav)}" ontimeupdate="syncSubs(${idx})"></audio>
            ${(c.prev_ref || c.next_ref) ? `<div class="ctx-row"><strong>Prev:</strong> ${esc(c.prev_ref || "—")} &nbsp;|&nbsp; <strong>Next:</strong> ${esc(c.next_ref || "—")}</div>` : ""}
            <div class="compare-grid">
              <div>
                <div class="row-label">REF (Click word to flag &bull; Shift+Click to seek timestamp)</div>
                <div class="words-box" id="words-${idx}">${wordsHtml}</div>
              </div>
              <div>
                <div class="row-label">PRED_CTC (MMS-1b Acoustic Decode)</div>
                <div class="pred-box">${esc(c.pred_ctc || "(not recorded)")}</div>
                ${c.whisper_text ? `<div class="row-label" style="margin-top:6px;">WHISPER (Kannada-Small)</div><div class="pred-box">${esc(c.whisper_text)}</div>` : ""}
              </div>
            </div>
            <div class="review-bar">
              <button class="btn-ok ${rev.status === "KEEP_DIALECT" ? "selected" : ""}" onclick="saveReview('${c.id}', 'KEEP_DIALECT', true)">[1] Keep Dialect</button>
              <button class="btn-bad ${rev.status === "MISMATCH" ? "selected" : ""}" onclick="saveReview('${c.id}', 'MISMATCH', true)">[2] Mismatch</button>
              <button onclick="setEditFrom('${c.id}', ${idx}, 'ref')">Copy REF</button>
              <button onclick="setEditFrom('${c.id}', ${idx}, 'drop_clicked')">Drop Clicked</button>
              ${c.whisper_text ? `<button onclick="setEditFrom('${c.id}', ${idx}, 'whisper')">Use Whisper</button>` : ""}
              ${c.pred_ctc ? `<button onclick="setEditFrom('${c.id}', ${idx}, 'ctc')">Use MMS_CTC</button>` : ""}
              <input id="edit-${idx}" class="edit-input" type="text" placeholder="[3] Optional corrected Kannada transcript..." value="${esc(rev.editedRef || c.ai_fixed_ref || "")}" onchange="updateEdit('${c.id}', this.value)" />
            </div>
          </div>`;
      }).join("");

      if (autoPlayFocused) focusCard(focusedVisibleIdx, true);
    }

    document.addEventListener("keydown", e => {
      if (["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) {
        if (e.key === "Escape") document.activeElement.blur();
        return;
      }
      const slice = currentFiltered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
      const cur = slice[focusedVisibleIdx];
      const audio = document.getElementById(`audio-${focusedVisibleIdx}`);
      if (e.code === "Space") {
        e.preventDefault();
        if (audio) { if (audio.paused) audio.play(); else audio.pause(); }
      } else if (e.key === "j" || e.key === "J" || e.key === "ArrowDown") {
        e.preventDefault();
        focusCard(Math.min(focusedVisibleIdx + 1, slice.length - 1), true);
      } else if (e.key === "k" || e.key === "K" || e.key === "ArrowUp") {
        e.preventDefault();
        focusCard(Math.max(focusedVisibleIdx - 1, 0), true);
      } else if (e.key === "r" || e.key === "R") {
        if (audio) { audio.currentTime = 0; audio.play(); }
      } else if ((e.key === "1" || e.key === "g" || e.key === "G") && cur) {
        saveReview(cur.id, "KEEP_DIALECT", true);
      } else if ((e.key === "2" || e.key === "x" || e.key === "X") && cur) {
        saveReview(cur.id, "MISMATCH", true);
      } else if (e.key === "3") {
        e.preventDefault();
        document.getElementById(`edit-${focusedVisibleIdx}`)?.focus();
      }
    });

    updateTabs();
    renderList(false);
  </script>
</body>
</html>
"""


def main() -> None:
    clips, flag_counts = build_clips()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html = (
        HTML_TEMPLATE
        .replace("__TOTAL__", str(len(clips)))
        .replace("__CLIPS_JSON__", json.dumps(clips, ensure_ascii=False))
    )
    out_html = OUT_DIR / "index.html"
    out_html.write_text(html, encoding="utf-8")

    print(f"Generated {out_html} with {len(clips)} flagged clips.")
    for flag, count in sorted(flag_counts.items()):
        print(f"  {flag}: {count}")


if __name__ == "__main__":
    main()
