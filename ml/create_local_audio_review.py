"""Prepare a small local ONNX inference and manual-label review page."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(r"C:\Users\Nithyananda\Desktop\mallige tts & asr")
OUT = ROOT / "ml" / "data" / "local_audio_review"
MODEL = ROOT / "ml" / "kaggle_output" / "export" / "kannada-asr-int8"
MANIFEST = DATA_ROOT / "manifests" / "openslr79_manifest.jsonl"
SCRAPED = DATA_ROOT / "scrape-audio" / "voice_process_experiments"
PYTHON = Path(r"C:\Users\Nithyananda\miniforge3\envs\kannada-ocr\python.exe")


def convert(ffmpeg: str, source: Path, dest: Path, *, start: float = 0.0, limit: float | None = None) -> None:
    cmd = [ffmpeg, "-y", "-v", "error"]
    if start > 0:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(source)]
    if limit is not None:
        cmd += ["-t", str(limit)]
    cmd += ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dest)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def select_open_slr() -> list[dict]:
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    picked: list[dict] = []
    for gender in ("female", "male"):
        group = [r for r in rows if r.get("gender") == gender and (DATA_ROOT / r["audio_path"]).is_file()]
        group.sort(key=lambda r: float(r.get("duration_s", 0)))
        if not group:
            continue
        # Pick four different duration bands so the sample isn't only short/easy clips.
        for fraction in (0.12, 0.38, 0.64, 0.90):
            row = group[min(len(group) - 1, round(fraction * (len(group) - 1)))]
            if row not in picked:
                picked.append(row)
    return picked


def select_scraped() -> list[Path]:
    found = []
    for folder in sorted((p for p in SCRAPED.iterdir() if p.is_dir()), key=lambda p: int(p.name) if p.name.isdigit() else 999):
        clips = sorted(folder.glob("*.mp3"), key=lambda p: p.name)
        if clips:
            found.append(clips[0])
        if len(found) == 3:
            break
    return found


def prepare_inputs(ffmpeg: str) -> Path:
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    clips: list[dict] = []
    for row in select_open_slr():
        source = DATA_ROOT / row["audio_path"]
        clip_id = str(row.get("utt_id") or source.stem)
        dest = OUT / "audio" / f"{clip_id}.wav"
        convert(ffmpeg, source, dest, limit=30)
        clips.append({
            "id": clip_id,
            "source": f"OpenSLR 79 · {row.get('gender', 'Kannada')} · supplied transcript",
            "audio_path": str(dest),
            "reference": str(row.get("text", "")).strip(),
            "duration_sec": min(float(row.get("duration_s", 0)), 30.0),
        })

    for index, source in enumerate(select_scraped(), 1):
        # These recordings are long; keep a short, listenable excerpt for this preview.
        clip_id = f"scraped_{index:02d}_{source.parent.name}_{source.stem}"
        dest = OUT / "audio" / f"{clip_id}.wav"
        convert(ffmpeg, source, dest, start=0, limit=20)
        clips.append({
            "id": clip_id,
            "source": "Open-web scraped audio · 20-second excerpt · label needed",
            "audio_path": str(dest),
            "reference": "",
            "duration_sec": 20.0,
        })

    manifest_path = OUT / "inference_input.jsonl"
    manifest_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in clips) + "\n", encoding="utf-8")
    return manifest_path


def render_page(results_path: Path) -> None:
    clips = json.loads(results_path.read_text(encoding="utf-8"))
    # Store only relative playable paths in the static page.
    for clip in clips:
        clip["audio"] = "audio/" + Path(clip["audio_path"]).name
    safe_json = json.dumps(clips, ensure_ascii=False).replace("</", "<\\/")
    page = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mathadu Mallige · Local audio review</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#121a2d;--line:#26334d;--muted:#9eacc5;--text:#edf3ff;--teal:#58e0c0;--orange:#ffba77;--red:#ff788b;--blue:#8eb8ff}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 80% 0,#14233b 0,transparent 36%),var(--bg);color:var(--text);font:15px/1.55 system-ui,"Noto Sans Kannada",sans-serif}
main{max-width:1100px;margin:0 auto;padding:38px 22px 80px}.eyebrow{color:var(--teal);font-size:12px;letter-spacing:.16em;text-transform:uppercase;font-weight:750}.head{display:flex;justify-content:space-between;align-items:end;gap:24px}.head h1{font-size:clamp(30px,5vw,48px);line-height:1.08;margin:10px 0}.head p{color:var(--muted);max-width:650px;margin:0}.mark{border:1px solid #28425a;background:#12233a;color:#b9d1ff;border-radius:999px;padding:9px 14px;white-space:nowrap}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:28px 0}.stat,.card{background:linear-gradient(145deg,#151f34,#101827);border:1px solid var(--line);border-radius:16px}.stat{padding:15px 17px}.stat b{display:block;font-size:25px}.stat span{color:var(--muted);font-size:12px}
.toolbar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:22px 0}.toolbar input,.toolbar select,.toolbar button{font:inherit;color:var(--text);background:#111b2d;border:1px solid var(--line);border-radius:10px;padding:10px 13px}.toolbar input{flex:1;min-width:220px}.toolbar button{cursor:pointer}.toolbar button.primary{background:var(--teal);color:#05231e;border-color:var(--teal);font-weight:750}.note{border-left:3px solid var(--orange);padding:10px 14px;margin:16px 0 24px;background:#171a22;color:#c7cde0;border-radius:0 10px 10px 0}.list{display:grid;gap:16px}.card{padding:19px}.row{display:flex;justify-content:space-between;align-items:center;gap:12px}.id{font-weight:760;font-size:18px;overflow-wrap:anywhere}.source{color:var(--muted);font-size:13px;margin-top:3px}.pill{border-radius:999px;padding:5px 10px;font-size:12px;background:#1c2b42;color:#c1d3f7;white-space:nowrap}.pill.easy{color:#7bf2d0;background:#10352f}.pill.hard{color:#ffd28b;background:#392d19}.pill.fail{color:#ff9aa9;background:#3a2028}.wave{width:100%;margin:15px 0 10px;accent-color:var(--teal)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.label{font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);font-weight:740;margin-bottom:7px}.transcript{border:1px solid var(--line);background:#0d1422;border-radius:11px;padding:12px;min-height:75px;white-space:pre-wrap;overflow-wrap:anywhere}.hyp{border-color:#264554}.edit{width:100%;min-height:88px;resize:vertical;font:inherit;color:var(--text);border:1px solid #344966;border-radius:11px;background:#0d1422;padding:12px}.metrics{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}.metric{border:1px solid var(--line);border-radius:8px;padding:5px 9px;color:#c5d3ea;font-size:12px}.align{margin-top:14px;border-top:1px solid var(--line);padding-top:12px}.tokens{display:flex;flex-wrap:wrap;gap:6px}.tok{padding:4px 7px;border-radius:7px;background:#233247}.tok.ok{background:#12352f;color:#a7f4df}.tok.sub{background:#472a2c;color:#ffbac1}.tok.ins{background:#422f1a;color:#ffd18c}.empty{color:var(--muted);padding:34px;text-align:center}.footer{margin-top:27px;color:var(--muted);font-size:12px}
@media(max-width:720px){main{padding:25px 14px}.head{display:block}.mark{display:inline-block;margin-top:16px}.stats{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}.row{align-items:start}.card{padding:15px}}
</style></head><body><main>
<div class="head"><div><div class="eyebrow">Local model · on-device inference</div><h1>Listen. Compare. Label.</h1><p>Sample inference from your OpenSLR Kannada clips and short excerpts of the scraped audio. Your audio stays on this PC. Edit the reference text, inspect word alignment, and export your labels.</p></div><div class="mark">INT8 ONNX · Unprompted</div></div>
<section class="stats"><div class="stat"><b id="count">0</b><span>clips in this review</span></div><div class="stat"><b id="labeled">0</b><span>with reference labels</span></div><div class="stat"><b id="exact">0</b><span>exact matches</span></div><div class="stat"><b id="avg">—</b><span>mean labeled WER</span></div></section>
<div class="note">OpenSLR reference text comes from its supplied manifest. Scraped excerpts have no attached transcript, so their label fields are empty. Confirm or correct every label by listening before treating the score as ground truth.</div>
<div class="toolbar"><input id="search" placeholder="Filter clips by name, source, or recognized text"><select id="filter"><option value="all">All clips</option><option value="labeled">Has reference</option><option value="needs">Needs label</option><option value="errors">Errors / failures</option></select><button id="download" class="primary">Download labels JSONL</button><button id="reset">Reset edits</button></div>
<section id="list" class="list"></section><div class="footer">Model output is from the local application ONNX runtime with its existing Kannada post-processing. WER/CER are sample-level checks and depend on a verified reference transcript.</div>
</main><script>
const clips=__CLIPS__;
const key='mallige-local-audio-labels-v1';let edits={};try{edits=JSON.parse(localStorage.getItem(key)||'{}')}catch{}
const norm=s=>(s||'').toLocaleLowerCase().replace(/[.,!?;:"'“”‘’()[\]{}]/g,' ').replace(/\s+/g,' ').trim();
function score(ref,hyp,chars=false){const a=chars?[...norm(ref).replace(/\s/g,'')]:norm(ref).split(' ').filter(Boolean),b=chars?[...norm(hyp).replace(/\s/g,'')]:norm(hyp).split(' ').filter(Boolean);let p=Array.from({length:a.length+1},(_,i)=>i);for(let i=1;i<=b.length;i++){let c=[i];for(let j=1;j<=a.length;j++)c[j]=Math.min(c[j-1]+1,p[j]+1,p[j-1]+(a[j-1]===b[i-1]?0:1));p=c}return p[a.length]/Math.max(1,a.length)}
function label(c){return edits[c.id]??c.reference??''}function status(c){let r=label(c);if(!norm(r))return ['Needs label',''];let w=score(r,c.hypothesis);return w===0?['Exact match','easy']:w<=.25?['Close','easy']:w<=.6?['Needs review','hard']:['Large mismatch','fail']}
function alignment(ref,hyp){let a=norm(ref).split(' ').filter(Boolean),b=norm(hyp).split(' ').filter(Boolean);if(!a.length)return '<span class="source">Add a reference label to show word alignment.</span>';let d=Array.from({length:a.length+1},()=>Array(b.length+1).fill(0));for(let i=0;i<=a.length;i++)d[i][0]=i;for(let j=0;j<=b.length;j++)d[0][j]=j;for(let i=1;i<=a.length;i++)for(let j=1;j<=b.length;j++)d[i][j]=Math.min(d[i-1][j]+1,d[i][j-1]+1,d[i-1][j-1]+(a[i-1]===b[j-1]?0:1));let ops=[],i=a.length,j=b.length;while(i||j){if(i&&j&&d[i][j]===d[i-1][j-1]+(a[i-1]===b[j-1]?0:1)){ops.push([a[i-1]+' → '+b[j-1],a[i-1]===b[j-1]?'ok':'sub']);i--;j--}else if(j&&d[i][j]===d[i][j-1]+1){ops.push(['+ '+b[j-1],'ins']);j--}else{ops.push(['− '+a[i-1],'sub']);i--}}return ops.reverse().map(x=>'<span class="tok '+x[1]+'">'+esc(x[0])+'</span>').join('')}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function refresh(){let q=document.getElementById('search').value.toLowerCase(),f=document.getElementById('filter').value;let visible=clips.filter(c=>{let r=label(c),s=status(c);return (!q||(c.id+' '+c.source+' '+c.hypothesis+' '+r).toLowerCase().includes(q))&&(f==='all'||(f==='labeled'&&!!norm(r))||(f==='needs'&&!norm(r))||(f==='errors'&&norm(r)&&score(r,c.hypothesis)>0))});document.getElementById('list').innerHTML=visible.map(c=>{let r=label(c),st=status(c),has=!!norm(r),w=has?score(r,c.hypothesis):null,cer=has?score(r,c.hypothesis,true):null;return `<article class="card"><div class="row"><div><div class="id">${esc(c.id)}</div><div class="source">${esc(c.source)} · ${c.duration_sec.toFixed(1)}s · ${c.inference_sec.toFixed(2)}s inference</div></div><span class="pill ${st[1]}">${st[0]}</span></div><audio class="wave" controls preload="none" src="${esc(c.audio)}"></audio><div class="grid"><div><div class="label">Model output</div><div class="transcript hyp">${esc(c.hypothesis||'∅')}</div></div><div><div class="label">Reference label · editable</div><textarea class="edit" data-id="${esc(c.id)}" placeholder="Listen and type the correct Kannada transcript…">${esc(r)}</textarea></div></div><div class="metrics">${has?`<span class="metric">WER ${(w*100).toFixed(1)}%</span><span class="metric">CER ${(cer*100).toFixed(1)}%</span>`:'<span class="metric">Label needed for WER / CER</span>'}<span class="metric">RTF ${(c.inference_sec/Math.max(c.duration_sec,.01)).toFixed(2)}×</span></div><div class="align"><div class="label">Word alignment · reference → model</div><div class="tokens">${alignment(r,c.hypothesis)}</div></div></article>`}).join('')||'<div class="empty">No clips match this filter.</div>';document.querySelectorAll('textarea[data-id]').forEach(el=>{el.addEventListener('input',e=>{edits[e.target.dataset.id]=e.target.value;localStorage.setItem(key,JSON.stringify(edits))});el.addEventListener('change',refresh)});let labeled=clips.filter(c=>norm(label(c))),rates=labeled.map(c=>score(label(c),c.hypothesis));document.getElementById('count').textContent=clips.length;document.getElementById('labeled').textContent=labeled.length;document.getElementById('exact').textContent=rates.filter(x=>x===0).length;document.getElementById('avg').textContent=rates.length?(rates.reduce((a,b)=>a+b,0)/rates.length*100).toFixed(1)+'%':'—'}
document.getElementById('search').addEventListener('input',refresh);document.getElementById('filter').addEventListener('change',refresh);document.getElementById('reset').addEventListener('click',()=>{if(confirm('Clear all edits saved in this browser?')){edits={};localStorage.removeItem(key);refresh()}});document.getElementById('download').addEventListener('click',()=>{const lines=clips.map(c=>JSON.stringify({id:c.id,source:c.source,audio:c.audio,reference:label(c),hypothesis:c.hypothesis,wer:norm(label(c))?score(label(c),c.hypothesis):null,cer:norm(label(c))?score(label(c),c.hypothesis,true):null,inference_sec:c.inference_sec}));const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([lines.join('\n')+'\n'],{type:'application/x-ndjson'}));a.download='mallige-local-audio-labels.jsonl';a.click();URL.revokeObjectURL(a.href)});refresh();
</script></body></html>""".replace("__CLIPS__", safe_json)
    (OUT / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    if not MODEL.is_dir():
        raise SystemExit(f"INT8 ONNX model folder not found: {MODEL}")
    if not MANIFEST.is_file():
        raise SystemExit(f"OpenSLR manifest not found: {MANIFEST}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is required to prepare the local WAV samples")
    input_manifest = prepare_inputs(ffmpeg)
    results_path = OUT / "inference_results.json"
    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = "1"
    command = [
        "cargo", "run", "--offline", "--manifest-path", str(ROOT / "src-tauri" / "Cargo.toml"),
        "--bin", "preview_local_audio", "--", str(MODEL), str(input_manifest), str(results_path),
    ]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    render_page(results_path)
    print(f"Review page ready: {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
