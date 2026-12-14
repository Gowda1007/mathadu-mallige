"""Add a small, dialect-stratified duration sample to the local review page."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "data" / "local_audio_review"
MANIFEST = ROOT / "ml" / "data" / "multi_accent_bench" / "multi_accent_manifest.jsonl"
MODEL = ROOT / "ml" / "kaggle_output" / "export" / "kannada-asr-int8"
RUNNER = ROOT / "target" / "debug" / "preview_local_audio.exe"


def resolve_audio(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def select_rows(rows: list[dict], prior: list[dict]) -> list[dict]:
    bands = [
        ("under_6s", lambda d: d < 6, 5.5),
        ("6_to_12s", lambda d: 6 <= d <= 12, 8.5),
        ("over_12s", lambda d: d > 12, 13.0),
    ]
    used = {
        source.split(" · ")[1]
        for source in (item.get("source", "") for item in prior)
        if source.startswith("Held-out district benchmark · ")
    }
    by_band: dict[str, dict[str, list[dict]]] = {}
    for band, in_band, _target in bands:
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            district = str(row.get("district", "unknown"))
            if in_band(float(row.get("duration_sec", 0))) and resolve_audio(str(row["wav_path"])).is_file():
                groups[district].append(row)
        by_band[band] = groups

    shared = set.intersection(*(set(by_band[band]) for band, _, _ in bands)) - used
    districts = sorted(shared, key=str.casefold)[:3]
    if len(districts) != 3:
        raise SystemExit(f"Could not find 3 additional districts with examples in all duration bands: {len(districts)}")

    selected: list[dict] = []
    for district in districts:
        for band, _predicate, target in bands:
            candidates = by_band[band][district]
            row = min(candidates, key=lambda item: abs(float(item["duration_sec"]) - target))
            row = dict(row)
            row["_band"] = band
            selected.append(row)
    return selected


def main() -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is required to prepare WAV samples")
    if not RUNNER.is_file():
        raise SystemExit(f"Local inference runner not found: {RUNNER}")
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    prior_results = json.loads((OUT / "inference_results.json").read_text(encoding="utf-8"))
    picked = select_rows(rows, prior_results)
    if len(picked) != 9:
        raise SystemExit(f"Expected 9 labeled clips across the three duration bands; found {len(picked)}")

    audio_dir = OUT / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    prepared = []
    for i, row in enumerate(picked, 1):
        source = resolve_audio(str(row["wav_path"]))
        district = str(row.get("district", "unknown"))
        dest = audio_dir / f"paired_{district}_{row['_band']}_{i:02d}.wav"
        cmd = [ffmpeg, "-y", "-v", "error", "-i", str(source), "-t", "30", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dest)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        duration = min(float(row["duration_sec"]), 30.0)
        prepared.append({
            "id": f"paired_{district}_{row['_band']}_{i:02d}",
            "source": f"Matched district benchmark · {district} · {row.get('source', 'Kannada')} · reference supplied",
            "audio_path": str(dest),
            "reference": str(row.get("ref", "")).strip(),
            "duration_sec": duration,
        })

    manifest_path = OUT / "duration_extension_input.jsonl"
    manifest_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in prepared) + "\n", encoding="utf-8")
    result_path = OUT / "matched_duration_results.json"
    subprocess.run([str(RUNNER), str(MODEL), str(manifest_path), str(result_path)], cwd=ROOT, check=True)

    all_results = prior_results
    new_results = json.loads(result_path.read_text(encoding="utf-8"))
    known = {row["id"] for row in all_results}
    all_results.extend(row for row in new_results if row["id"] not in known)
    (OUT / "inference_results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.path.insert(0, str(ROOT / "ml"))
    from create_local_audio_review import render_page
    render_page(OUT / "inference_results.json")
    print(f"Added {len(new_results)} clips matched across {len({r.get('district') for r in picked})} districts; review page: {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
