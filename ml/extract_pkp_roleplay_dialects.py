"""Download @pkp3232 Shorts video streams (<=480p), OCR on-screen text at 1 fps, and map roleplay dialect timestamps.

Saves timeline to `ml/data/youtube_regions/pkp_video_ocr/roleplay_timeline.json`
for display in the Master Repo UI and alignment with neural-cleaned audio segments.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import easyocr

ROOT = Path(__file__).resolve().parent.parent
YT_ROOT = ROOT / "ml" / "data" / "youtube_regions"
MANIFEST_PATH = YT_ROOT / "mining_manifest.json"
OCR_DIR = YT_ROOT / "pkp_video_ocr"

DIALECT_KEYWORDS = {
    "Kittur Karnataka": ["north karnataka", "uttara karnataka", "ಉತ್ತರ ಕರ್ನಾಟಕ", "ಧಾರವಾಡ", "dharwad", "dharawada", "ಧಾರವಾಡಿ", "dharawadi", "hubli", "hubballi", "ಹುಬ್ಬಳ್ಳಿ", "hubbali", "belagavi", "belgaum", "ಬೆಳಗಾವಿ", "belgavi", "bagalkot", "ಬಾಗಲಕೋಟೆ", "bagalakote", "bijapur", "vijayapura", "ವಿಜಯಪುರ", "haveri", "ಹಾವೇರಿ", "gadag", "ಗದಗ", "uttara kannada", "uttara kannadada", "north kannada", "nk accent", "north karnataka accent", "uttara karnataka accent", "ಉತ್ತರ ಕರ್ನಾಟಕದ ಕನ್ನಡ", "ಕಿತ್ತೂರು ಕನ್ನಡ"],
    "Kalyana Karnataka": ["kalaburagi", "gulbarga", "ಕಲಬುರಗಿ", "kalburgi", "bidar", "ಬೀದರ್", "bidara", "raichur", "ರಾಯಚೂರು", "rayachuru", "yadgir", "ಯಾದಗಿರಿ", "yadagiri", "koppal", "ಕೊಪ್ಪಳ", "ballari", "bellary", "ಬಳ್ಳಾರಿ", "vijayanagara", "ವಿಜಯನಗರ", "hyderabad karnataka", "kalyana karnataka", "kalyana kannada", "kalyana kannadada", "hk accent", "ಕಲ್ಯಾಣ ಕರ್ನಾಟಕ", "ಕಲ್ಯಾಣ ಕನ್ನಡ"],
    "Karavali / Coastal": ["mangalore", "mangaluru", "ಮಂಗಳೂರು", "mangalura", "udupi", "ಉಡುಪಿ", "udupi kannada", "kundapura", "kundapra", "ಕುಂದಾಪುರ", "kundapura kannada", "karavali", "ಕರಾವಳಿ", "coastal kannada", "coastal karnataka", "dakshin kannada", "dakshina kannada", "ದಕ್ಷಿಣ ಕನ್ನಡ", "dakshina kannada kannada", "tulu", "ತುಳು", "kasaragod", "ಕಾಸರಗೋಡು", "kasaragodu", "arebhashe", "ಕೊಂಕಣಿ", "konkani", "ಕರಾವಳಿ ಕನ್ನಡ"],
    "Old Mysuru": ["mysuru", "mysore", "ಮೈಸೂರು", "mysuru kannada", "mandya", "ಮಂಡ್ಯ", "mandya kannada", "chamarajanagar", "ಚಾಮರಾಜನಗರ", "chamarajanagara", "ramanagara", "ರಾಮನಗರ", "tumkur", "tumakuru", "ತುಮಕೂರು", "old mysore", "old mysuru", "haadu kannada", "ಮೈಸೂರು ಕನ್ನಡ", "ಮಂಡ್ಯ ಕನ್ನಡ", "ಮೈಸೂರು ಪ್ರಾಂತ್ಯದ ಕನ್ನಡ"],
    "Malnad & Central": ["shimoga", "shivamogga", "ಶಿವಮೊಗ್ಗ", "shivamogga kannada", "chikmagalur", "chikkamagaluru", "ಚಿಕ್ಕಮಗಳೂರು", "chikkamagaluru kannada", "hassan", "ಹಾಸನ", "hassana", "kodagu", "ಕೊಡಗು", "coorg", "davanagere", "ದಾವಣಗೆರೆ", "davangere", "chitradurga", "ಚಿತ್ರದುರ್ಗ", "malnad", "ಮಲೆನಾಡು", "malenaadu", "malenadu", "ಮಲೆನಾಡ ಕನ್ನಡ"],
    "Bengaluru & East": ["bengaluru", "bangalore", "ಬೆಂಗಳೂರು", "blr", "kolar", "ಕೋಲಾರ", "chikkaballapur", "ಚಿಕ್ಕಬಳ್ಳಾಪುರ", "bengaluru kannada", "bangalore kannada", "urban kannada", "ಬ್ಯಾಂಗ್ಲೂರು", "ಬೆಂಗಳೂರು ಕನ್ನಡ", "ಕೋಲಾರ ಕನ್ನಡ"],
    "Kanglish / Urban": ["kanglish", "ಕಾಂಗ್ಲಿಷ್", "ಕಂಗ್ಲಿಷ್", "urban slang", "ಬೆಂಗಳೂರು slang", "ಬ್ಯಾಂಗ್ಲಿಷ್", "ಬ್ರೋ", "ಮಚಾ", "maga", "guru", "swalpa", "sakkath", "scene illa", "adjust maadi", "ಮಾಡ್ತೀನಿ", "ಮಾಡ್ತೀಯಾ", "ಫೋನ್", "ಸ್ಕೂಲ್", "ಹಾಸ್ಪಿಟಲ್", "ಸಿಗ್ನಲ್", "ವಿಡಿಯೋ", "ರೋಡ್", "ಮೀಟಿಂಗ್", "app", "phone", "school", "hospital", "signal", "video", "road", "meeting", "office", "traffic", "vibe", "weekend", "bro", "machaa", "maga", "boss"],
    "Standard / Formal": ["standard kannada", "formal kannada", "ಶಿಷ್ಟ ಕನ್ನಡ", "ಪ್ರಮಾಣಿತ ಕನ್ನಡ", "ಸಾಮಾನ್ಯ ಕನ್ನಡ", "ಶುದ್ಧ ಕನ್ನಡ", "ಕನ್ನಡ ಭಾಷೆ", "ಕನ್ನಡದಲ್ಲಿ", "ಕನ್ನಡದ ಅರ್ಥ", "ಅರ್ಥವೇನು", "ಇದೀಗ", "ಎನ್ನಲಾಗಿದೆ", "ಬಳಸಲಾಗುತ್ತದೆ", "ನಿರ್ದಿಷ್ಟ", "ಪ್ರಧಾನವಾಗಿ", "ಅಧಿಕೃತ", "ವಿವರಣೆ", "ಕರ್ನಾಟಕದ ಅಧಿಕೃತ ಭಾಷೆ", "standard language", "formal language", "official language", "meaning in kannada", "in kannada", "translated to kannada"],
    "News / Radio": ["news", "ನ್ಯೂಸ್", "ವಾರ್ತೆ", "ವಾರ್ತೆಗಳು", "ವಾರ್ತಾ", "ಸುದ್ದಿ", "ಸುದ್ದಿಗಳು", "ಮುಖ್ಯಾಂಶಗಳು", "ಸುದ್ದಿಗಾರ", "ಸುದ್ದಿಗಾರರೊಂದಿಗೆ", "ವರದಿ", "ವರದಿಗಾರ", "ಪ್ರತಿಪಕ್ಷ", "ಪ್ರಧಾನಮಂತ್ರಿ", "ವಿಧಾನಸಭೆ", "ಸಂಸತ್", "breaking", "headlines", "reporter", "correspondent", "radio", "bulletin", "ಜನಪ್ರತಿನಿಧಿ", "ಸರ್ಕಾರದ ಪ್ರಕಟಣೆ"],
}


def is_clean_entry(entry: dict) -> bool:
    """Return whether a cached video has the complete timeline output schema."""
    timeline = entry.get("timeline")
    return (
        isinstance(timeline, list)
        and isinstance(entry.get("detected_dialects"), list)
        and all(
            isinstance(event, dict)
            and isinstance(event.get("sec"), (int, float))
            and isinstance(event.get("ocr_text"), str)
            and isinstance(event.get("dialect_hint", ""), str)
            for event in timeline
        )
    )


def match_dialect_hint(text: str) -> str:
    low = re.sub(r"\s+", " ", (text or "").lower()).strip()
    for reg, kws in DIALECT_KEYWORDS.items():
        for kw in kws:
            # Unicode Kannada has no whitespace boundary semantics like Latin words;
            # use substring matching for its names and token boundaries for Latin.
            if re.search(r"[\u0c80-\u0cff]", kw):
                if kw in low:
                    return reg
            elif re.search(rf"(?<![a-z]){re.escape(kw)}(?![a-z])", low):
                return reg
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-videos", type=int, default=100)
    parser.add_argument("--force", action="store_true", help="Reprocess videos even when clean cached results exist")
    parser.add_argument("--only-yatra", action="store_true", help="Process only the three explicitly listed Karnataka Yatra videos")
    parser.add_argument("--video-id", action="append", default=[], help="Limit this run to one or more explicit video IDs")
    args = parser.parse_args()

    OCR_DIR.mkdir(parents=True, exist_ok=True)
    vid_dir = OCR_DIR / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pkp_videos = [
        v for v in manifest.get("videos", {}).values()
        if "pkp3232" in (v.get("wav_path") or "").lower() or "pkp3232" in (v.get("district") or "").lower()
    ]
    yatra_path = OCR_DIR / "yatra_videos.json"
    if yatra_path.exists():
        yatra = json.loads(yatra_path.read_text(encoding="utf-8")).get("videos", [])
        known_ids = {v.get("video_id") for v in pkp_videos}
        pkp_videos.extend(v for v in yatra if v.get("video_id") not in known_ids)
    if args.only_yatra:
        yatra_ids = {v.get("video_id") for v in json.loads(yatra_path.read_text(encoding="utf-8")).get("videos", [])} if yatra_path.exists() else set()
        pkp_videos = [v for v in pkp_videos if v.get("video_id") in yatra_ids]
    if args.video_id:
        selected = set(args.video_id)
        pkp_videos = [v for v in pkp_videos if v.get("video_id") in selected]
    pkp_videos = pkp_videos[: args.max_videos]

    out_path = OCR_DIR / "roleplay_timeline.json"
    existing_map = {}
    if out_path.exists():
        for v in json.loads(out_path.read_text(encoding="utf-8")).get("videos", []):
            existing_map[v["video_id"]] = v

    ocr = easyocr.Reader(["kn", "en"], gpu=True)
    print(f"[PKP-OCR] Processing up to {len(pkp_videos)} @pkp3232 videos (Kannada/English OCR, {len(existing_map)} cached)...", flush=True)

    results = list(existing_map.values())
    for idx, meta in enumerate(pkp_videos):
        vid_id = meta["video_id"]
        if not args.force and vid_id in existing_map and is_clean_entry(existing_map[vid_id]):
            continue
        mp4_path = vid_dir / f"{vid_id}.mp4"
        if not mp4_path.exists():
            cmd = [
                sys.executable, "-m", "yt_dlp", "--no-warnings", "--ignore-errors",
                "-f", "best[height<=480][ext=mp4]/best[height<=480]/mp4",
                "-o", str(mp4_path),
                f"https://www.youtube.com/shorts/{vid_id}",
            ]
            subprocess.run(cmd, capture_output=True)

        if not mp4_path.exists():
            continue

        cap = cv2.VideoCapture(str(mp4_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * 1.5)))  # 1 frame every 1.5s
        frame_idx = 0
        timeline = []
        last_txt = ""
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                sec = round(frame_idx / fps, 1)
                res = ocr.readtext(frame, detail=1, paragraph=False)
                txt = re.sub(r"\s+", " ", " ".join(item[1] for item in (res or []))).strip()
                if len(txt) >= 3 and txt != last_txt:
                    hint = match_dialect_hint(txt)
                    timeline.append({"sec": sec, "ocr_text": txt[:140], "dialect_hint": hint})
                    last_txt = txt
            frame_idx += 1
        cap.release()

        video_duration = (frame_idx / fps) if fps else 0.0
        for event_idx, event in enumerate(timeline):
            event["end_sec"] = round(timeline[event_idx + 1]["sec"], 1) if event_idx + 1 < len(timeline) else round(video_duration, 1)

        detected = sorted({t["dialect_hint"] for t in timeline if t["dialect_hint"]})
        results = [result for result in results if result.get("video_id") != vid_id]
        results.append({
            "video_id": vid_id,
            "title": meta.get("title", ""),
            "detected_dialects": detected,
            "timeline": timeline,
        })
        out_path.write_text(json.dumps({"videos": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[PKP-OCR] [{idx+1}/{len(pkp_videos)}] {vid_id} -> {len(timeline)} text events | dialects={detected}", flush=True)

    print(f"[PKP-OCR] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
