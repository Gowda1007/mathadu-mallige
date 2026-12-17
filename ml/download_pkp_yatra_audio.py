"""Download the three @pkp3232 Karnataka Yatra audio sources into mining_manifest."""

from __future__ import annotations

import json
from pathlib import Path

from yt_dlp import YoutubeDL

ROOT = Path(__file__).resolve().parent.parent
YT_ROOT = ROOT / "ml" / "data" / "youtube_regions"
RAW_DIR = YT_ROOT / "raw_audio" / "creator_pkp3232"
MANIFEST = YT_ROOT / "mining_manifest.json"
VIDEOS = [
    ("xX0SwI9fV4s", "Gadag", "I attended a music festival in Gadag | KA 26"),
    ("VW2DthmRFEY", "Vijayanagara", "Karnataka Yatra | Ep- 02 - I took my German friends to Hampi"),
    ("jhVUF5yM738", "Bidar", "My first visit to Bidar | Karnataka Yathra Ep. 01 - KA38"),
]


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest.setdefault("videos", {})
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(RAW_DIR / "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
    }
    with YoutubeDL(opts) as ydl:
        for video_id, district, title in VIDEOS:
            wav_path = RAW_DIR / f"{video_id}.wav"
            if not wav_path.is_file():
                print(f"[PKP-Yatra] Downloading audio {video_id} ({district})", flush=True)
                ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
            if not wav_path.is_file():
                raise FileNotFoundError(f"Audio download did not produce {wav_path}")
            entries[video_id] = {
                "video_id": video_id,
                "district": district,
                "title": title,
                "wav_path": str(wav_path.relative_to(ROOT)),
                "preprocessed": False,
                "kept_segments": 0,
            }
            MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[PKP-Yatra] Ready {video_id} ({district})", flush=True)


if __name__ == "__main__":
    main()
