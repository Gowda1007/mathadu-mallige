"""Create a text/audio-hash-only held-out guard sidecar for local and Kaggle trainers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "ml/data/multi_accent_bench/multi_accent_manifest.jsonl"
DEFAULT_OUT = ROOT / "ml/data/shards_asr_ready/eval_exclusion_hashes.json"


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").casefold()
    text = re.sub(r"[^\w\u0c80-\u0cff\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--expected-clips", type=int, default=827)
    args = parser.parse_args()
    refs: set[str] = set()
    hashes: set[str] = set()
    count = 0
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        count += 1
        for key in ("ref", "ref_kanglish"):
            value = norm(str(row.get(key) or ""))
            if value:
                refs.add(value)
        wav = Path(str(row.get("wav_path") or ""))
        if not wav.is_absolute():
            wav = ROOT / wav
        if not wav.is_file():
            raise FileNotFoundError(f"Held-out clip {count} is missing; refusing an incomplete guard: {wav}")
        digest = hashlib.md5()
        with wav.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        hashes.add(digest.hexdigest())
    if count != args.expected_clips or len(hashes) != args.expected_clips:
        raise RuntimeError(f"Expected {args.expected_clips} unique held-out audio files; got {count} rows / {len(hashes)} hashes.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"clip_count": count, "normalized_references": sorted(refs), "audio_md5": sorted(hashes)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote held-out guard for {count} clips: {args.out}")


if __name__ == "__main__":
    main()
