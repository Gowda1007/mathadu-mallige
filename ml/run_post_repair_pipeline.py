"""Zero-cost post-repair automation: wait for repair -> export -> back-check.

Runs locally with zero API/credit cost:
1. Optionally waits for `repair_and_realign_flagged.py` (`task-2958`) to finish.
2. Runs `ml/export_clean_asr_shards.py` -> `ml/data/shards_asr_ready/`.
3. Runs `ml/verify_and_backcheck_dataset.py` -> `backcheck_report.json`.
4. Only if `--push-kaggle` is explicitly passed, uploads to Kaggle & triggers training.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil


def repair_running() -> bool:
    for proc in psutil.process_iter(["cmdline"]):
        try:
            cmd = " ".join(proc.info.get("cmdline") or [])
            if "repair_and_realign_flagged.py" in cmd:
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--wait-for-repair", action="store_true", help="Wait until repair_and_realign_flagged.py finishes")
    p.add_argument("--push-kaggle", action="store_true", help="Upload shards_asr_ready to Kaggle after back-check")
    args = p.parse_args()

    if args.wait_for_repair:
        print("Waiting for active repair_and_realign_flagged.py to finish...", flush=True)
        while repair_running():
            time.sleep(30)
        print("Repair process finished. Starting export + back-check...", flush=True)

    py = sys.executable
    subprocess.check_call([py, "ml/export_clean_asr_shards.py"])
    subprocess.check_call([py, "ml/verify_and_backcheck_dataset.py"])

    exp = json.loads(Path("ml/data/shards_asr_ready/export_report.json").read_text(encoding="utf-8"))
    chk = json.loads(Path("ml/data/shards_asr_ready/backcheck_report.json").read_text(encoding="utf-8"))
    summary = {
        "verified_clean_clips": chk["verified_clean_clips"],
        "verified_hours": chk["verified_hours"],
        "speech_style_counts": exp.get("speech_style_counts", {}),
        "has_kanglish_clips": exp.get("has_kanglish_clips", 0),
        "backcheck_breakdown": chk.get("breakdown", {}),
    }
    Path("ml/data/PIPELINE_READY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("LOCAL PIPELINE READY (zero cost):", json.dumps(summary, ensure_ascii=False), flush=True)

    if args.push_kaggle:
        subprocess.check_call([py, "ml/upload_kaggle_shards.py", "--target", "kaggle", "--shards-dir", "ml/data/shards_asr_ready"])
        if Path("ml/kaggle_runner.py").exists():
            subprocess.check_call([py, "ml/kaggle_runner.py"])


if __name__ == "__main__":
    main()
