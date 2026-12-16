"""Upload `ml/data/shards_clean/` to Kaggle Private Datasets or a resumable Private HF Dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def load_dotenv(env_path: str = ".env") -> None:
    p = Path(env_path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Upload clean Kannada shards")
    p.add_argument("--target", choices=["kaggle", "hf"], default="kaggle")
    p.add_argument("--shards-dir", default="ml/data/shards_asr_ready")
    p.add_argument("--repo-id", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv(".env")
    shards_dir = Path(args.shards_dir)

    if args.target == "hf":
        from huggingface_hub import HfApi

        token = (os.getenv("HF_TOKEN_II", "") or os.getenv("HF_TOKEN", "")).strip()
        if not token:
            raise SystemExit("HF_TOKEN_II / HF_TOKEN is not set in .env")
        api = HfApi(token=token)
        repo_id = args.repo_id.strip() or (
            "nithyanandagowda/mathadu-mallige-kannada-shards-v2"
            if "v2" in shards_dir.name
            else "nithyanandagowda/mathadu-mallige-kannada-shards"
        )
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        # Resumable per-file upload: skips files already uploaded on previous runs
        api.upload_folder(
            folder_path=str(shards_dir),
            repo_id=repo_id,
            repo_type="dataset",
        )
        print("Uploaded cleanly (resumable) to private HF dataset:", repo_id)
        return

    os.environ["KAGGLE_API_TOKEN"] = os.getenv("KAGGLE_API", "").strip()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    meta = {
        "title": "Mathadu Mallige Kannada Speech Shards",
        "id": "nithyanandagowdahg/mathadu-mallige-kannada-shards",
        "licenses": [{"name": "CC-BY-4.0"}],
    }
    (shards_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    try:
        res = api.dataset_create_new(str(shards_dir), public=False, quiet=False, dir_mode="skip")
        print("Created Private Kaggle Dataset:", res)
    except Exception:
        res = api.dataset_create_version(
            str(shards_dir),
            version_notes="78.39h clean 32-district Kannada ASR shards + leak-free eval manifest",
            quiet=False,
            dir_mode="skip",
        )
        print("Updated Private Kaggle Dataset:", res)


if __name__ == "__main__":
    main()
