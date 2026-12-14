"""Push, check status, or pull outputs from the Kaggle GPU kernel using `.env` `KAGGLE_API`."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["push", "status", "output"])
    args = parser.parse_args()

    ml_dir = Path(__file__).resolve().parent
    load_dotenv(ml_dir.parent / ".env")

    kg_token = os.getenv("KAGGLE_API", "").strip()
    if not kg_token:
        raise SystemExit("KAGGLE_API is not set in .env")
    os.environ["KAGGLE_API_TOKEN"] = kg_token

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    slug = "nithyanandagowdahg/mathadu-mallige-kannada-asr"

    if args.action == "push":
        res = api.kernels_push(str(ml_dir))
        print("Pushed Kaggle kernel:", res)
    elif args.action == "status":
        print("Kernel status:", api.kernels_status(slug))
    elif args.action == "output":
        out_dir = ml_dir / "kaggle_output"
        out_dir.mkdir(parents=True, exist_ok=True)
        api.kernels_output(slug, path=str(out_dir))
        print("Downloaded outputs to:", out_dir)


if __name__ == "__main__":
    main()
