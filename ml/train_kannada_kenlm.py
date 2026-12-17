"""Build an eval-leakage-guarded Kannada 5-gram corpus and optional KenLM model."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL = ROOT / "ml/data/multi_accent_bench/multi_accent_manifest.jsonl"
DEFAULT_SHARDS = ROOT / "ml/data/v3_master_balanced"
DEFAULT_MASTER = ROOT / "ml/data/v3_master_pool"
DEFAULT_SOCIAL_SHARDS = ROOT / "ml/data/youtube_regions/shards_balanced_private"
DEFAULT_VERIFIED_GT = ROOT / "ml/data/youtube_regions/shards_verified_gt"
DEFAULT_NEURAL_SHARDS = ROOT / "ml/data/youtube_regions/shards_neural"
REVIEW_PROGRESS = ROOT / "ml/data/review_progress.json"
DEFAULT_OUT = ROOT / "ml/data/kenlm_v3"


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").casefold()
    text = re.sub(r"[.,!?;:\"'`~@#$%^&*()_+=\[\]{}<>/\\|।॥\-–—]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_eval_guards(path: Path) -> tuple[set[str], set[str], int]:
    refs: set[str] = set()
    audio_hashes: set[str] = set()
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            count += 1
            for key in ("ref", "ref_kanglish"):
                value = normalize_text(str(row.get(key) or ""))
                if value:
                    refs.add(value)
            wav_value = str(row.get("wav_path") or "").strip()
            if not wav_value:
                raise RuntimeError(f"Eval row {count} has no wav_path; cannot guard clip leakage.")
            wav = Path(wav_value)
            wav = wav if wav.is_absolute() else ROOT / wav
            if not wav.is_file():
                raise FileNotFoundError(f"Eval audio is missing; refusing to train: {wav}")
            audio_hashes.add(file_md5(wav))
    return refs, audio_hashes, count


def require_youtube_review_complete() -> None:
    if not REVIEW_PROGRESS.is_file():
        raise RuntimeError("YouTube review progress is missing; hold KenLM training until the UI review is complete.")
    progress = json.loads(REVIEW_PROGRESS.read_text(encoding="utf-8"))
    if int(progress.get("review_total", 0)) == 0 or int(progress.get("pending_total", 1)) != 0:
        raise RuntimeError(
            f"YouTube review gate is still open: {progress.get('verified_total', 0)}/{progress.get('review_total', 0)} verified."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS)
    parser.add_argument("--master-dir", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--social-shards-dir", type=Path, default=DEFAULT_SOCIAL_SHARDS)
    parser.add_argument("--verified-gt-dir", type=Path, default=DEFAULT_VERIFIED_GT)
    parser.add_argument("--neural-shards-dir", type=Path, default=DEFAULT_NEURAL_SHARDS)
    parser.add_argument("--eval-manifest", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--lmplz", default="")
    parser.add_argument("--build-binary", default="")
    parser.add_argument("--memory", default="3G")
    parser.add_argument("--expected-eval-clips", type=int, default=827)
    parser.add_argument("--max-social-fraction", type=float, default=0.15)
    parser.add_argument("--exclude-youtube", action="store_true", help="Exclude all YouTube/social/verified shards and bypass review gate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 <= args.max_social_fraction <= 0.15:
        raise ValueError("--max-social-fraction must be between 0 and 0.15.")

    refs, audio_hashes, eval_count = load_eval_guards(args.eval_manifest)
    if eval_count != args.expected_eval_clips:
        raise RuntimeError(
            f"Expected {args.expected_eval_clips} held-out clips; found {eval_count}."
        )
    clean_shards = sorted(args.shards_dir.glob("v3_balanced_*.parquet"))
    if args.exclude_youtube:
        social_shards, verified_shards, neural_shards = [], [], []
    else:
        social_shards = sorted(args.social_shards_dir.glob("*.parquet"))
        verified_shards = sorted(args.verified_gt_dir.glob("*.parquet"))
        neural_shards = sorted(args.neural_shards_dir.glob("*.parquet"))
        if social_shards or neural_shards or verified_shards:
            require_youtube_review_complete()
    shards = [(p, False, False) for p in clean_shards] + [(p, True, False) for p in social_shards + neural_shards] + [(p, False, True) for p in verified_shards]
    verified_audio_hashes: set[str] = set()
    for shard in verified_shards:
        pf = pq.ParquetFile(shard)
        if "audio_md5" in pf.schema.names:
            for batch in pf.iter_batches(columns=["audio_md5"], batch_size=4096):
                verified_audio_hashes.update(x for x in batch.column(0).to_pylist() if x)
    if not clean_shards:
        raise FileNotFoundError(f"No balanced Parquet shards in {args.shards_dir}")
    checkpoint_path = args.shards_dir / "prune_checkpoint.json"
    inventory_path = args.shards_dir / "inventory.json"
    if not checkpoint_path.is_file() or not inventory_path.is_file():
        raise RuntimeError("Balanced inventory/checkpoint is missing; finish pruning before KenLM training.")
    completed = set(json.loads(checkpoint_path.read_text(encoding="utf-8")).get("done_shards", []))
    expected = {p.name for p in args.master_dir.glob("v3_master_*.parquet")}
    if not expected or completed != expected:
        raise RuntimeError(
            f"Pruning is incomplete: {len(completed)} source shards done, {len(expected)} expected."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus = args.out_dir / "kannada_kenlm_train.txt"
    clean_corpus = args.out_dir / "kenlm_clean_rows.tmp"
    social_corpus = args.out_dir / "kenlm_social_rows.tmp"
    verified_social_corpus = args.out_dir / "kenlm_verified_social_rows.tmp"
    rows_seen = text_excluded = audio_excluded = empty = 0
    clean_count = social_count = 0
    with clean_corpus.open("w", encoding="utf-8", newline="\n") as clean_out, social_corpus.open("w", encoding="utf-8", newline="\n") as social_out, verified_social_corpus.open("w", encoding="utf-8", newline="\n") as verified_out:
        for shard, force_social, is_verified in shards:
            pf = pq.ParquetFile(shard)
            columns = ["text", "audio_md5", "pool_origin", "source"]
            if "review_status" in pf.schema.names:
                columns.append("review_status")
            for batch in pf.iter_batches(columns=columns, batch_size=2048):
                texts = batch.column("text").to_pylist()
                hashes = batch.column("audio_md5").to_pylist()
                origins = batch.column("pool_origin").to_pylist()
                sources = batch.column("source").to_pylist()
                statuses = batch.column("review_status").to_pylist() if "review_status" in batch.schema.names else [""] * len(texts)
                for text, audio_hash, origin, source, review_status in zip(texts, hashes, origins, sources, statuses):
                    rows_seen += 1
                    if review_status and review_status != "accepted":
                        continue
                    normalized = normalize_text(str(text or ""))
                    if not normalized:
                        empty += 1
                        continue
                    if normalized in refs:
                        text_excluded += 1
                        continue
                    if audio_hash and str(audio_hash) in audio_hashes:
                        audio_excluded += 1
                        continue
                    if not is_verified and audio_hash and audio_hash in verified_audio_hashes:
                        continue
                    origin_low = str(origin or "").lower()
                    source_low = str(source or "").lower()
                    social = force_social or (
                        origin_low in {"youtube_missing_regions", "youtube_neural"}
                        or "youtube" in source_low
                        or "shorts" in source_low
                        or "social_creator" in source_low
                    )
                    writer = (verified_out if social else clean_out) if is_verified else (social_out if social else clean_out)
                    writer.write(normalized + "\n")
                    if social:
                        social_count += 1
                    else:
                        clean_count += 1

    max_social_count = int(clean_count * args.max_social_fraction / (1.0 - args.max_social_fraction))
    reservoir: list[str] = []
    verified_reservoir = []
    with verified_social_corpus.open("r", encoding="utf-8") as src:
        for line in src:
            if len(verified_reservoir) < max_social_count:
                verified_reservoir.append(line)
    remaining_social_capacity = max(0, max_social_count - len(verified_reservoir))
    rng = random.Random(args.seed)
    with social_corpus.open("r", encoding="utf-8") as src:
        for idx, line in enumerate(src):
            if idx < remaining_social_capacity:
                reservoir.append(line)
            elif remaining_social_capacity:
                pick = rng.randrange(idx + 1)
                if pick < remaining_social_capacity:
                    reservoir[pick] = line
    with corpus.open("w", encoding="utf-8", newline="\n") as out:
        with clean_corpus.open("r", encoding="utf-8") as src:
            shutil.copyfileobj(src, out)
        out.writelines(verified_reservoir)
        out.writelines(reservoir)
    clean_corpus.unlink(missing_ok=True)
    social_corpus.unlink(missing_ok=True)
    verified_social_corpus.unlink(missing_ok=True)
    social_included = len(reservoir)
    total_included = clean_count + social_included

    report = {
        "eval_clips": eval_count,
        "unique_eval_reference_forms": len(refs),
        "unique_eval_audio_hashes": len(audio_hashes),
        "clean_balanced_shards": len(clean_shards),
        "private_social_shards": len(social_shards),
        "private_neural_shards": len(neural_shards),
        "verified_ground_truth_shards": len(verified_shards),
        "verified_ground_truth_youtube_rows_included": len(verified_reservoir),
        "rows_seen": rows_seen,
        "non_social_rows_included": clean_count,
        "social_rows_available": social_count,
        "social_rows_included": social_included,
        "social_fraction": round(social_included / max(1, total_included), 5),
        "max_social_fraction": args.max_social_fraction,
        "sampling_seed": args.seed,
        "excluded_by_reference": text_excluded,
        "excluded_by_audio_hash": audio_excluded,
        "empty_rows": empty,
        "corpus_path": str(corpus),
    }
    (args.out_dir / "leakage_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

    lmplz = args.lmplz or shutil.which("lmplz")
    build_binary = args.build_binary or shutil.which("build_binary")
    if not lmplz:
        print("lmplz was not found; leak-checked corpus is ready, but no ARPA model was trained.", flush=True)
        return
    arpa = args.out_dir / "kannada_5gram.arpa"
    binary = args.out_dir / "kannada_5gram.bin"
    temp_dir = args.out_dir / "lmplz_tmp"
    temp_dir.mkdir(exist_ok=True)
    subprocess.run(
        [lmplz, "-o", "5", "-S", args.memory, "-T", str(temp_dir), "--text", str(corpus), "--arpa", str(arpa)],
        check=True,
    )
    if build_binary:
        subprocess.run([build_binary, "trie", str(arpa), str(binary)], check=True)
        print(f"[KenLM] 5-gram model saved to {binary}", flush=True)
    else:
        print(f"[KenLM] 5-gram ARPA saved to {arpa}; pure-Rust runtime will load this text model.", flush=True)


if __name__ == "__main__":
    main()
