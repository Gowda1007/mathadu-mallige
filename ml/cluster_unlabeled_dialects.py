"""Unsupervised acoustic dialect clustering for unlabeled Kannada ASR shards.

Extracts 130-dim acoustic-prosodic embeddings (MFCC + delta + delta2 + spectral stats)
from all parquet shards in `ml/data/shards_v2_combined` (or any extra shard dir),
projects via StandardScaler + whitened PCA + L2 norm, fits MiniBatchKMeans (K=24)
on unlabeled clips, computes nearest-labeled-district hints from the 27.9k+ labeled
clips in the same space, and exports representative audio samples for manual labeling.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHARD_DIR = ROOT / "ml" / "data" / "shards_v2_combined"
DEFAULT_OUT_DIR = ROOT / "ml" / "data" / "dialect_clusters"


def extract_features_from_wav_bytes(wav_bytes: bytes) -> np.ndarray | None:
    try:
        arr, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    except Exception:
        return None
    if arr.ndim > 1:
        arr = arr[:, 0]
    if arr.size < int(0.4 * sr):
        return None
    if sr != 16000:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
        sr = 16000

    # Trim leading/trailing silence so mic-silence doesn't dominate clustering
    trimmed, _ = librosa.effects.trim(arr, top_db=28)
    if trimmed.size >= 3200:
        arr = trimmed

    mfcc = librosa.feature.mfcc(y=arr, sr=sr, n_mfcc=20, n_fft=512, hop_length=160)
    if mfcc.shape[1] < 9:
        return None
    d1 = librosa.feature.delta(mfcc, width=5)
    d2 = librosa.feature.delta(mfcc, order=2, width=5)

    cent = librosa.feature.spectral_centroid(y=arr, sr=sr, n_fft=512, hop_length=160)
    bw = librosa.feature.spectral_bandwidth(y=arr, sr=sr, n_fft=512, hop_length=160)
    roll = librosa.feature.spectral_rolloff(y=arr, sr=sr, n_fft=512, hop_length=160)
    zcr = librosa.feature.zero_crossing_rate(y=arr, frame_length=512, hop_length=160)
    rms = librosa.feature.rms(y=arr, frame_length=512, hop_length=160)

    feats = np.concatenate(
        [
            mfcc.mean(axis=1),
            mfcc.std(axis=1),
            d1.mean(axis=1),
            d1.std(axis=1),
            d2.mean(axis=1),
            d2.std(axis=1),
            np.array(
                [
                    cent.mean(),
                    cent.std(),
                    bw.mean(),
                    bw.std(),
                    roll.mean(),
                    roll.std(),
                    zcr.mean(),
                    zcr.std(),
                    rms.mean(),
                    rms.std(),
                ],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)

    if not np.all(np.isfinite(feats)):
        return None
    return feats


def process_shard(shard_path_str: str) -> dict:
    shard_path = Path(shard_path_str)
    table = pq.read_table(shard_path, columns=["source", "district", "text", "duration_sec", "wav_bytes"])
    sources = table["source"].to_pylist()
    districts = table["district"].to_pylist()
    texts = table["text"].to_pylist()
    durs = table["duration_sec"].to_pylist()
    wavs = table["wav_bytes"].to_pylist()

    feats_list = []
    meta_list = []
    for idx, wb in enumerate(wavs):
        f = extract_features_from_wav_bytes(wb)
        if f is None:
            continue
        feats_list.append(f)
        meta_list.append(
            (
                shard_path.name,
                idx,
                str(sources[idx] or ""),
                str(districts[idx] or "").strip(),
                str(texts[idx] or ""),
                float(durs[idx] or 0.0),
            )
        )
    if feats_list:
        mat = np.vstack(feats_list)
    else:
        mat = np.empty((0, 130), dtype=np.float32)
    return {"shard": shard_path.name, "feats": mat, "meta": meta_list}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--clusters", type=int, default=24)
    parser.add_argument("--samples-per-cluster", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-shards", type=int, default=0, help="0 = all shards")
    parser.add_argument("--use-cache", action="store_true", help="Reuse cached features_130d.npz if present")
    parser.add_argument("--dialect-lda", action="store_true", default=True, help="Project onto supervised LDA dialect subspace")
    parser.add_argument("--exclude-sources", default="", help="Comma-separated sources to skip from clustering (e.g. kathbath)")
    args = parser.parse_args()

    cache_npz = args.out_dir / "features_130d.npz"
    cache_meta = args.out_dir / "features_meta.json"
    if args.use_cache and cache_npz.exists() and cache_meta.exists():
        print(f"[Cluster] Loading cached features from {cache_npz}...", flush=True)
        X = np.load(cache_npz)["X"]
        all_meta = json.loads(cache_meta.read_text(encoding="utf-8"))
    else:
        shard_files = sorted(args.shard_dir.glob("*.parquet"))
        if args.max_shards > 0:
            shard_files = shard_files[: args.max_shards]
        if not shard_files:
            raise FileNotFoundError(f"No parquet shards found in {args.shard_dir}")

        print(f"[Cluster] Extracting 130-dim acoustic features from {len(shard_files)} shards ({args.workers} workers)...", flush=True)
        t0 = time.time()

        all_feats = []
        all_meta = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(process_shard, str(p)): p.name for p in shard_files}
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                if res["feats"].shape[0] > 0:
                    all_feats.append(res["feats"])
                    all_meta.extend(res["meta"])
                if done % 10 == 0 or done == len(shard_files):
                    print(f"[Cluster] Shards {done}/{len(shard_files)} | clips={len(all_meta)} | {time.time() - t0:.1f}s", flush=True)

        X = np.vstack(all_feats)
        print(f"[Cluster] Feature matrix: {X.shape} in {time.time() - t0:.1f}s", flush=True)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_npz, X=X)
        cache_meta.write_text(json.dumps(all_meta, ensure_ascii=False), encoding="utf-8")

    # Drop speaker-identity-heavy raw MFCC mean [0:20] and raw spectral/RMS means [120,122,124,126,128];
    # keep MFCC std [20:40], delta [40:80], delta2 [80:120], and spectral stds [121,123,125,127,129]
    dyn_cols = list(range(20, 120)) + [121, 123, 125, 127, 129]
    X_dyn = X[:, dyn_cols]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_dyn)

    districts = np.array([m[3] for m in all_meta], dtype=object)
    sources_arr = np.array([m[2].lower() for m in all_meta], dtype=object)
    excl = {s.strip().lower() for s in args.exclude_sources.split(",") if s.strip()}
    incl_mask = np.array([s not in excl for s in sources_arr], dtype=bool)
    unlabeled_mask = (districts == "") & incl_mask
    labeled_mask = (districts != "")

    if args.dialect_lda and labeled_mask.sum() > 200:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        # Keep districts with >= 50 samples for stable LDA
        counts = defaultdict(int)
        for d in districts[labeled_mask]:
            counts[d] += 1
        valid_lda = np.array([labeled_mask[i] and counts[districts[i]] >= 50 for i in range(len(all_meta))], dtype=bool)
        n_classes = len({d for d, c in counts.items() if c >= 50})
        n_lda = min(24, max(2, n_classes - 1))
        print(f"[Cluster] Fitting speaker-invariant LDA ({n_lda} dims across {n_classes} districts, {int(valid_lda.sum())} clips)...", flush=True)
        lda = LinearDiscriminantAnalysis(n_components=n_lda)
        lda.fit(X_scaled[valid_lda], districts[valid_lda])
        X_emb = normalize(lda.transform(X_scaled), norm="l2")
    else:
        n_comp = min(48, X_scaled.shape[1], X_scaled.shape[0] - 1)
        pca = PCA(n_components=n_comp, whiten=True, random_state=42)
        X_emb = normalize(pca.fit_transform(X_scaled), norm="l2")

    n_unlabeled = int(unlabeled_mask.sum())
    n_labeled = int(labeled_mask.sum())
    print(f"[Cluster] Labeled={n_labeled} | Unlabeled={n_unlabeled}", flush=True)

    if n_unlabeled < args.clusters:
        raise RuntimeError(f"Too few unlabeled clips ({n_unlabeled}) for {args.clusters} clusters")

    X_unlab = X_emb[unlabeled_mask]
    kmeans = MiniBatchKMeans(
        n_clusters=args.clusters,
        batch_size=2048,
        n_init=10,
        random_state=42,
    )
    unlab_labels = kmeans.fit_predict(X_unlab)
    centroids = normalize(kmeans.cluster_centers_, norm="l2")

    # Compute labeled district centroids for nearest-district hints
    district_vecs = defaultdict(list)
    for idx in np.where(labeled_mask)[0]:
        district_vecs[districts[idx]].append(X_emb[idx])
    district_names = sorted([d for d, v in district_vecs.items() if len(v) >= 20])
    district_centroids = np.vstack([normalize(np.mean(district_vecs[d], axis=0, keepdims=True))[0] for d in district_names]) if district_names else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = args.out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Map global index -> cluster_id (-1 for already labeled) and centroid cosine sim
    global_cluster = np.full(len(all_meta), -1, dtype=np.int32)
    global_sim = np.zeros(len(all_meta), dtype=np.float32)
    unlab_indices = np.where(unlabeled_mask)[0]
    for pos, g_idx in enumerate(unlab_indices):
        cid = int(unlab_labels[pos])
        global_cluster[g_idx] = cid
        global_sim[g_idx] = float(np.dot(X_emb[g_idx], centroids[cid]))

    # Build cluster summaries & extract top representative WAV samples
    shard_cache: dict[str, list[bytes]] = {}
    clusters_summary = []
    for cid in range(args.clusters):
        member_indices = np.where(global_cluster == cid)[0]
        sims = global_sim[member_indices]
        order = np.argsort(-sims)
        top_indices = member_indices[order[: args.samples_per_cluster]]

        source_counts = defaultdict(int)
        total_hours = 0.0
        for g_idx in member_indices:
            source_counts[all_meta[g_idx][2]] += 1
            total_hours += all_meta[g_idx][5] / 3600.0

        hints = []
        if district_centroids is not None and len(district_names) > 0:
            d_sims = district_centroids @ centroids[cid]
            top_d = np.argsort(-d_sims)[:3]
            hints = [{"district": district_names[j], "similarity": round(float(d_sims[j]), 4)} for j in top_d]

        sample_entries = []
        for rank, g_idx in enumerate(top_indices):
            shard_name, row_idx, src, _, text, dur = all_meta[g_idx]
            if shard_name not in shard_cache:
                tbl = pq.read_table(args.shard_dir / shard_name, columns=["wav_bytes"])
                shard_cache[shard_name] = tbl["wav_bytes"].to_pylist()
            wav_name = f"c{cid:02d}_r{rank}_{shard_name.replace('.parquet', '')}_{row_idx}.wav"
            (samples_dir / wav_name).write_bytes(shard_cache[shard_name][row_idx])
            sample_entries.append(
                {
                    "rank": rank,
                    "wav_file": f"samples/{wav_name}",
                    "source": src,
                    "duration_sec": round(dur, 2),
                    "similarity": round(float(global_sim[g_idx]), 4),
                    "text": text,
                }
            )

        clusters_summary.append(
            {
                "cluster_id": cid,
                "clip_count": int(len(member_indices)),
                "hours": round(total_hours, 2),
                "sources": dict(sorted(source_counts.items())),
                "nearest_labeled_districts": hints,
                "assigned_region": "",
                "assigned_district": "",
                "samples": sample_entries,
            }
        )

    # Save parquet assignment table
    assign_table = pa.table(
        {
            "shard": [m[0] for m in all_meta],
            "row_idx": pa.array([m[1] for m in all_meta], type=pa.int32()),
            "source": [m[2] for m in all_meta],
            "existing_district": [m[3] for m in all_meta],
            "cluster_id": pa.array(global_cluster.tolist(), type=pa.int32()),
            "centroid_sim": pa.array(global_sim.tolist(), type=pa.float32()),
        }
    )
    pq.write_table(assign_table, args.out_dir / "clip_assignments.parquet", compression="zstd")

    summary_path = args.out_dir / "clusters_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "total_clips": len(all_meta),
                "labeled_clips": n_labeled,
                "unlabeled_clips": n_unlabeled,
                "num_clusters": args.clusters,
                "clusters": clusters_summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Cluster] Done! Summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
