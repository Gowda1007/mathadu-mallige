"""Master Repo & Dialect Workbench HTTP server (http://127.0.0.1:8765)."""

from __future__ import annotations

import json
import hashlib
import mimetypes
import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
CLUSTER_DIR = ROOT / "ml" / "data" / "dialect_clusters"
SUMMARY_PATH = CLUSTER_DIR / "clusters_summary.json"
LABELS_OUT = CLUSTER_DIR / "cluster_labels.json"
YT_ROOT = ROOT / "ml" / "data" / "youtube_regions"
DATA_DIR = ROOT / "ml" / "data"
TIMELINE_PATH = YT_ROOT / "pkp_video_ocr" / "roleplay_timeline.json"
CUSTOM_DIALECTS = DATA_DIR / "custom_dialects.json"
DIALECT_MAPPINGS = DATA_DIR / "dialect_mappings_gt.json"
VERIFIED_GT = DATA_DIR / "verified_dialect_gt.json"
REVIEW_PROGRESS = DATA_DIR / "review_progress.json"
VERIFIED_SHARDS = YT_ROOT / "shards_verified_gt"
NEURAL_SHARDS = YT_ROOT / "shards_neural"
LOCKED_CLASSES = ["Kittur Karnataka", "Kalyana Karnataka", "Old Mysuru", "Karavali / Coastal", "Malnad & Central", "Bengaluru & East", "Kanglish / Urban", "Standard / Formal", "News / Radio"]
NEURAL_SAMPLES_DIR = YT_ROOT / "neural_samples"
MASTER_DIR = ROOT / "ml" / "data" / "v3_master_pool"
MASTER_INVENTORY = MASTER_DIR / "inventory.json"
UI_HTML = ROOT / "ml" / "cluster_labeler_ui.html"


def load_summary() -> dict:
    if not SUMMARY_PATH.exists():
        return {"total_clips": 0, "labeled_clips": 0, "unlabeled_clips": 0, "num_clusters": 0, "clusters": []}
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    if LABELS_OUT.exists():
        saved = json.loads(LABELS_OUT.read_text(encoding="utf-8"))
        for c in data.get("clusters", []):
            key = str(c["cluster_id"])
            if key in saved:
                c["assigned_region"] = saved[key].get("region", "")
                c["assigned_district"] = saved[key].get("district", "")
    return data


def list_master_clips(origin: str = "", district: str = "", query: str = "", offset: int = 0, limit: int = 40) -> dict:
    if not MASTER_DIR.exists():
        return {"total_matched": 0, "clips": []}
    shards = sorted(MASTER_DIR.glob("v3_master_*.parquet"))
    clips = []
    matched = 0
    q_low = query.strip().lower()
    for p in shards:
        tbl = pq.read_table(p, columns=["pool_origin", "source", "district", "region_label", "text", "duration_sec"])
        origins = tbl["pool_origin"].to_pylist()
        sources = tbl["source"].to_pylist()
        districts = tbl["district"].to_pylist()
        regions = tbl["region_label"].to_pylist()
        texts = tbl["text"].to_pylist()
        durs = tbl["duration_sec"].to_pylist()
        for i in range(tbl.num_rows):
            if origin and origins[i] != origin:
                continue
            d_val = districts[i] or ""
            if district and d_val != district:
                continue
            t_val = texts[i] or ""
            if q_low and q_low not in t_val.lower() and q_low not in d_val.lower():
                continue
            if matched >= offset and len(clips) < limit:
                clips.append(
                    {
                        "shard": p.name,
                        "row": i,
                        "pool_origin": origins[i],
                        "source": sources[i],
                        "district": d_val,
                        "region_label": regions[i] or "",
                        "text": t_val,
                        "duration_sec": round(float(durs[i] or 0.0), 2),
                    }
                )
            matched += 1
        if len(clips) >= limit and not q_low and not district and not origin:
            # Fast approximate exit when unfiltered
            break
    return {"total_matched": matched, "clips": clips}


def get_master_wav(shard: str, row: int) -> bytes | None:
    target = (MASTER_DIR / Path(shard).name).resolve()
    if not target.exists() or target.parent != MASTER_DIR.resolve():
        return None
    tbl = pq.read_table(target, columns=["wav_bytes"])
    if row < 0 or row >= tbl.num_rows:
        return None
    return tbl["wav_bytes"][row].as_py()


def read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def yt_relative(path_value: object) -> str:
    raw = str(path_value or "").replace("\\", "/")
    marker = "ml/data/youtube_regions/"
    if marker in raw:
        return raw.split(marker, 1)[1]
    marker = "youtube_regions/"
    if marker in raw:
        return raw.split(marker, 1)[1]
    return raw.lstrip("/")


def unidentified_queue(offset: int = 0, limit: int = 50, source: str = "youtube") -> dict:
    youtube_items = []
    master_items = []
    timeline = read_json(TIMELINE_PATH, {"videos": []})
    yt_manifest = read_json(YT_ROOT / "mining_manifest.json", {"videos": {}}).get("videos", {})
    neural = read_json(YT_ROOT / "neural_samples" / "samples_index.json", {"samples": []}).get("samples", [])
    neural_by_video = {x.get("video_id"): x for x in neural}
    neural_index: dict[str, list[dict]] = {}
    for neural_shard in sorted(NEURAL_SHARDS.glob("*.parquet")):
        neural_pf = pq.ParquetFile(neural_shard)
        if not {"video_id", "start_sec", "end_sec", "agreement"}.issubset(neural_pf.schema.names):
            continue
        row_base = 0
        for batch in neural_pf.iter_batches(columns=["video_id", "start_sec", "end_sec", "agreement"], batch_size=4096):
            vals = batch.to_pydict()
            for i, video_id in enumerate(vals["video_id"]):
                if video_id:
                    neural_index.setdefault(video_id, []).append({"shard": neural_shard.name, "row": row_base+i,
                        "start": float(vals["start_sec"][i] or 0), "end": float(vals["end_sec"][i] or 0),
                        "agreement": float(vals["agreement"][i] or 0)})
            row_base += len(vals["video_id"])
    for video in timeline.get("videos", []):
        vid = str(video.get("video_id", ""))
        video_path = YT_ROOT / "pkp_video_ocr" / "videos" / f"{vid}.mp4"
        manifest_item = next((v for v in yt_manifest.values() if v.get("video_id") == vid), {})
        events = video.get("timeline", [])
        if not events and not video.get("detected_dialects"):
            events = [{"sec": 0, "end_sec": 30, "ocr_text": ""}]
        for ev in events:
            if not ev.get("dialect_hint") or float(ev.get("agreement", 1.0)) < 0.85:
                sec = float(ev.get("sec", 0))
                sample = neural_by_video.get(vid, {})
                aligned = next((x for x in neural_index.get(vid, []) if x["start"] <= sec <= x["end"]), None)
                if aligned is None and neural_index.get(vid):
                    aligned = min(neural_index[vid], key=lambda x: abs((x["start"] + x["end"]) / 2 - sec))
                youtube_items.append({"id": f"yt:{vid}:{sec}", "kind": "youtube", "video_id": vid,
                              "title": video.get("title", ""), "start_sec": sec,
                              "end_sec": float(ev.get("end_sec", sec + 5)), "text": ev.get("transcript", ev.get("ocr_text", "")),
                              "dialect": ev.get("dialect_hint", ""), "agreement": ev.get("agreement"),
                              "video_local": video_path.is_file(), "raw_audio": yt_relative(manifest_item.get("wav_path", "")),
                              "clean_audio": (f"/api/neural_wav?kind=clean&shard={aligned['shard']}&row={aligned['row']}" if aligned else (yt_relative(sample.get("after_wav", "")) if sample else "")),
                              "neural_shard": aligned.get("shard") if aligned else "", "neural_row": aligned.get("row") if aligned else None,
                              "raw_segment": sample.get("before_wav", "") if sample else ""})
    if source == "master":
        for shard in sorted(MASTER_DIR.glob("v3_master_*.parquet")):
            pf = pq.ParquetFile(shard)
            row_base = 0
            for batch in pf.iter_batches(batch_size=2048, columns=["pool_origin", "source", "district", "region_label", "text", "duration_sec"]):
                values = batch.to_pydict()
                for row in range(len(values["text"])):
                    origin = values["pool_origin"][row] or ""
                    region = values["region_label"][row] or ""
                    if origin == "rejected_unintelligible" or region.lower() in {"", "unassigned", "unknown"}:
                        absolute_row = row_base + row
                        master_items.append({"id": f"master:{shard.name}:{absolute_row}", "kind": "master", "shard": shard.name, "row": absolute_row,
                                      "pool_origin": origin, "source": values["source"][row], "district": values["district"][row] or "",
                                      "region_label": region, "text": values["text"][row] or "", "duration_sec": float(values["duration_sec"][row] or 0)})
                row_base += len(values["text"])
    for shard in sorted(NEURAL_SHARDS.glob("*.parquet")):
        pf = pq.ParquetFile(shard)
        fields = set(pf.schema.names)
        if not {"video_id", "agreement", "wav_bytes"}.issubset(fields):
            continue
        cols = [c for c in ("video_id", "agreement", "start_sec", "end_sec", "text", "ctc_text", "rnnt_text", "review_status") if c in fields]
        base = 0
        for batch in pf.iter_batches(batch_size=1024, columns=cols):
            values = batch.to_pydict()
            for row, agreement in enumerate(values["agreement"]):
                if (agreement is not None and agreement < 0.85) or values.get("review_status", [""] * len(values["agreement"]))[row] == "low_agreement":
                    vid = values["video_id"][row] or ""
                    youtube_items.append({"id": f"neural:{shard.name}:{base+row}", "kind": "neural", "shard": shard.name,
                                  "row": base+row, "video_id": vid, "start_sec": values.get("start_sec", [0]*len(values["agreement"]))[row] or 0,
                                  "end_sec": values.get("end_sec", [0]*len(values["agreement"]))[row] or 0,
                                  "text": values.get("rnnt_text", values.get("text", [""]*len(values["agreement"])))[row] or "",
                                  "ctc_text": values.get("ctc_text", [""]*len(values["agreement"]))[row] or "",
                                  "agreement": agreement, "review_status": "low_agreement"})
            base += len(values["agreement"])
    data = read_json(VERIFIED_GT, {"items": []})
    verified_ids = {str(x.get("id")) for x in data.get("items", []) if x.get("verified")}
    progress = read_json(REVIEW_PROGRESS, {"review_set_ids": []})
    review_ids = set(str(x) for x in progress.get("review_set_ids", []))
    review_ids.update(str(x["id"]) for x in youtube_items)
    review_ids.update(x for x in verified_ids if x.startswith(("yt:", "neural:")))
    rejected_sample = [x for x in master_items if x.get("pool_origin") == "rejected_unintelligible"][:10]
    unassigned_sample = [x for x in master_items if x.get("pool_origin") != "rejected_unintelligible"][:10]
    master_sample = rejected_sample + unassigned_sample
    if len(master_sample) < 20:
        selected = {x["id"] for x in master_sample}
        master_sample.extend(x for x in master_items if x["id"] not in selected and len(master_sample) < 20)
    optional_ids = set(str(x) for x in progress.get("optional_master_ids", []))
    optional_ids.update(str(x["id"]) for x in master_sample)
    optional_verified = verified_ids & optional_ids
    if source == "master":
        candidates = [x for x in master_sample if str(x["id"]) in optional_ids]
        lane_ids = optional_ids
    else:
        candidates = youtube_items
        lane_ids = review_ids
    pending = [x for x in candidates if str(x.get("id")) not in verified_ids]
    progress_data = {
        "review_set_ids": sorted(review_ids),
        "optional_master_ids": sorted(optional_ids),
        "review_total": len(review_ids),
        "verified_total": len(review_ids & verified_ids),
        "pending_total": len(review_ids - verified_ids),
        "optional_master_total": len(optional_ids),
        "optional_master_verified": len(optional_verified),
        "updated_at": __import__("datetime").datetime.now().astimezone().isoformat(),
    }
    REVIEW_PROGRESS.write_text(json.dumps(progress_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"items": pending[offset:offset + limit], "total": len(pending), "review_total": len(lane_ids),
            "verified_total": len(lane_ids & verified_ids), "pending_total": len(lane_ids - verified_ids),
            "youtube_review_total": len(review_ids), "youtube_verified_total": len(review_ids & verified_ids),
            "optional_master_total": len(optional_ids), "optional_master_verified": len(optional_verified), "source": source,
            "offset": offset, "limit": limit, "review_complete": not bool(review_ids - verified_ids)}


def save_verified(body: dict) -> dict:
    item_id = str(body.get("id", ""))
    text = str(body.get("text", "")).strip()
    dialect = str(body.get("dialect", "")).strip()
    if not item_id or not text or not dialect:
        raise ValueError("id, corrected text, and dialect are required")
    record = {k: body.get(k) for k in ("id", "kind", "video_id", "shard", "row", "start_sec", "end_sec", "text", "dialect", "standard_meaning")}
    record.update({"verified": True, "priority": "absolute_ground_truth", "sample_weight": 1.0})
    data = read_json(VERIFIED_GT, {"items": []})
    data["items"] = [x for x in data["items"] if x.get("id") != item_id]
    data["items"].append(record)
    wav = b""
    if body.get("kind") == "master":
        wav = get_master_wav(str(body.get("shard", "")), int(body.get("row", -1))) or b""
    elif body.get("kind") == "neural":
        neural_path = (NEURAL_SHARDS / Path(str(body.get("shard", ""))).name).resolve()
        row = int(body.get("row", -1))
        if neural_path.parent == NEURAL_SHARDS.resolve() and neural_path.is_file():
            table = pq.read_table(neural_path, columns=["wav_bytes"])
            if 0 <= row < table.num_rows:
                wav = table["wav_bytes"][row].as_py() or b""
    elif body.get("clean_audio"):
        if body.get("neural_shard") and body.get("neural_row") is not None:
            neural_path = (NEURAL_SHARDS / Path(str(body["neural_shard"])).name).resolve()
            if neural_path.parent == NEURAL_SHARDS.resolve() and neural_path.is_file():
                table = pq.read_table(neural_path, columns=["wav_bytes"])
                row = int(body["neural_row"])
                if 0 <= row < table.num_rows:
                    wav = table["wav_bytes"][row].as_py() or b""
        if not wav:
            p = (YT_ROOT / str(body["clean_audio"])).resolve()
            if str(p).startswith(str(YT_ROOT.resolve())) and p.is_file():
                wav = p.read_bytes()
    if not wav and body.get("raw_audio"):
        p = (YT_ROOT / str(body["raw_audio"])).resolve()
        if str(p).startswith(str(YT_ROOT.resolve())) and p.is_file():
            try:
                import soundfile as sf
                import numpy as np
                with sf.SoundFile(p) as audio_file:
                    sr = audio_file.samplerate
                    start = max(0, int(float(body.get("start_sec", 0) or 0) * sr))
                    end = int(float(body.get("end_sec", 0) or 0) * sr)
                    audio_file.seek(start)
                    samples = audio_file.read(max(0, end - start) if end > start else -1, dtype="float32")
                    temp = io.BytesIO()
                    sf.write(temp, np.asarray(samples), sr, format="WAV", subtype="PCM_16")
                    wav = temp.getvalue()
            except Exception:
                wav = p.read_bytes()
    if not wav:
        raise ValueError("Could not retrieve the clip audio; ground truth was not saved.")
    VERIFIED_GT.parent.mkdir(parents=True, exist_ok=True)
    VERIFIED_GT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    VERIFIED_SHARDS.mkdir(parents=True, exist_ok=True)
    if wav:
        import pyarrow as pa
        out = VERIFIED_SHARDS / "verified_gt.parquet"
        rows = []
        if out.is_file():
            rows = pq.read_table(out).to_pylist()
        rows = [r for r in rows if r.get("gt_id") != item_id]
        rows.append({"gt_id": item_id, "source": "verified_ground_truth", "pool_origin": "verified_gt", "district": dialect,
                     "region_label": dialect, "text": text, "standard_meaning": str(body.get("standard_meaning", "")),
                     "duration_sec": max(float(body.get("duration_sec", 0) or 0), float(body.get("end_sec", 0) or 0) - float(body.get("start_sec", 0) or 0)),
                     "source": "verified_ground_truth_youtube" if str(item_id).startswith(("yt:", "neural:")) else "verified_ground_truth",
                     "audio_md5": hashlib.md5(wav).hexdigest(), "wav_bytes": wav, "sample_weight": 1.0})
        tmp = out.with_suffix(".tmp.parquet")
        pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
        tmp.replace(out)
    if body.get("kind") == "youtube" and body.get("video_id"):
        timeline = read_json(TIMELINE_PATH, {"videos": []})
        sec = float(body.get("start_sec", 0) or 0)
        for video in timeline.get("videos", []):
            if video.get("video_id") == body["video_id"]:
                for event in video.get("timeline", []):
                    if abs(float(event.get("sec", -1)) - sec) < 0.11:
                        event.update({"transcript": text, "dialect_hint": dialect, "end_sec": body.get("end_sec"), "verified": True})
                        break
        TIMELINE_PATH.write_text(json.dumps(timeline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "record": record, "audio_saved": bool(wav)}


def save_custom_dialect(name: str) -> dict:
    name = name.strip()
    if not name:
        raise ValueError("Dialect name is required")
    data = read_json(CUSTOM_DIALECTS, {"dialects": []})
    if name not in data["dialects"] and name not in LOCKED_CLASSES:
        data["dialects"].append(name)
        CUSTOM_DIALECTS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        lex_path = DATA_DIR / "dialect_lexicon_v3.json"
        lex = read_json(lex_path, {"locked_classes": LOCKED_CLASSES, "lexicon": {}})
        lex.setdefault("custom_dialects", data["dialects"])
        lex["custom_dialects"] = data["dialects"]
        lex.setdefault("lexicon", {}).setdefault(name, {"distinctive_words": [], "pkp_terms": [], "db_terms": []})
        lex_path.write_text(json.dumps(lex, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"dialects": LOCKED_CLASSES + data["dialects"]}


def save_mapping(body: dict) -> dict:
    dialect, phrase, meaning = (str(body.get(k, "")).strip() for k in ("dialect", "phrase", "standard_meaning"))
    if not phrase or not meaning:
        raise ValueError("Dialect phrase and standard Kannada meaning are required")
    data = read_json(DIALECT_MAPPINGS, {"mappings": []})
    data["mappings"] = [m for m in data["mappings"] if not (m.get("dialect") == dialect and m.get("phrase") == phrase)]
    data["mappings"].append({"dialect": dialect, "phrase": phrase, "standard_meaning": meaning})
    DIALECT_MAPPINGS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lex_path = DATA_DIR / "dialect_lexicon_v3.json"
    lex = read_json(lex_path, {"locked_classes": LOCKED_CLASSES, "lexicon": {}})
    lex.setdefault("lexicon", {}).setdefault(dialect, {}).setdefault("ground_truth_mappings", [])
    maps = lex["lexicon"][dialect]["ground_truth_mappings"]
    lex["lexicon"][dialect]["ground_truth_mappings"] = [m for m in maps if m.get("phrase") != phrase] + [{"phrase": phrase, "standard_meaning": meaning}]
    lex_path.write_text(json.dumps(lex, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "mapping": data["mappings"][-1]}


class LabelerHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _serve_file(self, target: Path, base_dir: Path, default_ctype: str = "audio/wav") -> None:
        resolved = target.resolve()
        try:
            resolved.relative_to(base_dir.resolve())
        except ValueError:
            self.send_error(404)
            return
        if not resolved.is_file():
            self.send_error(404)
            return
        ctype, _ = mimetypes.guess_type(str(resolved))
        size = resolved.stat().st_size
        range_header = self.headers.get("Range", "")
        start, end, status = 0, max(0, size - 1), 200
        if range_header.startswith("bytes="):
            try:
                left, right = range_header[6:].split("-", 1)
                start = int(left) if left else max(0, size - int(right))
                end = int(right) if left and right else size - 1
                end = min(end, size - 1)
                if start < 0 or start > end:
                    raise ValueError
                status = 206
            except ValueError:
                self.send_error(416)
                return
        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype or default_ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with resolved.open("rb") as source:
            source.seek(start)
            remaining = length
            while remaining:
                block = source.read(min(1024 * 1024, remaining))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            html = UI_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/clusters":
            self._send_json(200, load_summary())
            return

        if path == "/api/neural_samples":
            idx_p = NEURAL_SAMPLES_DIR / "samples_index.json"
            if idx_p.exists():
                self._send_json(200, json.loads(idx_p.read_text(encoding="utf-8")))
            else:
                self._send_json(200, {"samples": []})
            return

        if path == "/api/inventory":
            if MASTER_INVENTORY.exists():
                self._send_json(200, json.loads(MASTER_INVENTORY.read_text(encoding="utf-8")))
            else:
                self._send_json(200, {"pending": True})
            return

        if path == "/api/dialect_differences":
            diff_p = MASTER_DIR / "dialect_differences.json"
            self._send_json(200, json.loads(diff_p.read_text(encoding="utf-8")) if diff_p.exists() else {"profiles": []})
            return

        if path == "/api/pkp_timeline":
            tl_p = TIMELINE_PATH
            self._send_json(200, json.loads(tl_p.read_text(encoding="utf-8")) if tl_p.exists() else {"videos": []})
            return

        if path == "/api/unidentified":
            offset = max(0, int(qs.get("offset", ["0"])[0]))
            limit = min(100, max(1, int(qs.get("limit", ["50"])[0])))
            source = "master" if qs.get("source", ["youtube"])[0] == "master" else "youtube"
            self._send_json(200, unidentified_queue(offset, limit, source))
            return
        if path == "/api/dialects":
            custom = read_json(CUSTOM_DIALECTS, {"dialects": []})
            self._send_json(200, {"dialects": LOCKED_CLASSES + custom.get("dialects", [])})
            return
        if path == "/api/mappings":
            self._send_json(200, read_json(DIALECT_MAPPINGS, {"mappings": []}))
            return

        if path == "/api/master_clips":
            origin = qs.get("origin", [""])[0]
            district = qs.get("district", [""])[0]
            query = qs.get("q", [""])[0]
            offset = int(qs.get("offset", ["0"])[0])
            self._send_json(200, list_master_clips(origin, district, query, offset=offset, limit=40))
            return

        if path == "/api/master_wav":
            shard = qs.get("shard", [""])[0]
            row = int(qs.get("row", ["-1"])[0])
            wav = get_master_wav(shard, row)
            if wav is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)
            return

        if path == "/api/neural_wav":
            shard = (NEURAL_SHARDS / Path(qs.get("shard", [""])[0]).name).resolve()
            col = "raw_wav_bytes" if qs.get("kind", ["clean"])[0] == "raw" else "wav_bytes"
            if not shard.is_file() or shard.parent != NEURAL_SHARDS.resolve():
                self.send_error(404); return
            table = pq.read_table(shard, columns=[col]); row = int(qs.get("row", ["-1"])[0])
            if row < 0 or row >= table.num_rows or not table[col][row].as_py():
                self.send_error(404); return
            data = table[col][row].as_py(); self.send_response(200); self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return

        if path.startswith("/samples/"):
            self._serve_file(CLUSTER_DIR / path.lstrip("/"), CLUSTER_DIR / "samples")
            return

        if path.startswith("/neural_samples/"):
            self._serve_file(YT_ROOT / path.lstrip("/"), NEURAL_SAMPLES_DIR)
            return
        if path.startswith("/youtube/"):
            self._serve_file(YT_ROOT / path.lstrip("/"), YT_ROOT)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        if self.path.startswith("/api/"):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            path = urlparse(self.path).path
            try:
                if path == "/api/verified":
                    self._send_json(200, save_verified(body)); return
                if path == "/api/dialect":
                    self._send_json(200, save_custom_dialect(str(body.get("name", "")))); return
                if path == "/api/mapping":
                    self._send_json(200, save_mapping(body)); return
            except (ValueError, KeyError) as exc:
                self._send_json(400, {"error": str(exc)}); return
        if self.path == "/api/label":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            cid = str(body["cluster_id"])
            region = str(body.get("region", "")).strip()
            district = str(body.get("district", "")).strip()

            saved = json.loads(LABELS_OUT.read_text(encoding="utf-8")) if LABELS_OUT.exists() else {}
            saved[cid] = {"region": region, "district": district}
            LABELS_OUT.parent.mkdir(parents=True, exist_ok=True)
            LABELS_OUT.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
            self._send_json(200, {"ok": True, "cluster_id": cid, "region": region, "district": district})
            return

        self.send_error(404)

    def log_message(self, fmt: str, *args) -> None:
        pass


def main() -> None:
    host, port = "127.0.0.1", 8765
    print(f"[MasterRepoUI] Serving at http://{host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), LabelerHandler).serve_forever()


if __name__ == "__main__":
    main()
