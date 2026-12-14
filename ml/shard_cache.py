"""Crash-safe, RAM-bounded LRU shard cache and persistent flagged-clip pool.

Designed for 32 GB RAM machines running multi-iteration alignment + AI review:
- Keeps a bounded in-memory LRU cache of recently accessed Parquet tables
  (capped by both a hard MB limit and live available system RAM via psutil),
  evicting oldest shards before RAM pressure can cause OOM crashes.
- Persists all flagged low-score clips (old + new iterations) and shard
  boundary refs (`first_ref`, `last_ref`) in SQLite (`ml/data/flagged_pool.db`)
  with WAL mode + atomic checkpointing (`ml/data/pipeline_checkpoint.json`).
"""

from __future__ import annotations

import gc
import json
import os
import sqlite3
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


DEFAULT_DB_PATH = Path("ml/data/flagged_pool.db")
DEFAULT_CKPT_PATH = Path("ml/data/pipeline_checkpoint.json")


def available_ram_mb() -> float:
    """Return available system RAM in MB, or a conservative fallback."""
    if psutil is not None:
        return float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
    return 8192.0


class BoundedShardCache:
    """LRU cache for PyArrow shard tables with dynamic RAM ceiling."""

    def __init__(self, max_ram_mb: float = 8192.0, min_free_ram_mb: float = 6144.0) -> None:
        self.max_ram_mb = max_ram_mb
        self.min_free_ram_mb = min_free_ram_mb
        self._cache: OrderedDict[str, tuple[pa.Table, float]] = OrderedDict()
        self._bytes_used = 0

    def _evict_until_safe(self, incoming_bytes: int = 0) -> None:
        max_bytes = int(self.max_ram_mb * 1024 * 1024)
        while self._cache and (
            self._bytes_used + incoming_bytes > max_bytes
            or available_ram_mb() < self.min_free_ram_mb
        ):
            _, (tbl, _) = self._cache.popitem(last=False)
            self._bytes_used = max(0, self._bytes_used - int(tbl.nbytes))
            del tbl
            gc.collect()

    def get_table(self, shard_path: Path, columns: list[str] | None = None) -> pa.Table:
        """Load a parquet shard via LRU cache if columns is None, else direct."""
        if columns is not None:
            return pq.read_table(shard_path, columns=columns)

        key = str(shard_path.resolve())
        if key in self._cache:
            tbl, _ = self._cache.pop(key)
            self._cache[key] = (tbl, time.time())
            return tbl

        tbl = pq.read_table(shard_path)
        sz = int(tbl.nbytes)
        self._evict_until_safe(incoming_bytes=sz)
        if available_ram_mb() >= self.min_free_ram_mb and sz <= int(self.max_ram_mb * 1024 * 1024):
            self._cache[key] = (tbl, time.time())
            self._bytes_used += sz
        return tbl

    def stats(self) -> dict[str, Any]:
        return {
            "cached_shards": len(self._cache),
            "cache_mb": round(self._bytes_used / (1024.0 * 1024.0), 1),
            "available_ram_mb": round(available_ram_mb(), 1),
        }


class FlaggedPool:
    """SQLite-backed store for all flagged clips across iterations + shard boundaries."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS shard_boundaries (
                shard TEXT PRIMARY KEY,
                first_ref TEXT NOT NULL,
                last_ref TEXT NOT NULL,
                clip_count INTEGER NOT NULL,
                flagged_count INTEGER NOT NULL,
                iteration INTEGER NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS flagged_clips (
                clip_id TEXT PRIMARY KEY,
                shard TEXT NOT NULL,
                row_idx INTEGER NOT NULL,
                iteration INTEGER NOT NULL,
                source TEXT,
                district TEXT,
                tone_style TEXT,
                pitch_hz REAL,
                duration_sec REAL,
                active_speech_sec REAL,
                word_count INTEGER,
                pace_cps REAL,
                avg_ctc_logprob REAL,
                quality_flag TEXT,
                prev_ref TEXT,
                ref TEXT,
                next_ref TEXT,
                pred_ctc TEXT,
                ai_action TEXT,
                ai_fixed_ref TEXT,
                ai_consensus TEXT,
                manual_status TEXT,
                manual_ref TEXT,
                updated_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_flagged_shard ON flagged_clips(shard);
            CREATE INDEX IF NOT EXISTS idx_flagged_iter ON flagged_clips(iteration);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def next_iteration(self) -> int:
        row = self.conn.execute("SELECT COALESCE(MAX(iteration), 0) AS m FROM shard_boundaries").fetchone()
        return int(row["m"]) + 1

    def get_last_ref(self, shard_name: str) -> str:
        row = self.conn.execute(
            "SELECT last_ref FROM shard_boundaries WHERE shard = ?", (shard_name,)
        ).fetchone()
        return str(row["last_ref"]) if row else ""

    def record_shard_boundary(
        self, shard: str, first_ref: str, last_ref: str, clip_count: int, flagged_count: int, iteration: int
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO shard_boundaries(shard, first_ref, last_ref, clip_count, flagged_count, iteration, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(shard) DO UPDATE SET
                first_ref=excluded.first_ref,
                last_ref=excluded.last_ref,
                clip_count=excluded.clip_count,
                flagged_count=excluded.flagged_count,
                iteration=excluded.iteration,
                updated_at=excluded.updated_at
            """,
            (shard, first_ref, last_ref, clip_count, flagged_count, iteration, time.time()),
        )

    def upsert_flagged(self, item: dict[str, Any], iteration: int) -> None:
        clip_id = item["clip_id"]
        self.conn.execute(
            """
            INSERT INTO flagged_clips(
                clip_id, shard, row_idx, iteration, source, district, tone_style,
                pitch_hz, duration_sec, active_speech_sec, word_count, pace_cps,
                avg_ctc_logprob, quality_flag, prev_ref, ref, next_ref, pred_ctc, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(clip_id) DO UPDATE SET
                avg_ctc_logprob=excluded.avg_ctc_logprob,
                quality_flag=excluded.quality_flag,
                prev_ref=excluded.prev_ref,
                ref=excluded.ref,
                next_ref=excluded.next_ref,
                pred_ctc=excluded.pred_ctc,
                updated_at=excluded.updated_at
            """,
            (
                clip_id,
                item["shard"],
                int(item["row_idx"]),
                iteration,
                item.get("source", ""),
                item.get("district", ""),
                item.get("tone_style", ""),
                float(item.get("pitch_hz") or 0.0),
                float(item.get("duration_sec") or 0.0),
                float(item.get("active_speech_sec") or 0.0),
                int(item.get("word_count") or 0),
                float(item.get("pace_cps") or 0.0),
                float(item.get("avg_ctc_logprob") or 0.0),
                item.get("quality_flag", "LOW_CTC_SCORE"),
                item.get("prev_ref", ""),
                item.get("ref", ""),
                item.get("next_ref", ""),
                item.get("pred_ctc", ""),
                time.time(),
            ),
        )

    def commit(self) -> None:
        self.conn.commit()

    def get_pending_ai_review(self, limit: int = 100, include_old: bool = True) -> list[dict[str, Any]]:
        if include_old:
            rows = self.conn.execute(
                """
                SELECT * FROM flagged_clips
                WHERE (ai_action IS NULL OR ai_action = '')
                ORDER BY avg_ctc_logprob ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            max_it = self.conn.execute("SELECT COALESCE(MAX(iteration), 1) AS m FROM flagged_clips").fetchone()["m"]
            rows = self.conn.execute(
                """
                SELECT * FROM flagged_clips
                WHERE (ai_action IS NULL OR ai_action = '') AND iteration = ?
                ORDER BY avg_ctc_logprob ASC
                LIMIT ?
                """,
                (max_it, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_ai_review(self, clip_id: str, action: str, fixed_ref: str, consensus_json: str) -> None:
        self.conn.execute(
            """
            UPDATE flagged_clips
            SET ai_action = ?, ai_fixed_ref = ?, ai_consensus = ?, updated_at = ?
            WHERE clip_id = ?
            """,
            (action, fixed_ref, consensus_json, time.time(), clip_id),
        )

    def get_ai_map(self) -> dict[str, dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT clip_id, iteration, ai_action, ai_fixed_ref, ai_consensus, manual_status, manual_ref FROM flagged_clips"
        ).fetchall()
        return {str(r["clip_id"]): dict(r) for r in rows}

    def export_jsonl(self, out_path: Path) -> int:
        rows = self.conn.execute(
            "SELECT * FROM flagged_clips ORDER BY shard ASC, row_idx ASC"
        ).fetchall()
        tmp = out_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(dict(r), ensure_ascii=False) + "\n")
        os.replace(tmp, out_path)
        return len(rows)


def write_atomic_checkpoint(state: dict[str, Any], path: Path = DEFAULT_CKPT_PATH) -> None:
    """Atomically write checkpoint JSON so crashes never corrupt recovery state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class CreditBudgetGuard:
    """Reads/updates `.agents/budget_state.json` and enforces daily credit caps."""

    def __init__(self, budget_path: Path = Path(".agents/budget_state.json")) -> None:
        self.budget_path = budget_path

    def _load(self) -> dict[str, Any]:
        today = time.strftime("%Y-%m-%d")
        if self.budget_path.exists():
            data = json.loads(self.budget_path.read_text(encoding="utf-8"))
        else:
            data = {}
        if data.get("date") != today:
            data["date"] = today
            data["daily_tokens_used"] = 0
            data["daily_requests"] = 0
            data["tier_usage"] = {"fast": 0, "standard": 0, "reasoning": 0}
        data.setdefault("daily_token_limit", 500000)
        data.setdefault("daily_request_limit", 400)
        data.setdefault("warning_threshold_pct", 80)
        data.setdefault("daily_tokens_used", 0)
        data.setdefault("daily_requests", 0)
        data.setdefault("tier_usage", {"fast": 0, "standard": 0, "reasoning": 0})
        return data

    def can_spend(self, est_tokens: int = 2000, est_requests: int = 1) -> tuple[bool, str]:
        d = self._load()
        cap_pct = float(d["warning_threshold_pct"]) / 100.0
        tok_cap = int(d["daily_token_limit"] * cap_pct)
        req_cap = int(d["daily_request_limit"] * cap_pct)
        if d["daily_tokens_used"] + est_tokens > tok_cap:
            return False, f"Token budget threshold reached ({d['daily_tokens_used']}/{tok_cap})"
        if d["daily_requests"] + est_requests > req_cap:
            return False, f"Request budget threshold reached ({d['daily_requests']}/{req_cap})"
        return True, "OK"

    def record(self, tokens: int, requests: int = 1, tier: str = "fast", note: str = "") -> None:
        d = self._load()
        d["daily_tokens_used"] = int(d["daily_tokens_used"]) + int(tokens)
        d["daily_requests"] = int(d["daily_requests"]) + int(requests)
        d["tier_usage"][tier] = int(d["tier_usage"].get(tier, 0)) + int(tokens)
        if note:
            recent = d.setdefault("recent_actions", [])
            recent.append({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tier": tier, "tokens": tokens, "note": note})
            d["recent_actions"] = recent[-20:]
        write_atomic_checkpoint(d, self.budget_path)
