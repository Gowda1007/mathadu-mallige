#!/usr/bin/env python3
"""System- & AI-Credit-Aware Agent Harness FastMCP Server."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

try:
    import psutil  # type: ignore

    HAS_PSUTIL = True
except ImportError:
    psutil = None
    HAS_PSUTIL = False

WORKSPACE_ROOT = Path(os.environ.get("WORKSPACE_DIR") or Path.cwd()).resolve()
AGENTS_DIR = WORKSPACE_ROOT / ".agents"
BUDGET_FILE = AGENTS_DIR / "budget_state.json"
HEARTBEAT_FILE = AGENTS_DIR / "heartbeat.json"

HEAVY_PROCESS_NAMES = ("node", "python", "docker", "chrome", "msedge", "cargo", "rustc")
SKIP_WALK_DIRS = {".git", "node_modules", "target", "dist", "__pycache__", ".venv"}

mcp = FastMCP("agent-harness")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _today_str() -> str:
    return date.today().isoformat()


def _load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return dict(default)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return dict(default)


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _default_budget() -> dict[str, Any]:
    return {
        "date": _today_str(),
        "daily_token_limit": 500_000,
        "daily_request_limit": 400,
        "warning_threshold_pct": 80,
        "daily_tokens_used": 0,
        "session_tokens_used": 0,
        "daily_requests": 0,
        "session_requests": 0,
        "tier_usage": {"fast": 0, "standard": 0, "reasoning": 0},
        "recent_actions": [],
        "updated_at": _utc_now(),
    }


def _collect_telemetry() -> dict[str, Any]:
    disk = shutil.disk_usage(WORKSPACE_ROOT)
    free_disk_gb = round(disk.free / (1024**3), 2)

    cpu_pct: float | None = None
    avail_ram_gb: float | None = None
    total_ram_gb: float | None = None
    battery_info: dict[str, Any] | None = None
    heavy_procs: list[dict[str, Any]] = []

    if HAS_PSUTIL and psutil is not None:
        cpu_pct = round(psutil.cpu_percent(interval=0.2), 1)
        vm = psutil.virtual_memory()
        avail_ram_gb = round(vm.available / (1024**3), 2)
        total_ram_gb = round(vm.total / (1024**3), 2)

        try:
            batt = psutil.sensors_battery()
            if batt is not None:
                battery_info = {
                    "percent": round(batt.percent, 1),
                    "plugged_in": bool(batt.power_plugged),
                }
        except Exception:
            battery_info = None

        for proc in psutil.process_iter(["pid", "name", "memory_info"]):
            try:
                pname = (proc.info.get("name") or "").lower()
                if any(h in pname for h in HEAVY_PROCESS_NAMES):
                    mem_mb = round((proc.info["memory_info"].rss) / (1024**2), 1)
                    if mem_mb >= 50:
                        heavy_procs.append(
                            {"pid": proc.info["pid"], "name": proc.info["name"], "ram_mb": mem_mb}
                        )
            except Exception:
                continue
        heavy_procs.sort(key=lambda x: x["ram_mb"], reverse=True)
        heavy_procs = heavy_procs[:10]
    else:
        # Standard-library fallback
        if platform.system() == "Windows":
            try:
                import ctypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
                avail_ram_gb = round(stat.ullAvailPhys / (1024**3), 2)
                total_ram_gb = round(stat.ullTotalPhys / (1024**3), 2)
            except Exception:
                pass
        elif hasattr(os, "getloadavg"):
            cpu_pct = round(os.getloadavg()[0] * 10.0, 1)

    mode = "NORMAL"
    if (avail_ram_gb is not None and avail_ram_gb < 2.0) or (cpu_pct is not None and cpu_pct > 85.0):
        mode = "CRITICAL"
    elif (avail_ram_gb is not None and avail_ram_gb < 4.0) or (cpu_pct is not None and cpu_pct > 70.0):
        mode = "CONSERVE"

    return {
        "timestamp": _utc_now(),
        "psutil_available": HAS_PSUTIL,
        "cpu_percent": cpu_pct,
        "ram_available_gb": avail_ram_gb,
        "ram_total_gb": total_ram_gb,
        "disk_free_gb": free_disk_gb,
        "battery": battery_info,
        "heavy_processes": heavy_procs,
        "resource_mode": mode,
    }


@mcp.tool()
def harness_system_telemetry() -> dict[str, Any]:
    """Return live CPU, RAM, disk, battery, heavy processes, and resource_mode."""
    return _collect_telemetry()


@mcp.tool()
def harness_credit_budget(
    tokens_used_estimate: int = 0,
    model_tier: str = "standard",
    action_note: str = "",
) -> dict[str, Any]:
    """Read/update .agents/budget_state.json and return budget_status + guidance."""
    state = _load_json(BUDGET_FILE, _default_budget())
    today = _today_str()
    if state.get("date") != today:
        state["date"] = today
        state["daily_tokens_used"] = 0
        state["daily_requests"] = 0
        state["tier_usage"] = {"fast": 0, "standard": 0, "reasoning": 0}

    tier = model_tier if model_tier in ("fast", "standard", "reasoning") else "standard"
    tokens = max(0, int(tokens_used_estimate))

    if tokens > 0 or action_note:
        state["daily_tokens_used"] = int(state.get("daily_tokens_used", 0)) + tokens
        state["session_tokens_used"] = int(state.get("session_tokens_used", 0)) + tokens
        state["daily_requests"] = int(state.get("daily_requests", 0)) + 1
        state["session_requests"] = int(state.get("session_requests", 0)) + 1
        tier_usage = state.setdefault("tier_usage", {"fast": 0, "standard": 0, "reasoning": 0})
        tier_usage[tier] = int(tier_usage.get(tier, 0)) + 1
        if action_note:
            recent = state.setdefault("recent_actions", [])
            recent.append({"ts": _utc_now(), "tier": tier, "tokens": tokens, "note": action_note[:120]})
            state["recent_actions"] = recent[-10:]

    state["updated_at"] = _utc_now()
    _save_json(BUDGET_FILE, state)

    token_limit = max(1, int(state.get("daily_token_limit", 500_000)))
    req_limit = max(1, int(state.get("daily_request_limit", 400)))
    warn_pct = int(state.get("warning_threshold_pct", 80))

    token_used_pct = (state["daily_tokens_used"] / token_limit) * 100.0
    req_used_pct = (state["daily_requests"] / req_limit) * 100.0
    remaining_pct = round(max(0.0, 100.0 - max(token_used_pct, req_used_pct)), 1)

    if remaining_pct < 20.0:
        status = "RED"
        guidance = "Low-Credit Mode: stop exploratory searches, disable non-essential MCPs, surgical diffs only, ask user before loops."
    elif (100.0 - remaining_pct) >= warn_pct:
        status = "YELLOW"
        guidance = "Conserve credits: route boilerplate/log parsing to fast models and read targeted line ranges only."
    else:
        status = "GREEN"
        guidance = "Healthy budget: keep reads scoped and log heartbeats every 2-3 tool calls."

    return {
        "budget_status": status,
        "remaining_pct": remaining_pct,
        "daily_tokens_used": state["daily_tokens_used"],
        "daily_token_limit": token_limit,
        "session_tokens_used": state["session_tokens_used"],
        "daily_requests": state["daily_requests"],
        "daily_request_limit": req_limit,
        "tier_usage": state["tier_usage"],
        "guidance": guidance,
    }


@mcp.tool()
def harness_heartbeat_update(
    task_id: str,
    status: str,
    summary: str,
    next_step: str,
) -> dict[str, Any]:
    """Persist checkpoint progress, resource snapshot, and token burn to .agents/heartbeat.json."""
    telemetry = _collect_telemetry()
    budget = _load_json(BUDGET_FILE, _default_budget())
    payload = {
        "task_id": task_id,
        "status": status,
        "summary": summary[:400],
        "next_step": next_step[:300],
        "updated_at": _utc_now(),
        "resource_mode": telemetry["resource_mode"],
        "ram_available_gb": telemetry["ram_available_gb"],
        "cpu_percent": telemetry["cpu_percent"],
        "session_tokens_used": budget.get("session_tokens_used", 0),
        "daily_tokens_used": budget.get("daily_tokens_used", 0),
    }
    _save_json(HEARTBEAT_FILE, payload)
    return payload


@mcp.tool()
def harness_audit_workspace() -> dict[str, Any]:
    """Scan workspace for context-bloating files, .env exposure, and oversized AGENTS/skills."""
    large_files: list[dict[str, Any]] = []
    heavy_dirs: list[str] = []

    for root_str, dirs, files in os.walk(WORKSPACE_ROOT):
        root_path = Path(root_str)
        for d in list(dirs):
            if d in {"node_modules", "target", "dist"}:
                heavy_dirs.append(str((root_path / d).relative_to(WORKSPACE_ROOT)).replace("\\", "/"))
        dirs[:] = [d for d in dirs if d not in SKIP_WALK_DIRS]

        for fname in files:
            fpath = root_path / fname
            try:
                size = fpath.stat().st_size
            except OSError:
                continue
            if size >= 250_000:
                large_files.append(
                    {
                        "path": str(fpath.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
                        "size_kb": round(size / 1024, 1),
                    }
                )

    large_files.sort(key=lambda x: x["size_kb"], reverse=True)

    agents_md = WORKSPACE_ROOT / "AGENTS.md"
    agents_lines = len(agents_md.read_text(encoding="utf-8").splitlines()) if agents_md.exists() else 0

    oversized_skills: list[dict[str, Any]] = []
    skills_dir = AGENTS_DIR / "skills"
    if skills_dir.exists():
        for skill_md in skills_dir.rglob("SKILL.md"):
            size = skill_md.stat().st_size
            if size > 2500:
                oversized_skills.append(
                    {
                        "path": str(skill_md.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
                        "size_bytes": size,
                    }
                )

    gitignore = WORKSPACE_ROOT / ".gitignore"
    gi_text = gitignore.read_text(encoding="utf-8") if gitignore.exists() else ""
    env_gitignored = ".env" in gi_text

    return {
        "agents_md_lines": agents_lines,
        "agents_md_over_90_lines": agents_lines > 90,
        "oversized_skills": oversized_skills,
        "heavy_dirs_present": heavy_dirs[:10],
        "large_files_over_250kb": large_files[:15],
        "env_exists": (WORKSPACE_ROOT / ".env").exists(),
        "env_gitignored": env_gitignored,
    }


def _truncate_lines(text: str, head: int = 30, tail: int = 30) -> str:
    lines = text.splitlines()
    if len(lines) <= head + tail:
        return text
    omitted = len(lines) - (head + tail)
    return "\n".join(lines[:head] + [f"... [{omitted} lines omitted to save tokens] ..."] + lines[-tail:])


@mcp.tool()
def harness_run_diagnostics(command: str, timeout_seconds: int = 60) -> dict[str, Any]:
    """Execute a verification/test command with timeout and top/bottom 30-line output truncation."""
    timeout = max(5, min(int(timeout_seconds), 300))
    try:
        proc = subprocess.run(
            command,
            cwd=str(WORKSPACE_ROOT),
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "exit_code": proc.returncode,
            "timed_out": False,
            "stdout": _truncate_lines(proc.stdout or ""),
            "stderr": _truncate_lines(proc.stderr or ""),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "exit_code": -1,
            "timed_out": True,
            "stdout": _truncate_lines((exc.stdout or "") if isinstance(exc.stdout, str) else ""),
            "stderr": f"Command timed out after {timeout}s",
        }


if __name__ == "__main__":
    mcp.run(transport="stdio")
