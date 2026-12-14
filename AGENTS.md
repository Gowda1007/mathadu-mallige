# Project Agent Harness & Roles (`mathadu-mallige`)

Both **Antigravity** and **OpenAI Codex CLI** read this file.

## Tech Stack & Security Guardrails
- **Stack:** Tauri v2 (`src-tauri/`, `crates/`, Rust/Cargo) + TypeScript/Vite (`src/`, `package.json`) + local MCP plugins (`.agents/plugins/`, `.agents/mcp_server/`).
- **Secrets:** Never hardcode, echo, or commit API keys/tokens. Keep keys strictly in `.env` (gitignored).
- **Self-Healing Debugging:** Read only targeted error lines, isolate state, apply minimal surgical diffs, and run the single relevant test before escalating.

## Multi-Agent Connection
- **Antigravity (Coordinator / Primary Builder):** Owns planning, file edits, builds, and tool orchestration.
- **Codex MCP (`.agents/plugins/codex-mcp/`):** `codex_exec`, `codex_review`, `codex_resume` (`read-only` sandbox by default).
- **Free LLM MCP (`.agents/plugins/free-llm-mcp/`):** `llm_list_providers`, `llm_ask`, `llm_fanout` across `nvidia`, `openrouter`, `groq`, and `gemini`.
- **Harness FastMCP (`.agents/mcp_server/server.py`):** `harness_system_telemetry`, `harness_credit_budget`, `harness_heartbeat_update`, `harness_audit_workspace`, `harness_run_diagnostics`.

## Mandatory Pre-Flight Resource & Credit Check
Before starting multi-file edits, builds, test suites, or sub-agent spawns, call:
1. `harness_system_telemetry()`
2. `harness_credit_budget()`

## Credit & Token Conservation Protocol
- Never dump entire large files into context; search first and read specific line ranges.
- Route routine boilerplate, formatting, and log parsing to fast/low-cost models (e.g., Gemini Flash, Groq, NVIDIA NIM); reserve heavy reasoning models for architecture or complex debugging.
- Keep `AGENTS.md` and `.agents/skills/*/SKILL.md` ultra-lean to minimize per-turn input token burn.

## Heartbeat Protocol
Log task milestones, estimated token spend, and system state to `.agents/heartbeat.json` via `harness_heartbeat_update()` every 2–3 tool calls so work survives context resets without repeating paid/quota-limited steps.
