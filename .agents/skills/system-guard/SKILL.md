---
name: system-guard
description: Diagnoses high RAM/CPU spikes, identifies runaway Node/Python/Rust processes, and enforces lightweight single-threaded build and test flags.
---

# System Guard

1. Call `harness_system_telemetry()` to inspect `cpu_percent`, `ram_available_gb`, `heavy_processes`, and `resource_mode`.
2. If `resource_mode` is `CONSERVE` or `CRITICAL` (RAM < 2GB or CPU > 85%):
   - Pause parallel sub-agents and `llm_fanout` calls.
   - Avoid launching headless browsers (`chrome-devtools`).
   - Run lightweight checks: `cargo test -- --test-threads=1` or targeted `npx vitest run <file>`.
3. Inspect `heavy_processes` for zombie `node`, `python`, `cargo`, or `chrome` PIDs and confirm with the user before terminating any external process.
4. Record the state via `harness_heartbeat_update()`.
