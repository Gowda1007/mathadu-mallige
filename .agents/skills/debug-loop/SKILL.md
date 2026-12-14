---
name: debug-loop
description: Low-token root-cause debugging loop using targeted reads, minimal diffs, single-test verification, and heartbeat logging.
---

# Debug Loop

1. **Pre-Flight:** Call `harness_system_telemetry()` and `harness_credit_budget()`.
2. **Targeted Capture:** Run the failing check via `harness_run_diagnostics(command)` (auto-truncated to top/bottom 30 lines).
3. **Isolate:** Search for the exact symbol/line with grep/ripgrep and read only a narrow line range (<= 100 lines).
4. **Minimal Diff:** Apply the smallest surgical edit that fixes the root cause.
5. **Verify & Persist:** Re-run the single targeted test via `harness_run_diagnostics()`, then log the outcome with `harness_heartbeat_update()`.
