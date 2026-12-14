# Resource & AI-Credit Circuit Breakers

## 1. Low-Resource Mode
**Trigger:** Available RAM < 2.0 GB **or** CPU > 85% (reported by `harness_system_telemetry()`).

**Mandatory Actions:**
- Pause parallel background workers and sub-agent fan-outs.
- Run tests and builds single-threaded (e.g., `cargo test -- --test-threads=1`).
- Do **not** launch headless browsers (`chrome-devtools`) or extra dev servers.
- Terminate idle/zombie Node, Python, or Rust build processes if safe.

## 2. Low-Credit / Quota-Alert Mode
**Trigger:** Remaining daily AI quota or credits < 20% (`budget_status == "RED"` from `harness_credit_budget()`).

**Mandatory Actions:**
- Stop exploratory web searches (`search_web`) and broad directory scans.
- Disable or avoid non-essential MCP servers (`chrome-devtools`, `context7`).
- Switch strictly to **surgical diffs only** (read only target line ranges, no full-file rewrites).
- Ask the user for explicit confirmation before running multi-step autonomous loops or parallel `llm_fanout` calls.
