---
name: credit-optimizer
description: Audits context usage, prunes bloated .agents/ files, routes tasks by model tier, and tunes daily quota thresholds in .agents/budget_state.json.
---

# Credit Optimizer

1. Run `harness_credit_budget()` and `harness_audit_workspace()` to check burn rate, `AGENTS.md` line count, and oversized `.agents/` or log files.
2. Flag any `SKILL.md` > 2KB or `AGENTS.md` > 90 lines and trim redundant prose.
3. Route tasks by tier:
   - **Fast** (`gemini-3.5-flash-lite`, `groq`, `nvidia`): boilerplate, formatting, log parsing.
   - **Standard**: scoped edits and single-module changes.
   - **Reasoning** (`codex_exec`, Pro): architecture, concurrency, root-cause bugs.
4. Tune `daily_token_limit`, `daily_request_limit`, or `warning_threshold_pct` in `.agents/budget_state.json` (or reset counters for a new quota window).
