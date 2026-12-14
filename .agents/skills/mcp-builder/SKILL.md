---
name: mcp-builder
description: Step-by-step SOP for adding new tools to .agents/mcp_server/server.py with strict 2KB output caps and MCP Inspector testing.
---

# MCP Builder

1. Define the tool in `.agents/mcp_server/server.py` using `@mcp.tool()` with typed arguments and a concise 1-line docstring.
2. **Output Cap:** Enforce a strict max ~2KB response size (truncate line lists, omit raw dumps, return structured dicts) to protect AI credits.
3. Never echo secrets or `.env` values in tool output or errors.
4. Verify syntax and imports:
   - `python -m py_compile .agents/mcp_server/server.py`
5. Test interactively with MCP Inspector:
   - `npx @modelcontextprotocol/inspector python .agents/mcp_server/server.py`
