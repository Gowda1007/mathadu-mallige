#!/usr/bin/env node
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";

const WORKSPACE_DIR =
  process.env.WORKSPACE_DIR || "c:/Users/Nithyananda/Desktop/mathadu-mallige";
const CODEX_BIN =
  process.env.CODEX_BIN ||
  "C:\\Users\\Nithyananda\\AppData\\Roaming\\npm\\codex.cmd";
const DEFAULT_TIMEOUT_MS = Number(process.env.CODEX_TIMEOUT_MS || 300_000);

const TOOLS = [
  {
    name: "codex_exec",
    description:
      "Run OpenAI Codex CLI non-interactively in this project. Use for delegating scoped tasks, second opinions, architecture checks, or edits according to the assigned role.",
    inputSchema: {
      type: "object",
      properties: {
        prompt: {
          type: "string",
          description: "Instructions/task for Codex."
        },
        role: {
          type: "string",
          description:
            "Optional role/harness label prepended to the prompt (e.g. 'reviewer', 'architect', 'implementer', 'tester')."
        },
        sandbox: {
          type: "string",
          enum: ["read-only", "workspace-write", "danger-full-access"],
          description:
            "Sandbox policy for Codex shell commands. Defaults to 'read-only'."
        },
        model: {
          type: "string",
          description: "Optional model override for Codex."
        },
        cwd: {
          type: "string",
          description: "Working directory (defaults to project root)."
        }
      },
      required: ["prompt"]
    }
  },
  {
    name: "codex_review",
    description:
      "Run `codex review` non-interactively on uncommitted changes, a base branch, or a specific commit.",
    inputSchema: {
      type: "object",
      properties: {
        prompt: {
          type: "string",
          description: "Optional custom review instructions."
        },
        uncommitted: {
          type: "boolean",
          description:
            "Review staged, unstaged, and untracked changes (default true if base/commit are omitted)."
        },
        base: {
          type: "string",
          description: "Review changes against this base branch."
        },
        commit: {
          type: "string",
          description: "Review changes introduced by this commit SHA."
        },
        cwd: {
          type: "string",
          description: "Working directory (defaults to project root)."
        }
      }
    }
  },
  {
    name: "codex_resume",
    description:
      "Continue a previous Codex exec session (`--last` by default, or a specific session_id).",
    inputSchema: {
      type: "object",
      properties: {
        prompt: {
          type: "string",
          description: "Follow-up instruction for the resumed session."
        },
        session_id: {
          type: "string",
          description: "Optional session ID; if omitted, uses --last."
        },
        sandbox: {
          type: "string",
          enum: ["read-only", "workspace-write", "danger-full-access"],
          description: "Optional sandbox policy override."
        },
        cwd: {
          type: "string",
          description: "Working directory (defaults to project root)."
        }
      },
      required: ["prompt"]
    }
  }
];

function send(msg) {
  process.stdout.write(JSON.stringify(msg) + "\n");
}

function sendResult(id, result) {
  send({ jsonrpc: "2.0", id, result });
}

function sendError(id, code, message) {
  send({ jsonrpc: "2.0", id, error: { code, message } });
}

function runCodex(args, stdinText, cwd) {
  return new Promise((resolve) => {
    const child = spawn("cmd.exe", ["/d", "/s", "/c", CODEX_BIN, ...args], {
      cwd: cwd || WORKSPACE_DIR,
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true
    });

    let stdout = "";
    let stderr = "";
    let settled = false;

    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill();
        resolve({
          code: -1,
          stdout,
          stderr: stderr + `\n[codex-mcp] Timed out after ${DEFAULT_TIMEOUT_MS}ms`
        });
      }
    }, DEFAULT_TIMEOUT_MS);

    child.stdout.on("data", (d) => {
      stdout += d.toString("utf8");
    });
    child.stderr.on("data", (d) => {
      stderr += d.toString("utf8");
    });
    child.on("error", (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        resolve({ code: -1, stdout, stderr: stderr + "\n" + err.message });
      }
    });
    child.on("close", (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        resolve({ code: code ?? 0, stdout, stderr });
      }
    });

    if (stdinText) {
      child.stdin.write(stdinText);
    }
    child.stdin.end();
  });
}

async function handleToolCall(name, args = {}) {
  const cwd = args.cwd || WORKSPACE_DIR;

  if (name === "codex_exec") {
    const tmpDir = mkdtempSync(join(tmpdir(), "codex-mcp-"));
    const outFile = join(tmpDir, "last-message.txt");
    try {
      const sandbox = args.sandbox || "read-only";
      const cliArgs = [
        "exec",
        "-s",
        sandbox,
        "-C",
        cwd,
        "--color",
        "never",
        "-o",
        outFile
      ];
      if (args.model) {
        cliArgs.push("-m", String(args.model));
      }
      cliArgs.push("-");

      const promptText = args.role
        ? `[Assigned Role: ${args.role}]\n\n${args.prompt}`
        : args.prompt;

      const res = await runCodex(cliArgs, promptText, cwd);
      let finalMsg = "";
      try {
        finalMsg = readFileSync(outFile, "utf8").trim();
      } catch {
        // Fallback to stdout if -o file was not written
      }
      const text = finalMsg || res.stdout.trim() || res.stderr.trim() || "(no output)";
      return {
        isError: res.code !== 0,
        content: [{ type: "text", text }]
      };
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  if (name === "codex_review") {
    const cliArgs = ["review"];
    if (args.base) {
      cliArgs.push("--base", String(args.base));
    } else if (args.commit) {
      cliArgs.push("--commit", String(args.commit));
    } else if (args.uncommitted !== false) {
      cliArgs.push("--uncommitted");
    }
    if (args.prompt) {
      cliArgs.push("-");
    }
    const res = await runCodex(cliArgs, args.prompt || "", cwd);
    const text =
      [res.stdout.trim(), res.stderr.trim()].filter(Boolean).join("\n\n") ||
      "(no output)";
    return {
      isError: res.code !== 0,
      content: [{ type: "text", text }]
    };
  }

  if (name === "codex_resume") {
    const tmpDir = mkdtempSync(join(tmpdir(), "codex-mcp-"));
    const outFile = join(tmpDir, "last-message.txt");
    try {
      const cliArgs = ["exec", "resume"];
      if (args.session_id) {
        cliArgs.push(String(args.session_id));
      } else {
        cliArgs.push("--last");
      }
      cliArgs.push("-o", outFile, "-");
      const res = await runCodex(cliArgs, args.prompt, cwd);
      let finalMsg = "";
      try {
        finalMsg = readFileSync(outFile, "utf8").trim();
      } catch {
        // Fallback to stdout
      }
      const text = finalMsg || res.stdout.trim() || res.stderr.trim() || "(no output)";
      return {
        isError: res.code !== 0,
        content: [{ type: "text", text }]
      };
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  throw new Error(`Unknown tool: ${name}`);
}

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

rl.on("line", async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;

  let req;
  try {
    req = JSON.parse(trimmed);
  } catch {
    return;
  }

  const { id, method, params } = req;

  // Notifications have no id and expect no response
  if (id === undefined || id === null) {
    return;
  }

  try {
    if (method === "initialize") {
      sendResult(id, {
        protocolVersion: params?.protocolVersion || "2024-11-05",
        capabilities: { tools: {} },
        serverInfo: { name: "codex-mcp", version: "0.1.0" }
      });
    } else if (method === "ping") {
      sendResult(id, {});
    } else if (method === "tools/list") {
      sendResult(id, { tools: TOOLS });
    } else if (method === "tools/call") {
      const result = await handleToolCall(params?.name, params?.arguments);
      sendResult(id, result);
    } else {
      sendError(id, -32601, `Method not found: ${method}`);
    }
  } catch (err) {
    sendError(id, -32603, err instanceof Error ? err.message : String(err));
  }
});
