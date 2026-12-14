#!/usr/bin/env node
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve, relative } from "node:path";
import { createInterface } from "node:readline";

const WORKSPACE_DIR = process.env.WORKSPACE_DIR || process.cwd();
const GLOBAL_ENV_PATH = join(homedir(), ".gemini", "config", ".env");
const REQUEST_TIMEOUT_MS = Number(process.env.FREE_LLM_TIMEOUT_MS || 60_000);
const MAX_FILE_BYTES = 60_000;

const PROVIDERS = {
  nvidia: {
    envKey: "NVIDIA_API_KEY",
    baseUrl: "https://integrate.api.nvidia.com/v1",
    defaultModel: "minimaxai/minimax-m3.1-flash"
  },
  openrouter: {
    envKey: "OPENROUTER_API_KEY",
    baseUrl: "https://openrouter.ai/api/v1",
    defaultModel: "recursive/flint-v1.1:free"
  },
  groq: {
    envKey: "GROQ_API_KEY",
    baseUrl: "https://api.groq.com/openai/v1",
    defaultModel: "qwen/qwen3.8-27b"
  },
  gemini: {
    envKey: "GEMINI_API_KEY",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    defaultModel: "gemini-3.5-flash-lite"
  }
};

const PROVIDER_NAMES = Object.keys(PROVIDERS);

function loadDotEnv() {
  const envMap = {};
  for (const envPath of [GLOBAL_ENV_PATH, join(WORKSPACE_DIR, ".env")]) {
    try {
      const raw = readFileSync(envPath, "utf8");
      for (const line of raw.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed || trimmed.startsWith("#")) continue;
        const eq = trimmed.indexOf("=");
        if (eq <= 0) continue;
        const key = trimmed.slice(0, eq).trim();
        let val = trimmed.slice(eq + 1).trim();
        if (
          (val.startsWith('"') && val.endsWith('"')) ||
          (val.startsWith("'") && val.endsWith("'"))
        ) {
          val = val.slice(1, -1);
        }
        if (val) envMap[key] = val;
      }
    } catch {
      // .env is optional if keys are provided in process.env
    }
  }
  return envMap;
}

function getApiKey(envKey, dotEnv) {
  return process.env[envKey] || dotEnv[envKey] || "";
}

function readWorkspaceFiles(files) {
  if (!Array.isArray(files) || files.length === 0) return "";
  const root = resolve(WORKSPACE_DIR);
  const sections = [];
  for (const relPath of files) {
    const target = resolve(root, String(relPath));
    const rel = relative(root, target);
    if (rel.startsWith("..") || rel.includes(":")) {
      throw new Error(`Path outside workspace: ${relPath}`);
    }
    const content = readFileSync(target, "utf8");
    const clipped =
      content.length > MAX_FILE_BYTES
        ? `${content.slice(0, MAX_FILE_BYTES)}\n... [truncated]`
        : content;
    sections.push(`--- ${rel.replace(/\\/g, "/")} ---\n${clipped}`);
  }
  return sections.join("\n\n");
}

async function callProvider({
  provider,
  prompt,
  system,
  model,
  temperature,
  max_tokens,
  files
}) {
  const cfg = PROVIDERS[provider];
  if (!cfg) {
    throw new Error(
      `Unknown provider '${provider}'. Valid: ${PROVIDER_NAMES.join(", ")}`
    );
  }
  const dotEnv = loadDotEnv();
  const apiKey = getApiKey(cfg.envKey, dotEnv);
  if (!apiKey) {
    throw new Error(`Missing ${cfg.envKey} in .env or environment.`);
  }

  const fileContext = readWorkspaceFiles(files);
  const fullPrompt = fileContext
    ? `${prompt}\n\nAttached workspace files:\n${fileContext}`
    : prompt;

  const messages = [];
  if (system) messages.push({ role: "system", content: String(system) });
  messages.push({ role: "user", content: fullPrompt });

  const usedModel = model || cfg.defaultModel;
  const body = {
    model: usedModel,
    messages
  };
  if (typeof temperature === "number") body.temperature = temperature;
  if (typeof max_tokens === "number") body.max_tokens = max_tokens;

  const res = await fetch(`${cfg.baseUrl}/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS)
  });

  const text = await res.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error(`[${provider}] HTTP ${res.status}: ${text.slice(0, 400)}`);
  }

  if (!res.ok) {
    const errMsg = data?.error?.message || text.slice(0, 400);
    throw new Error(`[${provider}] HTTP ${res.status}: ${errMsg}`);
  }

  const content = data?.choices?.[0]?.message?.content;
  if (!content) {
    throw new Error(`[${provider}] Empty response from ${usedModel}`);
  }
  return { provider, model: data?.model || usedModel, content };
}

const TOOLS = [
  {
    name: "llm_list_providers",
    description:
      "List configured free LLM providers, their default models, and whether an API key is present in .env.",
    inputSchema: {
      type: "object",
      properties: {}
    }
  },
  {
    name: "llm_ask",
    description:
      "Send a prompt (and optional workspace file paths) to a configured free LLM provider.",
    inputSchema: {
      type: "object",
      properties: {
        provider: {
          type: "string",
          enum: PROVIDER_NAMES,
          description: "Target provider."
        },
        prompt: {
          type: "string",
          description: "User prompt."
        },
        system: {
          type: "string",
          description: "Optional system prompt."
        },
        model: {
          type: "string",
          description: "Optional model ID override."
        },
        files: {
          type: "array",
          items: { type: "string" },
          description: "Optional relative workspace file paths to attach."
        },
        temperature: { type: "number" },
        max_tokens: { type: "number" }
      },
      required: ["provider", "prompt"]
    }
  },
  {
    name: "llm_fanout",
    description:
      "Send the same prompt in parallel to multiple free LLM providers for distributed second opinions.",
    inputSchema: {
      type: "object",
      properties: {
        providers: {
          type: "array",
          items: { type: "string", enum: PROVIDER_NAMES },
          description:
            "Providers to query in parallel (defaults to all configured providers)."
        },
        prompt: {
          type: "string",
          description: "User prompt."
        },
        system: {
          type: "string",
          description: "Optional system prompt."
        },
        files: {
          type: "array",
          items: { type: "string" },
          description: "Optional relative workspace file paths to attach."
        },
        temperature: { type: "number" },
        max_tokens: { type: "number" }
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

async function handleToolCall(name, args = {}) {
  if (name === "llm_list_providers") {
    const dotEnv = loadDotEnv();
    const lines = PROVIDER_NAMES.map((p) => {
      const cfg = PROVIDERS[p];
      const configured = Boolean(getApiKey(cfg.envKey, dotEnv));
      return `- ${p}: ${configured ? "configured" : "missing " + cfg.envKey} (default: ${cfg.defaultModel})`;
    });
    return { content: [{ type: "text", text: lines.join("\n") }] };
  }

  if (name === "llm_ask") {
    try {
      const out = await callProvider(args);
      return {
        content: [
          {
            type: "text",
            text: `[${out.provider} | ${out.model}]\n\n${out.content}`
          }
        ]
      };
    } catch (err) {
      return {
        isError: true,
        content: [
          { type: "text", text: err instanceof Error ? err.message : String(err) }
        ]
      };
    }
  }

  if (name === "llm_fanout") {
    const dotEnv = loadDotEnv();
    const targets =
      Array.isArray(args.providers) && args.providers.length > 0
        ? args.providers
        : PROVIDER_NAMES.filter((p) => Boolean(getApiKey(PROVIDERS[p].envKey, dotEnv)));

    if (targets.length === 0) {
      return {
        isError: true,
        content: [{ type: "text", text: "No providers configured in .env." }]
      };
    }

    const settled = await Promise.allSettled(
      targets.map((provider) => callProvider({ ...args, provider }))
    );

    const blocks = settled.map((res, idx) => {
      const p = targets[idx];
      if (res.status === "fulfilled") {
        return `### ${p} (${res.value.model})\n${res.value.content}`;
      }
      const msg =
        res.reason instanceof Error ? res.reason.message : String(res.reason);
      return `### ${p} (error)\n${msg}`;
    });

    return { content: [{ type: "text", text: blocks.join("\n\n---\n\n") }] };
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
  if (id === undefined || id === null) return;

  try {
    if (method === "initialize") {
      sendResult(id, {
        protocolVersion: params?.protocolVersion || "2024-11-05",
        capabilities: { tools: {} },
        serverInfo: { name: "free-llm-mcp", version: "0.1.0" }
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
