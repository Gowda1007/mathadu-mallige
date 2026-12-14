import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import Redis from "ioredis";

export type RelayRole = "desktop" | "phone";
export type AccessClaims = { sid: string; role: RelayRole; exp: number; nonce: string };

const PAIR_TICKET_TTL_SECONDS = 10 * 60;
const ACCESS_TOKEN_TTL_SECONDS = 15 * 60;
const SESSION_LIMIT = 4;
const SESSION_WINDOW_SECONDS = 10 * 60;
const createWindows = new Map<string, { startedAt: number; count: number }>();
let redisClient: Redis | null | undefined;

export function getRedis(): Redis | null {
  if (redisClient !== undefined) return redisClient;
  const url = process.env.REDIS_URL;
  if (!url) {
    redisClient = null;
    return null;
  }
  redisClient = new Redis(url, {
    maxRetriesPerRequest: 2,
    enableOfflineQueue: false,
    retryStrategy: (attempt) => Math.min(attempt * 200, 2_000),
  });
  redisClient.on("error", () => {});
  return redisClient;
}

export function relayConfig() {
  const secretText = process.env.MALLIGE_PAIRING_SIGNING_KEY || "";
  const key = Buffer.from(secretText, "base64");
  if (key.length < 32) throw new Error("Set MALLIGE_PAIRING_SIGNING_KEY to a base64-encoded 32-byte key.");
  const siteText = process.env.MALLIGE_PHONE_SITE_URL || "";
  const site = new URL(siteText);
  if (site.protocol !== "https:" || site.username || site.password || site.pathname !== "/" || site.search || site.hash) {
    throw new Error("MALLIGE_PHONE_SITE_URL must be an HTTPS origin without a path.");
  }
  if (process.env.NODE_ENV === "production" && !process.env.REDIS_URL) {
    throw new Error("Connect an Upstash Redis database and set REDIS_URL before deploying the relay.");
  }
  return { key, site: site.origin };
}

function allowedOrigins(): Set<string> {
  const allowed = new Set([
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
  ]);
  const configured = process.env.MALLIGE_DESKTOP_ORIGINS || "";
  for (const value of configured.split(",").map((entry) => entry.trim()).filter(Boolean)) {
    try { allowed.add(new URL(value).origin); } catch { /* Ignore malformed optional origin. */ }
  }
  try { allowed.add(new URL(process.env.MALLIGE_PHONE_SITE_URL || "").origin); } catch { /* Incomplete config is handled by relayConfig. */ }
  return allowed;
}

export function originRejected(request: Request): boolean {
  const origin = request.headers.get("origin");
  return Boolean(origin && !allowedOrigins().has(origin));
}

export function apiResponse(request: Request, status: number, body?: object): Response {
  const headers = new Headers({ "Cache-Control": "no-store, max-age=0", Vary: "Origin" });
  const origin = request.headers.get("origin");
  if (origin && allowedOrigins().has(origin)) {
    headers.set("Access-Control-Allow-Origin", origin);
    headers.set("Access-Control-Allow-Methods", "POST, OPTIONS");
    headers.set("Access-Control-Allow-Headers", "authorization, content-type");
    headers.set("Access-Control-Max-Age", "600");
  }
  if (body) headers.set("Content-Type", "application/json; charset=utf-8");
  return new Response(status === 204 ? null : JSON.stringify(body || {}), { status, headers });
}

export function preflight(request: Request): Response {
  return apiResponse(request, originRejected(request) ? 403 : 204);
}

export async function createLimited(request: Request): Promise<boolean> {
  const forwarded = request.headers.get("x-forwarded-for") || "unknown";
  const ip = forwarded.split(",")[0].trim().slice(0, 80) || "unknown";
  const key = createHash("sha256").update(ip).digest("hex");
  const redis = getRedis();
  if (redis) {
    const count = await redis.eval(
      "local n=redis.call('INCR',KEYS[1]); if n==1 then redis.call('EXPIRE',KEYS[1],ARGV[1]); end; return n",
      1,
      `mallige:limit:session:${key}`,
      SESSION_WINDOW_SECONDS,
    );
    return Number(count) <= SESSION_LIMIT;
  }
  if (process.env.NODE_ENV === "production") throw new Error("Redis is required for production pairing rate limits.");
  const now = Date.now();
  let window = createWindows.get(key);
  if (!window || now - window.startedAt >= SESSION_WINDOW_SECONDS * 1_000) {
    window = { startedAt: now, count: 0 };
    createWindows.set(key, window);
  }
  window.count += 1;
  if (createWindows.size > 512) {
    for (const [entryKey, entry] of createWindows) {
      if (now - entry.startedAt >= SESSION_WINDOW_SECONDS * 1_000) createWindows.delete(entryKey);
    }
  }
  return window.count <= SESSION_LIMIT;
}

export function createTicket(sessionId: string, expiresAt: number, key: Buffer): string {
  const nonce = randomBytes(24).toString("base64url");
  const payload = `${sessionId}.${expiresAt}.${nonce}`;
  const signature = createHmac("sha256", key).update(payload).digest("base64url");
  return `${expiresAt}.${nonce}.${signature}`;
}

export function validTicket(sessionId: string, ticket: string, key: Buffer): boolean {
  if (!/^[a-f0-9]{32}$/.test(sessionId)) return false;
  const [expiryText, nonce, signature, extra] = String(ticket).split(".");
  if (extra !== undefined || !/^\d{10,13}$/.test(expiryText || "") || !/^[A-Za-z0-9_-]{32}$/.test(nonce || "") || !/^[A-Za-z0-9_-]{43}$/.test(signature || "")) return false;
  const expiresAt = Number(expiryText);
  const now = Math.floor(Date.now() / 1_000);
  if (expiresAt < now || expiresAt > now + PAIR_TICKET_TTL_SECONDS + 30) return false;
  const expected = createHmac("sha256", key).update(`${sessionId}.${expiresAt}.${nonce}`).digest();
  const supplied = Buffer.from(signature, "base64url");
  return supplied.length === expected.length && timingSafeEqual(supplied, expected);
}

export function createAccessToken(sessionId: string, role: RelayRole, key: Buffer): string {
  const claims: AccessClaims = {
    sid: sessionId,
    role,
    exp: Math.floor(Date.now() / 1_000) + ACCESS_TOKEN_TTL_SECONDS,
    nonce: randomBytes(18).toString("base64url"),
  };
  const encoded = Buffer.from(JSON.stringify(claims)).toString("base64url");
  const signature = createHmac("sha256", key).update(encoded).digest("base64url");
  return `${encoded}.${signature}`;
}

export function verifyAccessToken(token: string, key: Buffer): AccessClaims | null {
  if (token.length > 1_024) return null;
  const [encoded, signature, extra] = token.split(".");
  if (!encoded || !signature || extra !== undefined) return null;
  const expected = createHmac("sha256", key).update(encoded).digest();
  let supplied: Buffer;
  let claims: AccessClaims;
  try {
    supplied = Buffer.from(signature, "base64url");
    claims = JSON.parse(Buffer.from(encoded, "base64url").toString("utf8")) as AccessClaims;
  } catch { return null; }
  if (supplied.length !== expected.length || !timingSafeEqual(supplied, expected)) return null;
  const now = Math.floor(Date.now() / 1_000);
  if (!/^[a-f0-9]{32}$/.test(claims.sid) || (claims.role !== "phone" && claims.role !== "desktop") || !Number.isInteger(claims.exp) || claims.exp < now || claims.exp > now + ACCESS_TOKEN_TTL_SECONDS + 30 || typeof claims.nonce !== "string") return null;
  return claims;
}

export function relayUrl(site: string): string {
  const url = new URL(site);
  url.protocol = "wss:";
  url.pathname = "/api/relay";
  url.search = "";
  url.hash = "";
  return url.toString();
}

export async function publicRelayStatus() {
  if (!process.env.REDIS_URL) {
    return {
      app: "Mathadu Mallige Phone Relay",
      relay: process.env.NODE_ENV === "production" ? "needs-redis" : "local-preview-only",
    };
  }
  try {
    await getRedis()?.ping();
    return { app: "Mathadu Mallige Phone Relay", relay: "ready" };
  } catch {
    return { app: "Mathadu Mallige Phone Relay", relay: "redis-unavailable" };
  }
}
