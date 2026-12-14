import { randomBytes } from "node:crypto";
import { apiResponse, createAccessToken, createLimited, createTicket, originRejected, preflight, relayConfig, relayUrl } from "../_shared";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function OPTIONS(request: Request) { return preflight(request); }

export async function POST(request: Request) {
  try {
    if (originRejected(request)) return apiResponse(request, 403, { error: "This app origin is not allowed." });
    const { key, site } = relayConfig();
    const body = await request.json().catch(() => ({}));
    if (typeof body.siteUrl !== "string" || new URL(body.siteUrl).origin !== site) {
      return apiResponse(request, 400, { error: "The phone site must match the Vercel site configured for this relay." });
    }
    if (!await createLimited(request)) return apiResponse(request, 429, { error: "Too many pairing sessions. Try again later." });
    const sessionId = randomBytes(16).toString("hex");
    const expiresAt = Math.floor(Date.now() / 1_000) + 10 * 60;
    const ticket = createTicket(sessionId, expiresAt, key);
    const phoneUrl = new URL("/", site);
    phoneUrl.searchParams.set("s", sessionId);
    phoneUrl.hash = new URLSearchParams({ p: ticket }).toString();
    return apiResponse(request, 200, {
      sessionId,
      group: sessionId,
      desktopToken: createAccessToken(sessionId, "desktop", key),
      relayUrl: relayUrl(site),
      phoneUrl: phoneUrl.toString(),
      expiresAt,
    });
  } catch {
    return apiResponse(request, 503, { error: "The Vercel relay is not configured. Check its environment variables and Redis connection." });
  }
}
