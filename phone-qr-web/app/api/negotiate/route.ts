import { apiResponse, createAccessToken, originRejected, preflight, relayConfig, relayUrl, validTicket } from "../_shared";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function OPTIONS(request: Request) { return preflight(request); }

export async function POST(request: Request) {
  try {
    if (originRejected(request)) return apiResponse(request, 403, { error: "This app origin is not allowed." });
    const { key, site } = relayConfig();
    const body = await request.json().catch(() => ({}));
    const sessionId = typeof body.sessionId === "string" ? body.sessionId : "";
    const match = /^Bearer ([A-Za-z0-9_.-]{70,160})$/.exec(request.headers.get("authorization") || "");
    if (!match || !validTicket(sessionId, match[1], key)) {
      return apiResponse(request, 401, { error: "This QR session is invalid or expired. Scan a new code from your PC." });
    }
    return apiResponse(request, 200, {
      token: createAccessToken(sessionId, "phone", key),
      relayUrl: relayUrl(site),
      group: sessionId,
    });
  } catch {
    return apiResponse(request, 503, { error: "Could not open the Vercel relay session." });
  }
}
