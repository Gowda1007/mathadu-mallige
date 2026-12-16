import { NextRequest, NextResponse } from "next/server";

const MAX_WAV_BYTES = 3 * 1024 * 1024;

export async function GET() {
  const renderUrl = (process.env.RENDER_ASR_URL || "").trim();
  return NextResponse.json(
    { configured: renderUrl.length > 0 },
    { headers: { "Cache-Control": "no-store" } },
  );
}

export async function POST(request: NextRequest) {
  const renderUrl = (process.env.RENDER_ASR_URL || "").trim().replace(/\/+$/, "");
  if (!renderUrl) {
    return NextResponse.json(
      { error: "RENDER_ASR_URL is not configured on the host server." },
      { status: 503 },
    );
  }

  const contentLength = Number(request.headers.get("content-length") || "0");
  if (contentLength > MAX_WAV_BYTES) {
    return NextResponse.json({ error: "Audio payload too large." }, { status: 413 });
  }

  const reader = request.body?.getReader();
  if (!reader) {
    return NextResponse.json({ error: "Missing audio payload." }, { status: 400 });
  }
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      totalBytes += value.byteLength;
      if (totalBytes > MAX_WAV_BYTES) {
        await reader.cancel().catch(() => {});
        return NextResponse.json({ error: "Audio payload too large." }, { status: 413 });
      }
      chunks.push(value);
    }
  }
  if (totalBytes === 0) {
    return NextResponse.json({ error: "Invalid audio payload size." }, { status: 400 });
  }
  const wavBytes = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    wavBytes.set(chunk, offset);
    offset += chunk.byteLength;
  }

  const headers: Record<string, string> = {
    "Content-Type": request.headers.get("content-type") || "audio/wav",
  };
  const token = (process.env.RENDER_ASR_TOKEN || "").trim();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const mode = request.nextUrl.searchParams.get("mode") || "casual";
  try {
    const upstream = await fetch(`${renderUrl}/transcribe?mode=${encodeURIComponent(mode)}`, {
      method: "POST",
      headers,
      body: wavBytes,
      signal: AbortSignal.timeout(25_000),
    });

    if (!upstream.ok) {
      const detail = await upstream.text().catch(() => "");
      return NextResponse.json(
        { error: detail || `Render ASR returned ${upstream.status}` },
        { status: 502 },
      );
    }

    const payload = await upstream.json().catch(() => null);
    if (!payload || typeof payload !== "object") {
      return NextResponse.json({ error: "Invalid response from Render ASR." }, { status: 502 });
    }
    return NextResponse.json(
      { text: typeof (payload as { text?: unknown }).text === "string" ? (payload as { text: string }).text : "" },
      { headers: { "Cache-Control": "no-store" } },
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Render ASR request failed.";
    return NextResponse.json({ error: msg }, { status: 502 });
  }
}
