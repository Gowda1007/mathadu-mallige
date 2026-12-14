import { NextResponse } from "next/server";
import { publicRelayStatus } from "../_shared";

export const dynamic = "force-dynamic";

export async function GET() {
  const state = await publicRelayStatus();
  const ready = state.relay === "ready";
  return NextResponse.json(state, { status: ready ? 200 : 503, headers: { "Cache-Control": "no-store" } });
}
