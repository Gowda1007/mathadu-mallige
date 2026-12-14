import { experimental_upgradeWebSocket, type WebSocketData } from "@vercel/functions";
import Redis from "ioredis";
import WebSocket from "ws";
import { getRedis, originRejected, relayConfig, verifyAccessToken, type AccessClaims, type RelayRole } from "../_shared";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

const MAX_AUDIO_BYTES = 16_000 * 2 * 30;
const MAX_BINARY_FRAME_BYTES = 32 * 1024;
const VALID_MODES = new Set(["unprompted", "formal", "casual", "kanglish"]);

type Peer = {
  socket: WebSocket;
  claims: AccessClaims;
  recording: boolean;
  recordingBytes: number;
  recordingStartedAt: number;
};
type RelayPacket =
  | { kind: "json"; from: RelayRole; data: Record<string, unknown> }
  | { kind: "binary"; from: RelayRole; data: string }
  | { kind: "presence"; from: RelayRole; connected: boolean };

const rooms = new Map<string, Set<Peer>>();
const roomCounts = new Map<string, number>();
let subscriber: Redis | null = null;
const subscriptionJobs = new Map<string, Promise<void>>();

function roomChannel(sessionId: string) { return `mallige:relay:${sessionId}`; }

function sendJson(socket: WebSocket, value: unknown) {
  if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(value));
}

function dispatch(sessionId: string, packetText: string) {
  let packet: RelayPacket;
  try { packet = JSON.parse(packetText) as RelayPacket; } catch { return; }
  const peers = rooms.get(sessionId);
  if (!peers) return;
  for (const peer of peers) {
    if (peer.claims.role === packet.from) continue;
    if (packet.kind === "presence") sendJson(peer.socket, { type: "peer_state", role: packet.from, connected: packet.connected });
    else if (packet.kind === "json") sendJson(peer.socket, packet.data);
    else if (peer.socket.readyState === WebSocket.OPEN) peer.socket.send(Buffer.from(packet.data, "base64"));
  }
}

function getSubscriber(): Redis | null {
  const publisher = getRedis();
  if (!publisher) return null;
  if (subscriber) return subscriber;
  subscriber = publisher.duplicate();
  subscriber.on("error", () => {});
  subscriber.on("message", (channel, message) => {
    const sessionId = channel.slice("mallige:relay:".length);
    dispatch(sessionId, message);
  });
  return subscriber;
}

async function subscribeSession(sessionId: string) {
  const sub = getSubscriber();
  if (!sub) return;
  const channel = roomChannel(sessionId);
  const count = roomCounts.get(sessionId) || 0;
  if (count > 0) {
    roomCounts.set(sessionId, count + 1);
    return;
  }
  const existing = subscriptionJobs.get(sessionId);
  if (existing) await existing;
  else {
    const job = sub.subscribe(channel).then(() => {});
    subscriptionJobs.set(sessionId, job);
    try { await job; } finally { subscriptionJobs.delete(sessionId); }
  }
  roomCounts.set(sessionId, (roomCounts.get(sessionId) || 0) + 1);
}

async function publishPacket(sessionId: string, packet: RelayPacket) {
  const serialized = JSON.stringify(packet);
  const redis = getRedis();
  if (redis) await redis.publish(roomChannel(sessionId), serialized);
  else if (process.env.NODE_ENV !== "production") dispatch(sessionId, serialized);
  else throw new Error("The relay Redis connection is unavailable.");
}

function addPeer(peer: Peer) {
  const peers = rooms.get(peer.claims.sid) || new Set<Peer>();
  peers.add(peer);
  rooms.set(peer.claims.sid, peers);
}

async function removePeer(peer: Peer) {
  const sessionId = peer.claims.sid;
  const peers = rooms.get(sessionId);
  peers?.delete(peer);
  if (peers?.size === 0) rooms.delete(sessionId);
  const count = Math.max(0, (roomCounts.get(sessionId) || 1) - 1);
  if (count > 0) roomCounts.set(sessionId, count);
  else {
    roomCounts.delete(sessionId);
    try { await getSubscriber()?.unsubscribe(roomChannel(sessionId)); } catch { /* The socket is already closing. */ }
  }
  try { await publishPacket(sessionId, { kind: "presence", from: peer.claims.role, connected: false }); } catch { /* Best effort during close. */ }
}

function parseJson(data: WebSocketData): Record<string, unknown> | null {
  try {
    const value = JSON.parse(data.toString()) as unknown;
    return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : null;
  } catch { return null; }
}

function validPhoneControl(message: Record<string, unknown>, peer: Peer): boolean {
  switch (message.type) {
    case "audio_start":
      if (peer.recording || !VALID_MODES.has(String(message.mode)) || message.sampleRate !== 16_000) return false;
      peer.recording = true;
      peer.recordingBytes = 0;
      peer.recordingStartedAt = Date.now();
      return true;
    case "audio_end":
      if (!peer.recording) return false;
      peer.recording = false;
      return true;
    case "text_edit":
      return typeof message.insert === "string" && message.insert.length <= 4_096
        && Number.isInteger(message.deleteCount) && Number(message.deleteCount) >= 0 && Number(message.deleteCount) <= 256;
    default:
      return false;
  }
}

function validDesktopControl(message: Record<string, unknown>): boolean {
  if (message.type === "transcription") return typeof message.text === "string" && message.text.length <= 8_192;
  if (message.type === "audio_error") return typeof message.message === "string" && message.message.length <= 1_024;
  return false;
}

async function handleFrame(peer: Peer, data: WebSocketData, isBinary: boolean) {
  if (isBinary) {
    if (peer.claims.role !== "phone" || !peer.recording) return peer.socket.close(1008, "Audio must start before streaming.");
    const chunk = Buffer.isBuffer(data) ? data : Buffer.from(data as ArrayBuffer);
    if (chunk.length === 0 || chunk.length > MAX_BINARY_FRAME_BYTES || Date.now() - peer.recordingStartedAt > 30_000 || peer.recordingBytes + chunk.length > MAX_AUDIO_BYTES) {
      peer.recording = false;
      try { await publishPacket(peer.claims.sid, { kind: "json", from: "phone", data: { type: "audio_error", message: "Phone recording exceeded the 30 second limit." } }); } catch { /* Report by closing below. */ }
      return peer.socket.close(1009, "Audio recording too large.");
    }
    peer.recordingBytes += chunk.length;
    await publishPacket(peer.claims.sid, { kind: "binary", from: "phone", data: chunk.toString("base64") });
    return;
  }

  if (data.toString().length > 16_384) return peer.socket.close(1009, "Relay message too large.");
  const message = parseJson(data);
  if (!message) return peer.socket.close(1003, "Expected JSON control message.");
  const allowed = peer.claims.role === "phone" ? validPhoneControl(message, peer) : validDesktopControl(message);
  if (!allowed) return peer.socket.close(1008, "Unsupported relay message.");
  await publishPacket(peer.claims.sid, { kind: "json", from: peer.claims.role, data: message });
}

export async function GET(request: Request) {
  if (originRejected(request)) return new Response("Origin not allowed", { status: 403 });
  try {
    relayConfig();
    if (process.env.NODE_ENV === "production" && !getRedis()) throw new Error("Redis is required.");
  } catch {
    return Response.json({ error: "The Vercel relay is not configured." }, { status: 503, headers: { "Cache-Control": "no-store" } });
  }

  return experimental_upgradeWebSocket((socket) => {
    let peer: Peer | null = null;
    let closing = false;
    const authTimer = setTimeout(() => socket.close(1008, "Authentication timeout."), 5_000);

    socket.on("message", (data: WebSocketData, isBinary: boolean) => {
      if (!peer) {
        if (isBinary || data.toString().length > 2_000) return socket.close(1008, "Authentication required.");
        const auth = parseJson(data);
        if (auth?.type !== "auth" || typeof auth.token !== "string") return socket.close(1008, "Authentication required.");
        let claims: AccessClaims | null = null;
        try { claims = verifyAccessToken(auth.token, relayConfig().key); } catch { /* Configuration errors fail closed. */ }
        if (!claims) return socket.close(1008, "Session token is invalid or expired.");
        peer = { socket, claims, recording: false, recordingBytes: 0, recordingStartedAt: 0 };
        clearTimeout(authTimer);
        addPeer(peer);
        void (async () => {
          try {
            await subscribeSession(claims!.sid);
            sendJson(socket, { type: "ready", role: claims!.role });
            await publishPacket(claims!.sid, { kind: "presence", from: claims!.role, connected: true });
          } catch {
            sendJson(socket, { type: "error", message: "The relay could not join this session. Try again." });
            socket.close(1011, "Relay unavailable.");
          }
        })();
        return;
      }
      if (closing) return;
      void handleFrame(peer, data, isBinary).catch(() => socket.close(1011, "Relay unavailable."));
    });

    const cleanup = () => {
      if (closing) return;
      closing = true;
      clearTimeout(authTimer);
      if (peer) void removePeer(peer);
    };
    socket.on("close", cleanup);
    socket.on("error", cleanup);
  });
}
