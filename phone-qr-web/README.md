# Mathadu Mallige Phone Relay

This is the full-stack phone companion for Mathadu Mallige. Deploy this folder as a Next.js project on Vercel. The phone captures microphone audio in the browser, Vercel relays encrypted-in-transit WebSocket frames, and the Windows app runs the local ONNX model and types the result. Audio is not sent to an ASR provider or stored by this app.

## Deploy to Vercel

1. Import the repository into Vercel and set **Root Directory** to `phone-qr-web`.
2. Add an Upstash Redis database from the Vercel Marketplace. Connect it to this project and expose its `REDIS_URL` environment variable. Redis Pub/Sub carries room messages between Vercel function instances; process memory alone cannot do that reliably.
3. Add these environment variables for Production, Preview, and Development as appropriate:

   - `MALLIGE_PHONE_SITE_URL` — the public HTTPS origin, such as `https://mallige.nithyanandagowda.tech`.
   - `MALLIGE_PAIRING_SIGNING_KEY` — a base64-encoded random key containing at least 32 bytes. Generate one locally with PowerShell:

     ```powershell
     $bytes = New-Object byte[] 32
     [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
     [Convert]::ToBase64String($bytes)
     ```

   - `REDIS_URL` — injected by the Redis integration. Keep it in Vercel environment settings and local `.env.local`; never commit it.
   - `MALLIGE_DESKTOP_ORIGINS` — optional comma-separated app origins. The Tauri origins `tauri://localhost`, `http://tauri.localhost`, and `https://tauri.localhost` are allowed by default.

4. Add the custom domain in Vercel, then set `MALLIGE_PHONE_SITE_URL` to that exact HTTPS origin and redeploy.
5. Keep Fluid Compute enabled. For low latency in India, this project selects Vercel's Mumbai region (`bom1`); choose the closest supported Redis region as well.
6. In Mallige, enter the deployed site origin in the phone relay field and create a cross-network QR code.

Vercel closes Hobby WebSocket connections after five minutes. The phone page and desktop must request a fresh QR session after that connection window. Keep audio captures at or below 30 seconds; Mallige transcribes locally.

## Local preview

```powershell
npm.cmd install
npm.cmd run dev
```

The page preview works locally. To exercise the Vercel-specific WebSocket upgrade and cross-instance relay, deploy a Preview deployment; Vercel's Next.js WebSocket upgrade helper is platform-specific. `/api/health` reports whether the relay environment is configured.

## Security and resource behavior

- Pairing tickets are short-lived, live in the QR URL fragment, and are exchanged for short-lived signed socket tokens over HTTPS.
- Socket tokens are sent in the first WebSocket message instead of the URL, keeping them out of request paths.
- Every relay frame is authenticated, size-limited, and limited to the phone/desktop message types needed by Mallige.
- Session-creation requests are rate-limited through Redis. Redis Pub/Sub relays frames between function instances; audio is not written into Redis keys or retained as history.
- Same-Wi-Fi phone streaming remains local and continues to use Mallige's desktop LAN server. The Vercel relay is only for cross-network sessions.
- Redis and Vercel usage are subject to their current free-tier quotas. Monitor bandwidth and function duration if phone streaming becomes frequent.
