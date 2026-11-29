# Mathadu Mallige

Mathadu Mallige is an offline Windows desktop bridge built with Tauri 2. The
Rust workspace keeps the deterministic Kannada codec independent from the
desktop shell.

## Workspace

- `src/` — React and TypeScript desktop connection screen and input-mode control.
- `src-tauri/` — Tauri 2 desktop application and embedded phone page/LAN server.
- `crates/kannada_codec/` — standalone Unicode and legacy Nudi converter.

## Development

Install the frontend dependencies and start the desktop app:

```powershell
npm install
npm run tauri dev
```

The desktop window starts a local HTTP/WebSocket server and displays a QR code.
Scan it from a phone on the same Wi-Fi network to open the embedded Kannada
composer. Incoming text is currently logged in the Rust console as Unicode and
legacy Nudi; keyboard injection is not part of this milestone.

Run the codec tests with `cargo test -p kannada_codec`. Run the desktop/server
checks with `cargo test -p mathadu-mallige`.
