# Mathadu Mallige

Mathadu Mallige is an offline Windows desktop bridge built with Tauri 2. The
Rust workspace keeps the deterministic Kannada codec independent from the
desktop shell.

> **Development status:** This project is in early development. Some milestones
> and runtime/security checks are still pending; there is no stable release yet.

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
composer. Focus the PC application where you want text entered before using the
phone. Unicode mode sends UTF-16 input; Legacy Nudi mode converts text with the
local codec, maps the CP1252 C1 range explicitly, and sends glyphs through
Win32 `SendInput` using Unicode input events. The target application must accept
simulated keyboard input; elevated applications may reject input from a
non-elevated bridge.

Run the codec tests with `cargo test -p kannada_codec`. Run the desktop/server
checks with `cargo test -p mathadu-mallige`.

## Contributing

Contributions and bug reports are welcome. Read [CONTRIBUTING.md](./CONTRIBUTING.md)
and our [Code of Conduct](./CODE_OF_CONDUCT.md) before participating. Please use
synthetic examples only: never include dictated text, pairing tokens, private
IP addresses, or other sensitive information in issues, pull requests,
screenshots, or logs.

## Security

This project has not completed its security-hardening milestone. Do not use it
with sensitive content or assume it has been security-audited. See
[SECURITY.md](./SECURITY.md) for private vulnerability reporting.

## License

Mathadu Mallige and its Rust workspace crates are licensed under
GPL-3.0-or-later. See [LICENSE](./LICENSE). Third-party mapping data and
adapted material retain their own attribution and license terms; see
[THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
