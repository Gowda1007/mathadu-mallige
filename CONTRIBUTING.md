# Contributing

Thanks for your interest in Mathadu Mallige. The project is in early
development, so please open an issue before making a large or phase-changing
contribution.

## Development setup

The desktop application targets Windows 11 and uses Tauri 2, Rust, Node.js, and
npm. Follow the [Tauri v2 Windows prerequisites](https://v2.tauri.app/start/prerequisites/)
before starting development.

```powershell
npm install
npm run tauri dev
```

## Before opening a pull request

Run the relevant checks from the repository root:

```powershell
cargo test --workspace
cargo clippy --workspace --all-targets
cargo fmt --check
```

For changes that affect the desktop UI, IPC, or runtime behavior, also verify
them with `npm run tauri dev` on Windows and describe what you tested. Do not
claim an unverified milestone is complete.

Keep pull requests focused and include:

- The user-visible or technical reason for the change.
- Tests or manual verification performed, including anything not tested.
- Screenshots only when useful, with tokens and personal information removed.

## Project-specific expectations

- Keep the application offline: no cloud APIs, telemetry, or external network
  calls from app features.
- Never add dictated text, pairing tokens, or user keystrokes to logs, fixtures,
  issues, screenshots, or test reports. Use synthetic text in tests.
- Keep the Kannada codec deterministic and independent of Tauri and Windows.
- Do not implement future roadmap phases early; check `PROGRESS.md` and discuss
  scope in an issue first.
- Keep third-party code, mappings, fonts, and other assets under their original
  licenses and include required attribution. See
  [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

## Licensing contributions

The project is distributed under GPL-3.0-or-later. By submitting a contribution,
you agree that it may be distributed under those terms. Do not submit material
you do not have the right to contribute. Any third-party material must have a
compatible license and clear attribution; disclose its source and license in
the pull request.

