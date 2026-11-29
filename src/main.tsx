import { createRoot } from "react-dom/client";
import { invoke } from "@tauri-apps/api/core";
import { useEffect, useState } from "react";
import "./style.css";

type InputMode = "unicode" | "nudi";

interface ServerInfo {
  lanIp: string;
  port: number;
  token: string;
  url: string;
  qrSvg: string;
  mode: InputMode;
}

function App() {
  const [server, setServer] = useState<ServerInfo | null>(null);
  const [mode, setMode] = useState<InputMode>("unicode");
  const [error, setError] = useState("");

  useEffect(() => {
    invoke<ServerInfo>("get_server_info")
      .then((info) => {
        setServer(info);
        setMode(info.mode);
      })
      .catch((reason: unknown) => setError(String(reason)));
  }, []);

  async function changeMode(nextMode: InputMode) {
    try {
      await invoke("set_input_mode", { mode: nextMode });
      setMode(nextMode);
      setError("");
    } catch (reason) {
      setError(String(reason));
    }
  }

  return (
    <main className="desktop-shell">
      <header className="desktop-header">
        <div className="desktop-brand">
          <span className="desktop-mark" aria-hidden="true">ಮ</span>
          <div>
            <p className="desktop-title">ಮಾತಾಡು ಮಲ್ಲಿಗೆ</p>
            <p className="desktop-subtitle">Kannada phone-to-PC bridge</p>
          </div>
        </div>
        <span className="offline-label"><span /> Local network only</span>
      </header>

      <section className="desktop-content">
        <div className="desktop-copy">
          <p className="desktop-kannada" lang="kn">ನಿಮ್ಮ ಮಾತು, ನಿಮ್ಮ ಕಂಪ್ಯೂಟರ್‌ನಲ್ಲಿ</p>
          <h1>Speak on your phone.<br />Keep typing on your PC.</h1>
          <p className="desktop-description">
            Connect your phone to the same Wi-Fi, then scan this code to open the Kannada composer.
          </p>

          <div className="mode-control">
            <div>
              <h2>PC typing mode</h2>
              <p>Choose how Kannada text is prepared for the PC.</p>
            </div>
            <div className="mode-buttons" role="group" aria-label="PC typing mode">
              <button
                type="button"
                aria-pressed={mode === "unicode"}
                onClick={() => changeMode("unicode")}
              >
                Unicode
              </button>
              <button
                type="button"
                aria-pressed={mode === "nudi"}
                onClick={() => changeMode("nudi")}
              >
                Legacy Nudi
              </button>
            </div>
          </div>
        </div>

        <aside className="qr-panel" aria-label="Phone connection QR code">
          {server ? (
            <>
              <div
                className="qr-code"
                role="img"
                aria-label="QR code for connecting your phone"
                dangerouslySetInnerHTML={{ __html: server.qrSvg }}
              />
              <p className="qr-instruction">Scan to connect</p>
              <p className="server-address">{server.url}</p>
            </>
          ) : (
            <div className="qr-loading" role="status">
              <span className="loading-mark" aria-hidden="true">ಮ</span>
              <p>{error ? "The local server could not start." : "Starting local server…"}</p>
            </div>
          )}
        </aside>
      </section>

      {error && <p className="desktop-error" role="alert">{error}</p>}

      <footer className="desktop-footer">
        <span className="footer-dot" aria-hidden="true" />
        Text moves only across your local network. No cloud connection.
      </footer>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
