import { createRoot } from "react-dom/client";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useEffect, useState } from "react";
import "./style.css";

type InputMode = "unicode" | "nudi";
interface ConnectionInfo {
  qrSvg: string;
  lanUrl: string;
  sessionToken: string;
  mode: InputMode;
  connectedClients: number;
  lastUnicode: string;
  lastNudi: string;
}

function App() {
  const [info, setInfo] = useState<ConnectionInfo | null>(null);
  const [mode, setMode] = useState<InputMode>("unicode");
  const [clients, setClients] = useState(0);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState("");

  const refresh = async () => {
    try {
      const next = await invoke<ConnectionInfo>("get_connection_info");
      setInfo(next);
      setMode(next.mode);
      setClients(next.connectedClients);
      setError("");
    } catch (reason) { setError(String(reason)); }
  };

  useEffect(() => {
    void refresh();
    const unlisteners = [
      listen<number>("connection_state", (event) => setClients(event.payload)),
      listen<[string, string]>("quick_test", (event) => setInfo((current) => current ? { ...current, lastUnicode: event.payload[0], lastNudi: event.payload[1] } : current)),
      listen<InputMode>("mode_changed", (event) => setMode(event.payload)),
      listen("token_reset", () => void refresh()),
    ];
    return () => { void Promise.all(unlisteners).then((cleanup) => cleanup.forEach((dispose) => dispose())); };
  }, []);

  async function changeMode(next: InputMode) {
    try {
      await invoke("set_output_mode", { mode: next });
      setMode(next);
      setError("");
    } catch (reason) { setError(String(reason)); }
  }

  async function copyLink() {
    if (!info) return;
    try {
      await navigator.clipboard.writeText(info.lanUrl);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch { setError("Could not copy the LAN link. Select and copy it below."); }
  }

  async function resetToken() {
    try {
      const next = await invoke<ConnectionInfo>("reset_session_token");
      setInfo(next);
      setClients(next.connectedClients);
      setError("");
    } catch (reason) { setError(String(reason)); }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand-lockup">
          <span className="brand-mark" aria-hidden="true">ಮ</span>
          <div><h1>Mathadu Mallige</h1><p>Modern Kannada Voice. Classic Nudi Support.</p></div>
        </div>
        <span className="network-note"><i /> Local Wi-Fi</span>
      </header>

      <section className="workspace" aria-label="Phone connection">
        <div className="connection-column">
          <div className={`connection-status ${clients > 0 ? "is-connected" : ""}`} role="status">
            <span className="status-dot" />
            <span>{clients > 0 ? "Connected" : "Waiting for phone..."}</span>
            {clients > 0 && <small>{clients} phone{clients === 1 ? "" : "s"}</small>}
          </div>
          <h2>Speak from your phone.<br /><span>Type on your PC.</span></h2>
          <p className="intro">Scan the code with a phone on this Wi-Fi network. Kannada text will appear wherever your PC cursor is.</p>

          <div className="mode-block">
            <div className="mode-heading"><span>PC typing mode</span><span className="mode-hint">Changes apply instantly</span></div>
            <div className="mode-switch" role="group" aria-label="PC typing mode">
              <button type="button" aria-pressed={mode === "unicode"} onClick={() => void changeMode("unicode")}>
                <b>Unicode</b><small>Modern apps</small>
              </button>
              <button type="button" aria-pressed={mode === "nudi"} onClick={() => void changeMode("nudi")}>
                <b>Legacy Nudi ASCII</b><small>Classic Nudi apps</small>
              </button>
            </div>
          </div>

          {info && <div className="link-actions">
            <button className="primary-action" type="button" onClick={() => void copyLink()}>{copied ? "Link copied" : "Copy LAN Link"}</button>
            <button className="quiet-action" type="button" onClick={() => void resetToken()}>Reset Token</button>
          </div>}
        </div>

        <aside className="qr-column">
          <div className="qr-frame">
            {info ? <div className="qr-code" role="img" aria-label="QR code to connect a phone" dangerouslySetInnerHTML={{ __html: info.qrSvg }} /> : <div className="qr-placeholder">ಮ</div>}
          </div>
          <p className="scan-label">Scan to connect</p>
          {info && <>
            <p className="lan-link">{info.lanUrl}</p>
            <p className="token-line">Session token <strong>{info.sessionToken}</strong></p>
          </>}
        </aside>
      </section>

      <details className="quick-test">
        <summary><span className="test-glyph" aria-hidden="true">Aa</span><span><b>Quick Test</b><small>See the latest text received from your phone</small></span><span className="expand-label">Show</span></summary>
        <div className="test-results">
          <div><span>Unicode</span><p lang="kn">{info?.lastUnicode || "No text received yet"}</p></div>
          <div><span>Legacy Nudi ASCII</span><p>{info?.lastNudi || "—"}</p></div>
        </div>
      </details>

      {error && <p className="error-message" role="alert">{error}</p>}
      <footer><span className="footer-flower" aria-hidden="true">✿</span> Your words stay on your local network.</footer>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
