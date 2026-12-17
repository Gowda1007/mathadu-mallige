import { createRoot } from "react-dom/client";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { useEffect, useRef, useState } from "react";
import { UI_COPY, resolveUiLang, type UiLangPref } from "./i18n";
import "./style.css";

type InputMode = "unicode" | "nudi";
type MicSource = "phone" | "pc";
type AsrMode = "formal" | "casual" | "kanglish" | "unprompted";
type AsrStatus = {
  asrReady: boolean;
  modelReady: boolean;
  modelDir: string;
  lexiconReady: boolean;
  suiteReady: boolean;
  maxClipSeconds: number;
  modes: string[];
};
type AppView = "main" | "settings";
type SettingsTab = "general" | "typing" | "fonts" | "updates";
type PillAnim = "flower" | "waves" | "halo";
type PillIntensity = "gentle" | "balanced" | "vivid";
type FlowerPalette = "mallige" | "sampige" | "sevantige" | "kanakaambara" | "neelambari";
type FlowerChoice = "seasonal" | FlowerPalette;

function getSeasonalFlower(date = new Date()): { flower: FlowerPalette; en: string; kn: string } {
  const m = date.getMonth(); // 0=Jan..11=Dec
  if (m === 11) return { flower: "sevantige", en: "Sevantige (Winter)", kn: "ಸೇವಂತಿಗೆ (ಚಳಿಗಾಲ)" };
  if (m === 0 || m === 1) return { flower: "mallige", en: "Mallige (Winter)", kn: "ಮಲ್ಲಿಗೆ (ಶಿಶಿರ)" };
  if (m >= 2 && m <= 4) return { flower: "mallige", en: "Mallige (Summer)", kn: "ಮಲ್ಲಿಗೆ (ಬೇಸಿಗೆ)" };
  if (m === 5 || m === 6) return { flower: "sampige", en: "Sampige (Monsoon)", kn: "ಸಂಪಿಗೆ (ಮಳೆಗಾಲ)" };
  if (m === 7 || m === 8) return { flower: "neelambari", en: "Neelambari (Monsoon)", kn: "ನೀಲಾಂಬರಿ (ಮಳೆಗಾಲ)" };
  if (m === 9) return { flower: "kanakaambara", en: "Kanakaambara (Festive)", kn: "ಕನಕಾಂಬರ (ಶರತ್)" };
  return { flower: "sevantige", en: "Sevantige (Festive)", kn: "ಸೇವಂತಿಗೆ (ಶರತ್)" };
}

function PhoneIcon({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ flexShrink: 0 }}>
      <rect x="6" y="2" width="12" height="20" rx="2.5" />
      <line x1="12" y1="18" x2="12.01" y2="18" />
    </svg>
  );
}

function KeyboardIcon({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ flexShrink: 0 }}>
      <rect x="2" y="5" width="20" height="14" rx="2" />
      <path d="M6 9h.01M10 9h.01M14 9h.01M18 9h.01M6 13h.01M10 13h.01M14 13h.01M18 13h.01M8 16h8" />
    </svg>
  );
}

function MalligeIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" style={{ flexShrink: 0, filter: "drop-shadow(0 1px 2px rgba(0,0,0,0.28))" }}>
      {[0, 51, 102, 153, 204, 255, 306].map((deg) => (
        <ellipse key={deg} cx="16" cy="7.5" rx="3.2" ry="6.2" fill="#ffffff" opacity="0.96" transform={`rotate(${deg} 16 16)`} />
      ))}
      <circle cx="16" cy="16" r="3.6" fill="#eab308" />
    </svg>
  );
}
type ThemeMode = "system" | "dark" | "light";
type TypingLayout = "off" | "phonetic" | "kagapa" | "inscript";

interface ActiveAppContext {
  processName: string;
  keyboardLayoutId: string;
  keyboardLayoutLabel: string;
  isWordOrDtp: boolean;
  isLegacyDtp?: boolean;
  recommendedMode?: string;
  recommendedFontId?: string;
}

interface LanInterface {
  name: string;
  ip: string;
  isVpn: boolean;
}

interface LegacyFontInfo {
  id: string;
  label: string;
}

interface FontFamilyStatus {
  id: string;
  label: string;
  installed: boolean;
  matchedFiles: string[];
  officialUrl: string | null;
  licenseNote: string;
  guide: string;
}

interface FontDetectionReport {
  os: string;
  fontInstallDir: string;
  installedCount: number;
  families: FontFamilyStatus[];
}

interface FontInstallResult {
  installedFiles: string[];
  targetDir: string;
  note: string;
}

interface DownloadFontCandidate {
  filename: string;
  path: string;
  sizeKb: number;
}

interface ConnectionInfo {
  qrSvg: string;
  lanUrl: string;
  lanIp: string;
  vpnDetected: boolean;
  vpnHint: string | null;
  sessionToken: string;
  mode: InputMode;
  legacyFont: string;
  pasteFallback: boolean;
  connectedClients: number;
  lastUnicode: string;
  lastNudi: string;
}

function PetalsOverlay() {
  const [payload, setPayload] = useState<{ active: boolean; flower: FlowerPalette; dark: boolean }>({
    active: true,
    flower: "mallige",
    dark: false,
  });

  useEffect(() => {
    document.documentElement.dataset.theme = payload.dark ? "dark" : "light";
    document.documentElement.dataset.flower = payload.flower;
  }, [payload]);

  useEffect(() => {
    const unlisten = listen<{ active: boolean; flower: FlowerPalette; dark: boolean }>(
      "petals_overlay_update",
      (e) => setPayload(e.payload)
    );
    return () => { void unlisten.then((dispose) => dispose()); };
  }, []);

  if (!payload.active) return null;
  const petals = [
    { left: "9%", dur: "9s", delay: "-1s", size: 12 },
    { left: "23%", dur: "11s", delay: "-4s", size: 16 },
    { left: "39%", dur: "10s", delay: "-2s", size: 10 },
    { left: "56%", dur: "12s", delay: "-6s", size: 15 },
    { left: "73%", dur: "9.5s", delay: "-3s", size: 13 },
    { left: "89%", dur: "11.5s", delay: "-5s", size: 18 },
  ];
  return (
    <div className="petal-breeze is-snowfall" style={{ background: "transparent" }} aria-hidden="true">
      {petals.map((p, i) => (
        <svg
          key={i}
          className="breeze-petal"
          width={p.size}
          height={p.size}
          viewBox="0 0 32 32"
          style={{ left: p.left, animationDuration: p.dur, animationDelay: p.delay }}
        >
          {[0, 51, 102, 153, 204, 255, 306].map((deg) => (
            <ellipse key={deg} cx="16" cy="7.5" rx="3.2" ry="6.2" fill="currentColor" transform={`rotate(${deg} 16 16)`} />
          ))}
          <circle cx="16" cy="16" r="3.2" fill="#eab308" opacity="0.9" />
        </svg>
      ))}
    </div>
  );
}

function App() {
  const [info, setInfo] = useState<ConnectionInfo | null>(null);
  const [interfaces, setInterfaces] = useState<LanInterface[]>([]);
  const [fonts, setFonts] = useState<LegacyFontInfo[]>([]);
  const [fontReport, setFontReport] = useState<FontDetectionReport | null>(null);
  const [downloadCandidates, setDownloadCandidates] = useState<DownloadFontCandidate[]>([]);
  const [fontBusy, setFontBusy] = useState(false);
  const [fontNotice, setFontNotice] = useState("");
  const [showMissingFonts, setShowMissingFonts] = useState(false);
  const [mode, setMode] = useState<InputMode>("unicode");
  const [view, setView] = useState<AppView>("main");
  const [settingsTab, setSettingsTab] = useState<SettingsTab>("general");
  const [themeMode, setThemeMode] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem("mallige_theme");
    return saved === "dark" || saved === "light" ? saved : "system";
  });
  const [flowerChoice, setFlowerChoice] = useState<FlowerChoice>(() => {
    const saved = localStorage.getItem("mallige_flower");
    return saved === "seasonal" || saved === "sampige" || saved === "sevantige" || saved === "kanakaambara" || saved === "neelambari"
      ? saved
      : "mallige";
  });
  const seasonalInfo = getSeasonalFlower();
  const flowerPalette: FlowerPalette = flowerChoice === "seasonal" ? seasonalInfo.flower : flowerChoice;
  const [uiLangPref, setUiLangPref] = useState<UiLangPref>(() => {
    const saved = localStorage.getItem("mallige_lang");
    return saved === "en" || saved === "kn" ? saved : "system";
  });
  const [autoInstalledKnFont, setAutoInstalledKnFont] = useState(false);
  const resolvedLang = resolveUiLang(uiLangPref);
  const t = UI_COPY[resolvedLang];
  const [autoAirUpdate, setAutoAirUpdate] = useState<boolean>(() => localStorage.getItem("mallige_air_update") !== "false");
  const [snowfallEnabled, setSnowfallEnabled] = useState<boolean>(() => localStorage.getItem("mallige_snowfall") === "true");
  const [updateStatus, setUpdateStatus] = useState("");
  const [typingLayout, setTypingLayout] = useState<TypingLayout>("off");
  const [appCtx, setAppCtx] = useState<ActiveAppContext | null>(null);
  const [convInput, setConvInput] = useState("");
  const [convOutput, setConvOutput] = useState("");
  const [convDetected, setConvDetected] = useState("");
  const [testVerified, setTestVerified] = useState(false);
  const [compact, setCompact] = useState(false);
  const [micSource, setMicSource] = useState<MicSource>("pc");
  const [userPinnedPhone, setUserPinnedPhone] = useState(false);
  const [pillAnim, setPillAnim] = useState<PillAnim>(() => {
    const saved = localStorage.getItem("pill_anim");
    return saved === "waves" || saved === "halo" ? saved : "flower";
  });
  const [pillIntensity, setPillIntensity] = useState<PillIntensity>(() => {
    const saved = localStorage.getItem("pill_intensity");
    return saved === "gentle" || saved === "vivid" ? saved : "balanced";
  });
  const [pillPinned, setPillPinned] = useState<boolean>(() => localStorage.getItem("pill_pinned") === "true");
  const pillDragOriginRef = useRef<{ x: number; y: number } | null>(null);
  const [audioLevel, setAudioLevel] = useState(0);
  const [typingPulse, setTypingPulse] = useState(false);
  const [pcMicName, setPcMicName] = useState<string | null>(null);
  const [micPermission, setMicPermission] = useState<"prompt" | "granted" | "denied" | "unknown">("unknown");
  const [pcListening, setPcListening] = useState(false);
  const pillAutoCollapsedRef = useRef(false);
  const [liveTranscript, setLiveTranscript] = useState("");
  const [asrMode] = useState<AsrMode>("casual");

  useEffect(() => {
    if (!pcListening) {
      pillAutoCollapsedRef.current = false;
      return;
    }
    if (!compact && audioLevel > 0.08 && !pillAutoCollapsedRef.current) {
      pillAutoCollapsedRef.current = true;
      void setFloatingPill(true).then(() => invoke("focus_typing_target").catch(() => {}));
    }
  }, [pcListening, compact, audioLevel]);

  useEffect(() => {
    if (!pcListening) return;
    const timer = window.setTimeout(() => void toggleLocalPcMic(), 30_000);
    return () => window.clearTimeout(timer);
  }, [pcListening]);

  const [asrStatus, setAsrStatus] = useState<AsrStatus | null>(null);
  const [asrStatusError, setAsrStatusError] = useState("");
  const [asrBusy, setAsrBusy] = useState(false);
  const [pcMicStatus, setPcMicStatus] = useState("");
  const [clients, setClients] = useState(0);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState("");
  const [phoneSiteUrl, setPhoneSiteUrl] = useState(() => localStorage.getItem("mallige_phone_site_url") || "");
  const [phoneQrSvg, setPhoneQrSvg] = useState("");
  const [phoneQrUrl, setPhoneQrUrl] = useState("");
  const [relayStatus, setRelayStatus] = useState("");
  const [relayBusy, setRelayBusy] = useState(false);
  const relaySocketRef = useRef<WebSocket | null>(null);
  const relayGroupRef = useRef("");
  const relayAudioRef = useRef({ mode: "unprompted" as AsrMode, chunks: [] as Uint8Array[], byteLength: 0, active: false });
  const relayTextQueueRef = useRef<Promise<void>>(Promise.resolve());

  useEffect(() => () => relaySocketRef.current?.close(), []);

  function sendRelayJson(data: Record<string, unknown>) {
    const socket = relaySocketRef.current;
    const group = relayGroupRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN || !group) return false;
    socket.send(JSON.stringify(data));
    return true;
  }

  async function finishRelayAudio() {
    const audio = relayAudioRef.current;
    if (!audio.active) return;
    audio.active = false;
    const group = relayGroupRef.current;
    try {
      if (audio.byteLength === 0 || audio.byteLength % 2 !== 0) throw new Error("The phone sent an empty or incomplete recording.");
      const bytes = new Uint8Array(audio.byteLength);
      let offset = 0;
      for (const chunk of audio.chunks) { bytes.set(chunk, offset); offset += chunk.length; }
      audio.chunks = [];
      audio.byteLength = 0;
      const view = new DataView(bytes.buffer);
      const pcmSamples = new Array<number>(bytes.length / 2);
      for (let i = 0; i < pcmSamples.length; i += 1) pcmSamples[i] = view.getInt16(i * 2, true);
      setRelayStatus("Transcribing on this PC…");
      const text = (await invoke<string>("transcribe_phone_audio", { pcmSamples, mode: audio.mode })).trim();
      if (group !== relayGroupRef.current) return;
      if (text) await invoke("inject_pc_text", { text: `${text} ` });
      sendRelayJson({ type: "transcription", text });
      setRelayStatus(text ? "Phone audio transcribed on this PC." : "No speech was recognized. Try again.");
    } catch (reason) {
      if (group !== relayGroupRef.current) return;
      const message = reason instanceof Error ? reason.message : String(reason);
      sendRelayJson({ type: "audio_error", message });
      setRelayStatus(message);
    }
  }

  async function createPhoneRelay() {
    if (relayBusy) return;
    setRelayBusy(true);
    setRelayStatus("Opening a secure phone session…");
    setPhoneQrSvg("");
    setPhoneQrUrl("");
    setError("");
    try {
      const site = new URL(phoneSiteUrl.trim());
      if (site.protocol !== "https:") throw new Error("Enter the deployed HTTPS phone page address.");
      const allowedPhoneHost = site.hostname.endsWith(".vercel.app")
        || site.hostname === "mallige.nithyanandagowda.tech";
      if (!allowedPhoneHost) {
        throw new Error("Use your Mallige HTTPS Vercel site or mallige.nithyanandagowda.tech.");
      }
      const origin = site.origin;
      setPhoneSiteUrl(origin);
      localStorage.setItem("mallige_phone_site_url", origin);
      relaySocketRef.current?.close();
      const response = await fetch(`${origin}/api/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ siteUrl: origin }),
        cache: "no-store",
        credentials: "omit",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(typeof payload.error === "string" ? payload.error : `Phone relay request failed (${response.status}).`);
      if (typeof payload.phoneUrl !== "string" || typeof payload.relayUrl !== "string" || typeof payload.desktopToken !== "string" || typeof payload.sessionId !== "string") {
        throw new Error("The phone relay returned an incomplete pairing session.");
      }
      relayGroupRef.current = payload.sessionId;
      relayAudioRef.current = { mode: "unprompted", chunks: [], byteLength: 0, active: false };
      const socket = new WebSocket(payload.relayUrl);
      socket.binaryType = "arraybuffer";
      relaySocketRef.current = socket;
      socket.addEventListener("open", () => {
        socket.send(JSON.stringify({ type: "auth", token: payload.desktopToken }));
      });
      socket.addEventListener("message", async (event) => {
        if (event.data instanceof ArrayBuffer) {
          const audio = relayAudioRef.current;
          if (!audio.active) return;
          const chunk = new Uint8Array(event.data);
          if (audio.byteLength + chunk.length > 16_000 * 2 * 30) {
            audio.active = false;
            audio.chunks = [];
            audio.byteLength = 0;
            sendRelayJson({ type: "audio_error", message: "Phone recording exceeded the 30 second limit." });
            setRelayStatus("Phone recording exceeded the 30 second limit.");
            return;
          }
          audio.chunks.push(chunk);
          audio.byteLength += chunk.length;
          return;
        }
        if (typeof event.data !== "string") return;
        let message: any;
        try { message = JSON.parse(event.data); } catch { return; }
        if (message.type === "ready" && message.role === "desktop") {
          const qrSvg = await invoke<string>("render_qr_svg", { content: payload.phoneUrl });
          if (relaySocketRef.current !== socket) return;
          setPhoneQrSvg(qrSvg);
          setPhoneQrUrl(payload.phoneUrl);
          setRelayStatus("Secure Vercel relay ready. Scan this QR code with your phone.");
          return;
        }
        if (message.type === "peer_state" && message.role === "phone") {
          setRelayStatus(message.connected ? "Phone connected. Speak or type." : "Waiting for the phone to reconnect…");
          return;
        }
        if (message.type === "error" && typeof message.message === "string") {
          setRelayStatus(message.message);
          return;
        }
        if (message.type === "text_edit") {
          const insert = typeof message.insert === "string" ? message.insert : "";
          const deleteCount = message.deleteCount;
          if (!Number.isInteger(deleteCount) || (deleteCount as number) < 0 || (deleteCount as number) > 256 || insert.length > 4096) {
            setRelayStatus("Rejected an invalid phone text edit.");
            return;
          }
          const activeGroup = relayGroupRef.current;
          relayTextQueueRef.current = relayTextQueueRef.current
            .then(async () => {
              if (activeGroup !== relayGroupRef.current) return;
              await invoke("inject_pc_edit", { insert, deleteCount });
              setRelayStatus("Phone text is streaming to this PC.");
            })
            .catch(() => setRelayStatus("Could not type the latest phone text into the active app."));
        } else if (message.type === "audio_start") {
          const modeValue = message.mode;
          const validMode = modeValue === "formal" || modeValue === "casual" || modeValue === "kanglish" || modeValue === "unprompted";
          if (!validMode || message.sampleRate !== 16000) {
            sendRelayJson({ type: "audio_error", message: "Unsupported audio mode or sample rate." });
            return;
          }
          relayAudioRef.current = { mode: modeValue, chunks: [], byteLength: 0, active: true };
          setRelayStatus("Receiving phone audio…");
        } else if (message.type === "audio_end") {
          void finishRelayAudio();
        }
      });
      socket.addEventListener("close", () => {
        if (relaySocketRef.current === socket) setRelayStatus("Phone relay disconnected. Create a new QR code.");
      });
      socket.addEventListener("error", () => {
        if (relaySocketRef.current === socket) setRelayStatus("Could not reach the Vercel relay. Check the site URL and internet connection.");
      });
    } catch (reason) {
      setRelayStatus("");
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setRelayBusy(false);
    }
  }

  const refresh = async () => {
    try {
      const [next, ifaces, legacyFonts, detected] = await Promise.all([
        invoke<ConnectionInfo>("get_connection_info"),
        invoke<LanInterface[]>("list_lan_interfaces").catch(() => []),
        invoke<LegacyFontInfo[]>("list_legacy_fonts").catch(() => []),
        invoke<FontDetectionReport>("scan_font_status").catch(() => null),
      ]);
      setInfo(next);
      setInterfaces(ifaces);
      setFonts(legacyFonts);
      setFontReport(detected);
      setMode(next.mode);
      setClients(next.connectedClients);
      setError("");
    } catch (reason) { setError(String(reason)); }
  }

  async function refreshFontScan() {
    const detected = await invoke<FontDetectionReport>("scan_font_status").catch(() => null);
    if (detected) setFontReport(detected);
  }

  async function installNotoDirect() {
    setFontBusy(true);
    setFontNotice("Downloading Noto Sans Kannada (SIL OFL)...");
    try {
      const res = await invoke<FontInstallResult>("install_noto_kannada");
      setFontNotice(`Installed ${res.installedFiles.join(", ")} to ${res.targetDir}. ${res.note}`);
      await refreshFontScan();
      setError("");
    } catch (reason) {
      setFontNotice("");
      setError(String(reason));
    } finally {
      setFontBusy(false);
    }
  }

  async function scanDownloads() {
    setFontBusy(true);
    try {
      const found = await invoke<DownloadFontCandidate[]>("scan_downloads_for_fonts");
      setDownloadCandidates(found);
      setFontNotice(
        found.length === 0
          ? "No Kannada font .ttf/.otf/.zip files found in Downloads yet."
          : `Found ${found.length} font file(s) in Downloads.`
      );
      setError("");
    } catch (reason) {
      setError(String(reason));
    } finally {
      setFontBusy(false);
    }
  }

  async function installFromDownloads(candidate: DownloadFontCandidate) {
    setFontBusy(true);
    try {
      const res = await invoke<FontInstallResult>("install_font_from_downloads_path", {
        path: candidate.path,
      });
      setFontNotice(`Installed ${res.installedFiles.length} font(s) from ${candidate.filename}. ${res.note}`);
      await refreshFontScan();
      setError("");
    } catch (reason) {
      setError(String(reason));
    } finally {
      setFontBusy(false);
    }
  };

  useEffect(() => {
    if (!autoAirUpdate || !navigator.onLine) return;
    const timer = window.setTimeout(() => {
      void invoke<string>("check_for_app_update")
        .then((msg) => {
          if (msg.includes("Update available")) setUpdateStatus(msg);
        })
        .catch(() => {});
    }, 8000);
    return () => window.clearTimeout(timer);
  }, [autoAirUpdate]);

  useEffect(() => {
    void invoke<TypingLayout>("get_typing_layout").then(setTypingLayout).catch(() => {});
    void invoke<ActiveAppContext>("get_active_app_context").then(setAppCtx).catch(() => {});
  }, []);

  useEffect(() => {
    if (view !== "settings") return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setView("main");
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [view]);

  const [resolvedDark, setResolvedDark] = useState<boolean>(() =>
    window.matchMedia?.("(prefers-color-scheme: dark)")?.matches ?? false
  );

  useEffect(() => {
    const media = window.matchMedia?.("(prefers-color-scheme: dark)");
    const apply = () => {
      const isDark = themeMode === "system" ? (media?.matches ?? false) : themeMode === "dark";
      setResolvedDark(isDark);
      document.documentElement.dataset.theme = isDark ? "dark" : "light";
    };
    apply();
    localStorage.setItem("mallige_theme", themeMode);
    media?.addEventListener?.("change", apply);
    return () => media?.removeEventListener?.("change", apply);
  }, [themeMode]);

  useEffect(() => {
    document.documentElement.dataset.flower = flowerPalette;
    localStorage.setItem("mallige_flower", flowerChoice);
    void invoke("set_flower_icon_theme", { flower: flowerPalette, dark: resolvedDark }).catch(() => {});
  }, [flowerPalette, flowerChoice, resolvedDark]);

  useEffect(() => {
    const active = snowfallEnabled && (pcListening || typingPulse || (compact && clients > 0));
    void invoke("sync_petals_overlay", {
      active,
      flower: flowerPalette,
      dark: resolvedDark,
    }).catch(() => {});
  }, [snowfallEnabled, pcListening, typingPulse, compact, clients, flowerPalette, resolvedDark]);

  useEffect(() => {
    localStorage.setItem("mallige_lang", uiLangPref);
    document.documentElement.lang = resolvedLang;
    if (resolvedLang === "kn" && fontReport && !autoInstalledKnFont && !fontBusy) {
      const hasAnyKannada = fontReport.families.some((f) => f.installed);
      if (!hasAnyKannada) {
        setAutoInstalledKnFont(true);
        setFontNotice(t.installingKannadaFont);
        void installNotoDirect();
      }
    }
  }, [uiLangPref, resolvedLang, fontReport, autoInstalledKnFont, fontBusy]);

  useEffect(() => {
    if (!autoAirUpdate || !navigator.onLine) return;
    const timer = window.setTimeout(() => {
      void invoke<string>("check_for_app_update")
        .then((msg) => {
          if (msg.includes("Update available")) setUpdateStatus(msg);
        })
        .catch(() => {});
    }, 8000);
    return () => window.clearTimeout(timer);
  }, [autoAirUpdate]);

  useEffect(() => {
    void invoke<TypingLayout>("get_typing_layout").then(setTypingLayout).catch(() => {});
    void invoke<ActiveAppContext>("get_active_app_context").then(setAppCtx).catch(() => {});
  }, []);

  useEffect(() => {
    const unlisten = listen<{ chunk: string; full: string }>("pc_live_transcript", (event) => {
      setLiveTranscript(event.payload.full);
      setPcMicStatus(`${t.asrTranscribed} ${event.payload.full}`);
      setTestVerified(true);
      void invoke<ActiveAppContext>("get_active_app_context").then(setAppCtx).catch(() => {});
    });
    return () => { void unlisten.then((dispose) => dispose()); };
  }, [t.asrTranscribed]);

  useEffect(() => {
    const unlisten = listen<[string, string]>("quick_test", (event) => {
      setTypingPulse(true);
      window.setTimeout(() => setTypingPulse(false), 450);
      setInfo((current) => current ? { ...current, lastUnicode: event.payload[0], lastNudi: event.payload[1] } : current);
      if (view === "main" && !compact && event.payload[0].trim().length > 0) {
        setTestVerified(true);
        window.setTimeout(() => {
          void setFloatingPill(true);
        }, 550);
      }
    });
    return () => { void unlisten.then((dispose) => dispose()); };
  }, [view, compact]);

  useEffect(() => {
    if (!autoAirUpdate || !navigator.onLine) return;
    const timer = window.setTimeout(() => {
      void invoke<string>("check_for_app_update")
        .then((msg) => {
          if (msg.includes("Update available")) setUpdateStatus(msg);
        })
        .catch(() => {});
    }, 8000);
    return () => window.clearTimeout(timer);
  }, [autoAirUpdate]);

  useEffect(() => {
    void invoke<TypingLayout>("get_typing_layout").then(setTypingLayout).catch(() => {});
    void invoke<ActiveAppContext>("get_active_app_context").then(setAppCtx).catch(() => {});
  }, []);

  useEffect(() => {
    void refresh();
    void refreshAsrStatus();
    const detectNativeMic = () => {
      void invoke<string | null>("get_default_pc_microphone")
        .then((name) => {
          setPcMicName(name);
          if (!name) setMicSource("phone");
        })
        .catch((reason) => {
          setPcMicName(null);
          setMicSource("phone");
          setPcMicStatus(`Could not check the microphone: ${String(reason)}`);
        });
    };
    detectNativeMic();
    const onFocus = () => {
      detectNativeMic();
      void refreshAsrStatus();
      void invoke<FontDetectionReport>("scan_font_status")
        .then((detected) => setFontReport(detected))
        .catch(() => {});
      void invoke<ActiveAppContext>("get_active_app_context")
        .then(setAppCtx)
        .catch(() => {});
    };
    window.addEventListener("focus", onFocus);
    const unlisteners = [
      listen<number>("connection_state", (event) => setClients(event.payload)),
      listen<InputMode>("mode_changed", (event) => setMode(event.payload)),
      listen<boolean>("compact_mode_changed", (event) => setCompact(event.payload)),
      listen("global_toggle_mic", () => {
        setMicSource("pc");
        void toggleLocalPcMicRef.current();
      }),
      listen("token_reset", () => void refresh()),
      listen<number>("pc_mic_level", (event) => setAudioLevel(Math.min(1, event.payload * 3))),
    ];
    return () => {
      window.removeEventListener("focus", onFocus);
      void Promise.all(unlisteners).then((cleanup) => cleanup.forEach((dispose) => dispose()));
    };
  }, []);

  async function refreshAsrStatus() {
    try {
      setAsrStatus(await invoke<AsrStatus>("get_asr_status"));
      setAsrStatusError("");
    } catch (reason) {
      setAsrStatus(null);
      setAsrStatusError(String(reason));
    }
  }

  async function changeMode(next: InputMode) {
    try {
      await invoke("set_output_mode", { mode: next });
      setMode(next);
      setError("");
    } catch (reason) { setError(String(reason)); }
  }

  async function copyLink() {
    const link = phoneQrUrl || info?.lanUrl;
    if (!link) return;
    try {
      await navigator.clipboard.writeText(link);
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

  async function changeLanInterface(ip: string) {
    try {
      const next = await invoke<ConnectionInfo>("set_lan_interface", { ip });
      setInfo(next);
      setError("");
    } catch (reason) { setError(String(reason)); }
  }

  async function changeLegacyFont(fontId: string) {
    try {
      const next = await invoke<ConnectionInfo>("set_legacy_font", { fontId });
      setInfo(next);
      setError("");
    } catch (reason) { setError(String(reason)); }
  }

  async function togglePasteFallback(enabled: boolean) {
    try {
      const next = await invoke<ConnectionInfo>("set_paste_fallback", { enabled });
      setInfo(next);
      setError("");
    } catch (reason) { setError(String(reason)); }
  }

  async function requestMicAccess() {
    try {
      await invoke<string>("start_native_pc_mic");
      await invoke("stop_native_pc_mic");
      setMicPermission("granted");
      setPcMicStatus("Microphone is available to the app.");
      setError("");
      return true;
    } catch (reason) {
      setMicPermission("denied");
      setPcMicStatus("Microphone access failed. Check Windows microphone privacy settings.");
      setError(String(reason));
      return false;
    }
  }

  async function openMicSettings() {
    try {
      await invoke("open_mic_privacy_settings");
    } catch (reason) {
      setError(String(reason));
    }
  }

  function selectPillAnim(next: PillAnim) {
    setPillAnim(next);
    localStorage.setItem("pill_anim", next);
  }

  const toggleLocalPcMicRef = useRef(toggleLocalPcMic);
  toggleLocalPcMicRef.current = toggleLocalPcMic;

  async function toggleLocalPcMic() {
    if (asrBusy) return;
    if (pcListening) {
      setPcListening(false);
      setAsrBusy(true);
      setPcMicStatus(t.asrProcessing);
      try {
        const transcript = (await invoke<string>("transcribe_pc_mic", { mode: asrMode })).trim();
        if (!transcript) {
          setPcMicStatus(t.asrNoSpeech);
          return;
        }
        setLiveTranscript(transcript);
        setTypingPulse(true);
        window.setTimeout(() => setTypingPulse(false), 450);
        setTestVerified(true);
        if (compact && !pillPinned) {
          window.setTimeout(() => void minimizeToTray(), 900);
        }
        setPcMicStatus(`${t.asrTranscribed} ${transcript}`);
      } catch (reason) {
        setPcMicStatus(String(reason));
      } finally {
        setAsrBusy(false);
      }
      return;
    }
    if (!asrStatus?.asrReady) {
      setPcMicStatus(t.asrModelMissing);
      return;
    }
    try {
      setLiveTranscript("");
      await invoke<string>("start_native_pc_mic", { mode: asrMode });
      setMicPermission("granted");
      setPcListening(true);
      setTestVerified(false);
      setPcMicStatus(t.asrListening);
      void setFloatingPill(true);
    } catch (reason) {
      void invoke("stop_native_pc_mic").catch(() => {});
      setPcListening(false);
      setPcMicStatus(String(reason));
    }
  }

  async function startDrag(e: React.MouseEvent) {
    if (e.button !== 0 || e.detail >= 2) return;
    const el = e.target as HTMLElement | null;
    if (el?.closest("button, a, input, select, textarea, label")) return;
    try {
      await getCurrentWindow().startDragging();
    } catch {
      // ignore if unsupported
    }
  }

  async function setFloatingPill(nextCompact: boolean) {
    try {
      await invoke("toggle_compact_mode", { compact: nextCompact });
      setCompact(nextCompact);
    } catch (reason) { setError(String(reason)); }
  }

  async function minimizeToTray() {
    try {
      await invoke("hide_to_tray");
    } catch (reason) { setError(String(reason)); }
  }

  async function openExternalLink(url: string, noticeText?: string) {
    try {
      await invoke("open_official_font_url", { url });
      if (noticeText) setFontNotice(noticeText);
      setError("");
    } catch (reason) { setError(String(reason)); }
  }

  async function openOfficialFontPage(fam: FontFamilyStatus) {
    if (!fam.officialUrl) return;
    await openExternalLink(fam.officialUrl, `Opened ${fam.label}: ${fam.guide}`);
  }

  async function handleFontUpload(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    try {
      const buffer = await file.arrayBuffer();
      const bytes = Array.from(new Uint8Array(buffer));
      const res = await invoke<FontInstallResult>("install_font_bytes", {
        filename: file.name,
        bytes,
      });
      setFontNotice(`Installed ${res.installedFiles.length} font(s) to ${res.targetDir}. ${res.note}`);
      const detected = await invoke<FontDetectionReport>("scan_font_status").catch(() => null);
      if (detected) setFontReport(detected);
      setError("");
    } catch (reason) { setError(String(reason)); }
  }

  const installedLegacyFonts = fonts.filter((f) => {
    if (f.id === "nudi") return !fontReport || fontReport.families.some((fam) => fam.installed && (fam.id === "nudi" || fam.id === "baraha"));
    if (!fontReport) return true;
    const prefix = f.id.slice(0, 4);
    return fontReport.families.some((fam) => fam.installed && fam.id.startsWith(prefix));
  });
  const dropdownFonts = installedLegacyFonts.length > 0 ? installedLegacyFonts : fonts.slice(0, 1);

  if (compact) {
    const amp = pillIntensity === "gentle" ? 0.65 : pillIntensity === "vivid" ? 1.45 : 1;
    const scale = typingPulse ? 1 + 0.22 * amp : 1 + audioLevel * 0.28 * amp;
    const haloScale = typingPulse ? 1 + 0.35 * amp : 1 + audioLevel * 0.42 * amp;
    const nextAnim: PillAnim = pillAnim === "flower" ? "waves" : pillAnim === "waves" ? "halo" : "flower";
    const liveSnippet = liveTranscript.trim();
    const statusText = asrBusy
      ? t.pillTyping
      : pcListening && liveSnippet
        ? (liveSnippet.length > 26 ? `…${liveSnippet.slice(-26)}` : liveSnippet)
        : typingPulse
          ? t.pillTyping
          : pcListening
            ? t.pillListening
            : clients > 0
              ? t.pillPhoneLive
              : t.pillReady;
    return (
      <main
        className={`pill-shell ${pcListening ? "is-listening" : ""} ${typingPulse ? "is-typing" : ""}`}
        data-tauri-drag-region
        onMouseDown={(e) => {
          pillDragOriginRef.current = { x: e.clientX, y: e.clientY };
          void startDrag(e);
        }}
        onClick={(e) => {
          const el = e.target as HTMLElement | null;
          if (el?.closest("button, a, input, select, textarea, label")) return;
          const origin = pillDragOriginRef.current;
          pillDragOriginRef.current = null;
          if (origin && Math.hypot(e.clientX - origin.x, e.clientY - origin.y) > 5) return;
          void setFloatingPill(false);
        }}
        title="Click to open Settings · Drag to move"
      >
        <button
          type="button"
          className="pill-anim-btn"
          onClick={() => selectPillAnim(nextAnim)}
          title="Click to cycle Mallige Bloom / Mallige + Waves / Mallige Halo"
        >
          <span className="pill-logo-badge">
            {pillAnim === "halo" && (
              <span
                className={`pill-halo ${typingPulse ? "is-typing" : ""}`}
                style={{ transform: `scale(${haloScale.toFixed(2)})` }}
                aria-hidden="true"
              />
            )}
            <svg
              className={`mallige-svg ${typingPulse ? "is-typing" : ""}`}
              width="20"
              height="20"
              viewBox="0 0 32 32"
              style={
                pillAnim === "flower"
                  ? { transform: `scale(${scale.toFixed(2)}) rotate(${typingPulse ? Math.round(20 * amp) : Math.round(audioLevel * 14 * amp)}deg)` }
                  : { transform: `scale(${typingPulse ? (1 + 0.12 * amp).toFixed(2) : "1"})` }
              }
              aria-hidden="true"
            >
              {[0, 51, 102, 153, 204, 255, 306].map((deg) => (
                <ellipse
                  key={deg}
                  cx="16"
                  cy="7.5"
                  rx="3.2"
                  ry="6.2"
                  fill={typingPulse ? "#fef08a" : "var(--logo-petal)"}
                  opacity="0.95"
                  transform={`rotate(${deg} 16 16)`}
                />
              ))}
              <circle cx="16" cy="16" r="3.6" fill={typingPulse ? "#f59e0b" : "var(--logo-center)"} />
            </svg>
          </span>
          {pillAnim === "waves" && (
            <span className={`wave-bars ${typingPulse ? "is-typing" : ""}`} aria-hidden="true">
              {[0.45, 0.9, 1.0, 0.7].map((w, idx) => {
                const active = typingPulse ? 0.85 : pcListening ? Math.max(0.25, audioLevel) : clients > 0 ? 0.45 : 0.2;
                const px = Math.round(4 + w * active * 12 * amp);
                return <i key={idx} style={{ height: `${Math.min(18, px)}px` }} />;
              })}
            </span>
          )}
        </button>
        <span className={`pill-dot ${asrStatus?.asrReady ? "is-ready" : ""}`} title={asrStatus?.asrReady ? "Offline ASR ready" : "ASR loading"} />
        <span className="pill-state" data-tauri-drag-region>{statusText}</span>
        <button
          type="button"
          className={`pill-btn ${pcListening ? "is-active" : ""}`}
          onClick={() => void toggleLocalPcMic()}
          title={pcListening ? "Stop listening" : "Start listening"}
        >
          {pcListening ? "⏹" : "🎙"}
        </button>
        <button
          type="button"
          className={`pill-btn ${pillPinned ? "is-pinned" : ""}`}
          onClick={() => {
            const next = !pillPinned;
            setPillPinned(next);
            localStorage.setItem("pill_pinned", String(next));
          }}
          title={pillPinned ? "Pinned (click to auto-hide when idle)" : "Auto-hides when idle (click to pin)"}
        >
          📌
        </button>
      </main>
    );
  }

  const voiceShower = snowfallEnabled && pcListening;
  const tinyKeyShower = snowfallEnabled && typingPulse && !pcListening;
  const breezePetals = !snowfallEnabled
    ? []
    : [
        { left: "10%", dur: "21s", delay: "-3s", size: 10 },
        { left: "48%", dur: "24s", delay: "-11s", size: 17 },
        { left: "84%", dur: "22s", delay: "-7s", size: 13 },
        ...(voiceShower
          ? [
              { left: "24%", dur: "11s", delay: "-2s", size: 15 },
              { left: "62%", dur: "12.5s", delay: "-5s", size: 9 },
              { left: "76%", dur: "10.5s", delay: "-8s", size: 18 },
              { left: "91%", dur: "13s", delay: "-4s", size: 12 },
            ]
          : []),
        ...(tinyKeyShower
          ? [
              { left: "33%", dur: "10s", delay: "-1s", size: 14 },
              { left: "72%", dur: "11s", delay: "-4s", size: 10 },
            ]
          : []),
      ];

  return (
    <main className="app-shell" onMouseDown={(e) => void startDrag(e)}>
      {breezePetals.length > 0 && (
        <div className={`petal-breeze ${voiceShower ? "is-snowfall" : tinyKeyShower ? "is-tiny" : ""}`} aria-hidden="true">
          {breezePetals.map((p, i) => (
            <svg
              key={i}
              className="breeze-petal"
              width={p.size}
              height={p.size}
              viewBox="0 0 32 32"
              style={{ left: p.left, animationDuration: p.dur, animationDelay: p.delay }}
            >
              {[0, 51, 102, 153, 204, 255, 306].map((deg) => (
                <ellipse key={deg} cx="16" cy="7.5" rx="3.2" ry="6.2" fill="currentColor" transform={`rotate(${deg} 16 16)`} />
              ))}
              <circle cx="16" cy="16" r="3.2" fill="#eab308" opacity="0.9" />
            </svg>
          ))}
        </div>
      )}
      <header className="topbar">
        <div
          className="brand-lockup"
          data-tauri-drag-region={view === "main" ? true : undefined}
          role={view === "settings" ? "button" : undefined}
          tabIndex={view === "settings" ? 0 : undefined}
          style={view === "settings" ? { cursor: "pointer" } : undefined}
          onClick={() => { if (view === "settings") setView("main"); }}
          onKeyDown={(e) => { if (view === "settings" && (e.key === "Enter" || e.key === " ")) setView("main"); }}
          title={view === "settings" ? "Back to Voice Setup" : undefined}
        >
          <span className="brand-mark" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 32 32">
              {[0, 51, 102, 153, 204, 255, 306].map((deg) => (
                <ellipse key={deg} cx="16" cy="7.5" rx="3.2" ry="6.2" fill="var(--logo-petal)" opacity="0.95" transform={`rotate(${deg} 16 16)`} />
              ))}
              <circle cx="16" cy="16" r="3.6" fill="var(--logo-center)" />
            </svg>
          </span>
          <div><h1>{t.appName}</h1><p>{t.tagline}</p></div>
        </div>
        <div className="topbar-drag-spacer" data-tauri-drag-region />
        <div className="topbar-actions">
          <button type="button" className="quiet-action" onClick={() => void setFloatingPill(true)}>
            {t.floatingPill}
          </button>
          <button
            type="button"
            className="quiet-action"
            onClick={() => setView(view === "main" ? "settings" : "main")}
          >
            {view === "main" ? t.settingsHelp : t.back}
          </button>
          <span className="network-note"><i /> {t.localWifi}</span>
          <div className="win-ctrls" aria-label="Window controls">
            <button type="button" className="win-btn" onClick={() => void invoke("minimize_app_window").catch((reason) => setError(String(reason)))} title={t.minimizeBtn} aria-label={t.minimizeBtn}>
              −
            </button>
            <button type="button" className="win-btn" onClick={() => void minimizeToTray()} title={t.hideToTray} aria-label={t.hideToTray}>
              ▾
            </button>
            <button type="button" className="win-btn win-btn-close" onClick={() => void invoke("close_app_window").catch((reason) => setError(String(reason)))} title={t.closeBtn} aria-label={t.closeBtn}>
              ×
            </button>
          </div>
        </div>
      </header>

      {view === "settings" ? (
        <section className="settings-shell" aria-label="Settings and Help">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
            <button type="button" className="quiet-action" onClick={() => setView("main")}>
              {t.backToSetup}
            </button>
            <small style={{ color: "var(--muted)", fontSize: 11.5 }}>{t.escHint}</small>
          </div>
          <div className="mode-switch settings-tabs" role="tablist">
            <button type="button" role="tab" aria-selected={settingsTab === "general"} aria-pressed={settingsTab === "general"} onClick={() => setSettingsTab("general")}>
              <b>{t.tabGeneral}</b><small>{t.tabGeneralSub}</small>
            </button>
            <button type="button" role="tab" aria-selected={settingsTab === "typing"} aria-pressed={settingsTab === "typing"} onClick={() => setSettingsTab("typing")}>
              <b style={{ display: "inline-flex", alignItems: "center", gap: 6 }}><KeyboardIcon size={14} /> {t.tabTyping}</b><small>{t.tabTypingSub}</small>
            </button>
            <button type="button" role="tab" aria-selected={settingsTab === "fonts"} aria-pressed={settingsTab === "fonts"} onClick={() => setSettingsTab("fonts")}>
              <b>{t.tabFonts}</b><small>{fontReport ? `${fontReport.installedCount}/${fontReport.families.length} ${t.installedBadge}` : t.tabFontsDetecting}</small>
            </button>
            <button type="button" role="tab" aria-selected={settingsTab === "updates"} aria-pressed={settingsTab === "updates"} onClick={() => setSettingsTab("updates")}>
              <b>{t.tabUpdates}</b><small>{t.tabUpdatesSub}</small>
            </button>
          </div>

          {settingsTab === "general" && (
            <div className="fonts-body">
              <div className="font-item">
                <div>
                  <strong>{t.appLanguage}</strong>
                  <small>{t.appLanguageSub}</small>
                </div>
                <div className="font-actions">
                  {(["system", "en", "kn"] as UiLangPref[]).map((langOpt) => (
                    <button
                      key={langOpt}
                      type="button"
                      className="quiet-action"
                      aria-pressed={uiLangPref === langOpt}
                      onClick={() => setUiLangPref(langOpt)}
                    >
                      {langOpt === "system" ? t.langSystem : langOpt === "en" ? t.langEnglish : t.langKannada}
                    </button>
                  ))}
                </div>
              </div>
              {fontNotice && <p className="font-notice">{fontNotice}</p>}
              <div className="font-item">
                <div>
                  <strong>{t.flowerPalette}</strong>
                  <small>{t.seasonActiveLabel} {resolvedLang === "kn" ? seasonalInfo.kn : seasonalInfo.en}</small>
                </div>
                <div className="font-actions">
                  <button
                    type="button"
                    className="quiet-action"
                    aria-pressed={flowerChoice === "seasonal"}
                    onClick={() => setFlowerChoice("seasonal")}
                  >
                    <span className="flower-swatch" style={{ background: "conic-gradient(#0d9488, #f59e0b, #e11d48, #4f46e5, #0d9488)" }} aria-hidden="true" />
                    <span>{t.flowerSeasonal}</span>
                  </button>
                  {([
                    ["mallige", resolvedLang === "kn" ? "ಮಲ್ಲಿಗೆ" : "Mallige", "linear-gradient(135deg, #e6f4f1, #0d9488)"],
                    ["sampige", resolvedLang === "kn" ? "ಸಂಪಿಗೆ" : "Sampige", "linear-gradient(135deg, #fde68a, #b45309)"],
                    ["sevantige", resolvedLang === "kn" ? "ಸೇವಂತಿಗೆ" : "Sevantige", "linear-gradient(135deg, #fecdd3, #be123c)"],
                    ["kanakaambara", resolvedLang === "kn" ? "ಕನಕಾಂಬರ" : "Kanakaambara", "linear-gradient(135deg, #fed7aa, #c2410c)"],
                    ["neelambari", resolvedLang === "kn" ? "ನೀಲಾಂಬರಿ" : "Neelambari", "linear-gradient(135deg, #c7d2fe, #4338ca)"],
                  ] as [FlowerPalette, string, string][]).map(([id, label, swatch]) => (
                    <button
                      key={id}
                      type="button"
                      className="quiet-action"
                      aria-pressed={flowerChoice === id}
                      onClick={() => setFlowerChoice(id)}
                    >
                      <span className="flower-swatch" style={{ background: swatch }} aria-hidden="true" />
                      <span>{label}</span>
                    </button>
                  ))}
                </div>
              </div>
              <div className="font-item">
                <div>
                  <strong>{t.appTheme}</strong>
                  <small>{t.appThemeSub}</small>
                </div>
                <div className="font-actions">
                  {(["system", "dark", "light"] as ThemeMode[]).map((modeOpt) => (
                    <button
                      key={modeOpt}
                      type="button"
                      className="quiet-action"
                      aria-pressed={themeMode === modeOpt}
                      onClick={() => setThemeMode(modeOpt)}
                    >
                      {modeOpt === "system" ? t.themeSystem : modeOpt === "dark" ? t.themeDark : t.themeLight}
                    </button>
                  ))}
                </div>
              </div>
              <div className="font-item">
                <div>
                  <strong>{t.pillAnimTitle}</strong>
                  <small>{t.pillAnimSub}</small>
                </div>
                <div className="font-actions">
                  <button
                    type="button"
                    className="quiet-action"
                    aria-pressed={pillAnim === "flower"}
                    onClick={() => selectPillAnim("flower")}
                  >
                    {t.animBloom}
                  </button>
                  <button
                    type="button"
                    className="quiet-action"
                    aria-pressed={pillAnim === "waves"}
                    onClick={() => selectPillAnim("waves")}
                  >
                    {t.animWaves}
                  </button>
                  <button
                    type="button"
                    className="quiet-action"
                    aria-pressed={pillAnim === "halo"}
                    onClick={() => selectPillAnim("halo")}
                  >
                    {t.animHalo}
                  </button>
                </div>
              </div>
              <div className="font-item">
                <div>
                  <strong>{t.intensityTitle}</strong>
                  <small>{t.intensitySub}</small>
                </div>
                <div className="font-actions">
                  {(["gentle", "balanced", "vivid"] as PillIntensity[]).map((level) => (
                    <button
                      key={level}
                      type="button"
                      className="quiet-action"
                      aria-pressed={pillIntensity === level}
                      onClick={() => {
                        setPillIntensity(level);
                        localStorage.setItem("pill_intensity", level);
                      }}
                    >
                      {level === "gentle" ? t.intensityGentle : level === "balanced" ? t.intensityBalanced : t.intensityVivid}
                    </button>
                  ))}
                </div>
              </div>
              <div className="font-item">
                <div>
                  <strong>{t.snowfallTitle}</strong>
                  <small>{t.snowfallSub}</small>
                </div>
                <div className="font-actions">
                  <button
                    type="button"
                    className="quiet-action"
                    aria-pressed={snowfallEnabled}
                    onClick={() => {
                      const next = !snowfallEnabled;
                      setSnowfallEnabled(next);
                      localStorage.setItem("mallige_snowfall", String(next));
                    }}
                  >
                    {snowfallEnabled ? t.snowfallOn : t.snowfallOff}
                  </button>
                </div>
              </div>
              <div className="font-item">
                <div>
                  <strong>{t.micPermissionTitle} ({micPermission})</strong>
                  <small>{t.micPermissionSub}</small>
                </div>
                <div className="font-actions">
                  <button type="button" className="quiet-action" onClick={() => void requestMicAccess()}>
                    {t.requestAccess}
                  </button>
                  <button type="button" className="quiet-action" onClick={() => void openMicSettings()}>
                    {t.openMicSettings}
                  </button>
                </div>
              </div>
            </div>
          )}

          {settingsTab === "fonts" && (
            <div className="fonts-body">
              <div className="fonts-toolbar">
                <label className="quiet-action font-upload-btn">
                  {t.importFontBtn}
                  <input type="file" accept=".ttf,.otf,.zip" onChange={(e) => void handleFontUpload(e)} hidden />
                </label>
                <button type="button" className="quiet-action" disabled={fontBusy} onClick={() => void scanDownloads()}>
                  {t.scanDownloads}
                </button>
                <button type="button" className="quiet-action" disabled={fontBusy} onClick={() => void installNotoDirect()}>
                  {t.installNotoBtn}
                </button>
              </div>
              {fontNotice && <p className="font-notice">{fontNotice}</p>}
              {downloadCandidates.length > 0 && (
                <ul className="font-list">
                  {downloadCandidates.map((cand) => (
                    <li key={cand.path} className="font-item">
                      <div>
                        <strong>{cand.filename}</strong>
                        <small>{cand.sizeKb} KB</small>
                      </div>
                      <button type="button" className="quiet-action" disabled={fontBusy} onClick={() => void installFromDownloads(cand)}>
                        {t.installBtn}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {fontReport && (
                <>
                  <ul className="font-list">
                    {fontReport.families
                      .filter((fam) => fam.installed || showMissingFonts)
                      .map((fam) => (
                        <li key={fam.id} className="font-item">
                          <div>
                            <strong>{fam.label}</strong>
                            <small>
                              {fam.installed
                                ? `${fam.matchedFiles.length} ${t.filesDetectedLabel}`
                                : fam.licenseNote}
                            </small>
                          </div>
                          <div className="font-actions">
                            <span className={`font-badge ${fam.installed ? "is-ok" : ""}`}>
                              {fam.installed ? t.installedBadge : t.notFoundBadge}
                            </span>
                            {fam.id === "noto" && !fam.installed && (
                              <button type="button" className="quiet-action" disabled={fontBusy} onClick={() => void installNotoDirect()}>
                                {t.oneClickInstall}
                              </button>
                            )}
                            {!fam.installed && fam.officialUrl && (
                              <button type="button" className="quiet-action" onClick={() => void openOfficialFontPage(fam)}>
                                {t.downloadBtn}
                              </button>
                            )}
                          </div>
                        </li>
                      ))}
                  </ul>
                  {fontReport.families.some((fam) => !fam.installed) && (
                    <button
                      type="button"
                      className="quiet-link"
                      onClick={() => setShowMissingFonts((prev) => !prev)}
                    >
                      {showMissingFonts
                        ? t.hideOtherFonts
                        : `${t.showOtherFonts} (${fontReport.families.filter((f) => !f.installed).length})`}
                    </button>
                  )}
                </>
              )}
            </div>
          )}

          {settingsTab === "typing" && (
            <div className="fonts-body">
              {info && (
                <label className="paste-toggle">
                  <input
                    type="checkbox"
                    checked={info.pasteFallback}
                    onChange={(e) => void togglePasteFallback(e.target.checked)}
                  />
                  <span><b>{t.pasteModeTitle}</b> — {t.pasteModeSub}</span>
                </label>
              )}
              <div className="font-item">
                <div>
                  <strong style={{ display: "inline-flex", alignItems: "center", gap: 6 }}><KeyboardIcon size={15} /> {t.handTypingTitle} ({typingLayout})</strong>
                  <small>
                    {appCtx?.keyboardLayoutLabel || t.handTypingDetecting}
                    {appCtx?.processName ? ` · ${appCtx.processName} (${appCtx.recommendedMode === "nudi" ? `Nudi: ${appCtx.recommendedFontId || "nudi"}` : "Unicode"})` : ""}
                  </small>
                </div>
                <div className="font-actions">
                  {(["off", "phonetic", "kagapa", "inscript"] as TypingLayout[]).map((lay) => (
                    <button
                      key={lay}
                      type="button"
                      className="quiet-action"
                      aria-pressed={typingLayout === lay}
                      onClick={() => {
                        void invoke<TypingLayout>("set_typing_layout", { layout: lay })
                          .then(setTypingLayout)
                          .catch(() => {});
                      }}
                    >
                      {lay === "off" ? t.layoutOff : lay === "phonetic" ? t.layoutPhonetic : lay === "kagapa" ? t.layoutKagapa : t.layoutInscript}
                    </button>
                  ))}
                </div>
              </div>
              <div className="font-item">
                <div style={{ width: "100%" }}>
                  <strong>{t.converterTitle}</strong>
                  <small>{convDetected ? `${convDetected}` : t.converterSub}</small>
                  <div className="fonts-toolbar" style={{ marginTop: 8 }}>
                    <input
                      type="text"
                      value={convInput}
                      onChange={(e) => setConvInput(e.target.value)}
                      placeholder={t.converterPlaceholder}
                      style={{ flex: 1, minWidth: 180, padding: "7px 10px", borderRadius: 10, border: "1px solid var(--rule)", background: "var(--bg-input)", color: "var(--ink)" }}
                    />
                    <button
                      type="button"
                      className="quiet-action"
                      onClick={() => {
                        void invoke<{ detectedScript: string; converted: string }>("convert_text_between_scripts", {
                          text: convInput,
                          target: "unicode",
                        }).then((res) => {
                          setConvDetected(res.detectedScript);
                          setConvOutput(res.converted);
                        });
                      }}
                    >
                      {t.toUnicodeBtn}
                    </button>
                    <button
                      type="button"
                      className="quiet-action"
                      onClick={() => {
                        void invoke<{ detectedScript: string; converted: string }>("convert_text_between_scripts", {
                          text: convInput,
                          target: info?.legacyFont || "nudi",
                        }).then((res) => {
                          setConvDetected(res.detectedScript);
                          setConvOutput(res.converted);
                        });
                      }}
                    >
                      {t.toNudiBtn}
                    </button>
                    <button
                      type="button"
                      className="quiet-action"
                      onClick={() => {
                        const textToSpeak = convOutput || convInput;
                        if (!textToSpeak || !("speechSynthesis" in window)) return;
                        const utt = new SpeechSynthesisUtterance(textToSpeak);
                        utt.lang = "kn-IN";
                        window.speechSynthesis.cancel();
                        window.speechSynthesis.speak(utt);
                      }}
                    >
                      {t.speakBtn}
                    </button>
                  </div>
                  {convOutput && (
                    <p className="font-notice" style={{ marginTop: 6, userSelect: "all" }}>{convOutput}</p>
                  )}
                </div>
              </div>
              <div className="font-item">
                <div>
                  <strong>{t.shortcutsTitle}</strong>
                  <small>{t.shortcutsSub}</small>
                </div>
              </div>
              <div className="test-results">
                <div><span>{t.quickTestUnicode}</span><p lang="kn">{info?.lastUnicode || t.noTextYet}</p></div>
                <div><span>{t.quickTestLegacy}</span><p>{info?.lastNudi || "—"}</p></div>
              </div>
            </div>
          )}

          {settingsTab === "updates" && (
            <div className="fonts-body">
              <div className="font-item">
                <div>
                  <strong>{t.airUpdateTitle}</strong>
                  <small>{t.airUpdateSub}</small>
                </div>
                <div className="font-actions">
                  <button
                    type="button"
                    className="quiet-action"
                    aria-pressed={autoAirUpdate}
                    onClick={() => {
                      const next = !autoAirUpdate;
                      setAutoAirUpdate(next);
                      localStorage.setItem("mallige_air_update", String(next));
                    }}
                  >
                    {autoAirUpdate ? t.autoUpdateOn : t.autoUpdateOff}
                  </button>
                  <button
                    type="button"
                    className="quiet-action"
                    onClick={() => {
                      setUpdateStatus(t.checkingUpdates);
                      void invoke<string>("check_for_app_update")
                        .then((msg) => setUpdateStatus(msg))
                        .catch((err) => setUpdateStatus(String(err)));
                    }}
                  >
                    {t.checkNow}
                  </button>
                </div>
              </div>
              {updateStatus && <p className="font-notice">{updateStatus}</p>}
              <div className="font-item">
                <div>
                  <strong>{t.aboutVersionTitle}</strong>
                  <small>{t.aboutVersionSub}</small>
                </div>
                <div className="font-actions">
                  <button type="button" className="quiet-action" onClick={() => void openExternalLink("https://github.com/Gowda1007/mathadu-mallige")}>
                    {t.githubBtn}
                  </button>
                  <button type="button" className="quiet-action" onClick={() => void openExternalLink("https://github.com/Gowda1007/mathadu-mallige/issues")}>
                    {t.helpIssuesBtn}
                  </button>
                </div>
              </div>
              <div className="font-item">
                <div>
                  <strong>{t.sanchayaTitle}</strong>
                  <small>{t.sanchayaSub}</small>
                </div>
                <button type="button" className="quiet-action" onClick={() => void openExternalLink("https://github.com/sanchaya/kannada-font-converter")}>
                  {t.upstreamRepoBtn}
                </button>
              </div>
              <div className="font-item">
                <div>
                  <strong>{t.tipsTitle}</strong>
                  <small>{t.tipsSub}</small>
                </div>
              </div>
            </div>
          )}
        </section>
      ) : (
        <>
          {micSource === "pc" && pcMicName ? (
            <section className="minimal-setup" aria-label="Quick start">
              <div className={`connection-status ${pcListening ? "is-connected" : ""}`} role="status">
                <span className="status-dot" />
                <span>{pcListening ? t.pcMicListening : pcMicName}</span>
              </div>
              <h2>{t.speakHeadline1}<br /><span>{t.speakHeadline2}</span></h2>

              <label className="lan-picker">
                <span>{t.fontOutput}</span>
                <select
                  aria-label="Output font or Unicode"
                  value={mode === "unicode" ? "__unicode__" : (info?.legacyFont || "nudi")}
                  onChange={(e) => {
                    const val = e.target.value;
                    if (val === "__unicode__") {
                      void changeMode("unicode");
                    } else {
                      void changeMode("nudi").then(() => changeLegacyFont(val));
                    }
                  }}
                >
                  <option value="__unicode__">{t.unicodeOption}</option>
                  {dropdownFonts.map((font) => (
                    <option key={font.id} value={font.id}>
                      {font.label}
                    </option>
                  ))}
                </select>
              </label>

              <div className="link-actions">
                <button className="primary-action" type="button" onClick={() => void toggleLocalPcMic()} disabled={asrBusy || (!pcListening && !asrStatus?.asrReady)}>
                  <MalligeIcon size={16} />
                  <span>{pcListening ? t.stopVoiceTyping : t.startVoiceTyping}</span>
                </button>
              </div>
              {pcListening && (
                <div className="test-banner" role="status">
                  <strong>{liveTranscript ? t.asrTranscribed : testVerified ? t.testVerifiedHide : t.speakTestTitle}</strong>
                  <small>{liveTranscript ? liveTranscript : info?.lastUnicode ? `${t.receivedPrefix} ${info.lastUnicode}` : t.testHintCollapse}</small>
                </div>
              )}
              <p className={asrStatus?.asrReady ? "font-notice" : "vpn-warning"}>
                {asrStatusError
                  ? <>Could not check local ASR status: {asrStatusError} <button type="button" className="quiet-link" onClick={() => void refreshAsrStatus()}>Retry</button></>
                  : asrStatus
                  ? asrStatus.asrReady
                    ? t.asrModelReady
                    : !asrStatus.modelReady
                      ? t.asrModelMissing
                      : t.asrDataMissing
                  : t.asrChecking}
              </p>
              {pcMicStatus && <p className="font-notice">{pcMicStatus}</p>}
              <button
                type="button"
                className="quiet-link"
                style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
                onClick={() => { setUserPinnedPhone(true); setMicSource("phone"); }}
              >
                <PhoneIcon size={14} />
                <span>{t.orUsePhone}</span>
              </button>
            </section>
          ) : (
            <section className="workspace" aria-label="Phone connection">
              <div className="connection-column">
                <div className={`connection-status ${clients > 0 ? "is-connected" : ""}`} role="status">
                  <span className="status-dot" />
                  <PhoneIcon size={13} />
                  <span>{clients > 0 ? t.connected : !pcMicName ? t.noPcMicUsePhone : t.waitingForPhone}</span>
                  {clients > 0 && <small>{clients} phone{clients === 1 ? "" : "s"}</small>}
                </div>
                <h2>{t.phoneHeadline1}<br /><span>{t.phoneHeadline2}</span></h2>
                <p className="intro">{t.phoneIntro}</p>

                {clients > 0 && (
                  <div className="test-banner" role="status">
                    <strong>{testVerified ? t.testVerifiedHide : t.phoneTestTitle}</strong>
                    <small>{info?.lastUnicode ? `${t.receivedPrefix} ${info.lastUnicode}` : t.testHintCollapse}</small>
                  </div>
                )}

                <label className="lan-picker">
                  <span>Font / Output</span>
                  <select
                    aria-label="Output font or Unicode"
                    value={mode === "unicode" ? "__unicode__" : (info?.legacyFont || "nudi")}
                    onChange={(e) => {
                      const val = e.target.value;
                      if (val === "__unicode__") {
                        void changeMode("unicode");
                      } else {
                        void changeMode("nudi").then(() => changeLegacyFont(val));
                      }
                    }}
                  >
                    <option value="__unicode__">{t.unicodeOption}</option>
                    {dropdownFonts.map((font) => (
                      <option key={font.id} value={font.id}>
                        {font.label}
                      </option>
                    ))}
                  </select>
                </label>

                {info && <div className="link-actions">
                  <button className="primary-action" type="button" onClick={() => void copyLink()}>{copied ? t.linkCopied : t.copyLanLink}</button>
                  <button className="quiet-action" type="button" onClick={() => void resetToken()}>{t.resetToken}</button>
                </div>}
                {pcMicName && (
                  <button
                    type="button"
                    className="quiet-link"
                    onClick={() => { setUserPinnedPhone(false); setMicSource("pc"); }}
                  >
                    {t.usePcMicInstead}
                  </button>
                )}
              </div>

              <aside className="qr-column">
                <div className="qr-frame">
                  {phoneQrSvg || info ? <div className="qr-code" role="img" aria-label="QR code to connect a phone" dangerouslySetInnerHTML={{ __html: phoneQrSvg || info?.qrSvg || "" }} /> : <div className="qr-placeholder">ಮ</div>}
                </div>
                <p className="scan-label">{phoneQrUrl ? "Scan to connect from anywhere" : "Scan to connect on this network"}</p>
                <label className="lan-picker">
                  <span>Secure phone page (HTTPS)</span>
                  <input
                    type="url"
                    inputMode="url"
                    autoComplete="url"
                    placeholder="https://mallige.nithyanandagowda.tech"
                    value={phoneSiteUrl}
                    onChange={(event) => {
                      setPhoneSiteUrl(event.target.value);
                      setPhoneQrSvg("");
                      setPhoneQrUrl("");
                      relayGroupRef.current = "";
                      relaySocketRef.current?.close();
                    }}
                  />
                </label>
                <button className="quiet-action" type="button" disabled={relayBusy || !phoneSiteUrl.trim()} onClick={() => void createPhoneRelay()}>
                  {relayBusy ? "Creating secure QR…" : "Create cross-network QR"}
                </button>
                {relayStatus && <p className="font-notice" role="status">{relayStatus}</p>}
                {info?.vpnHint && <p className="vpn-warning">{info.vpnHint}</p>}
                {info && interfaces.length > 1 && (
                  <label className="lan-picker">
                    <span>Network</span>
                    <select
                      aria-label="LAN network interface"
                      value={info.lanIp}
                      onChange={(event) => void changeLanInterface(event.target.value)}
                    >
                      {interfaces.map((iface) => (
                        <option key={`${iface.name}-${iface.ip}`} value={iface.ip}>
                          {iface.name} ({iface.ip}){iface.isVpn ? " [VPN/WARP]" : ""}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {info && <>
                  <p className="lan-link">{phoneQrUrl || info.lanUrl}</p>
                  <p className="token-line">Session token <strong>{info.sessionToken}</strong></p>
                </>}
              </aside>
            </section>
          )}
        </>
      )}

      {error && <p className="error-message" role="alert">{error}</p>}
      <footer><span className="footer-flower" aria-hidden="true">✿</span> Phone audio is relayed securely; Mallige transcribes it on this PC.</footer>
    </main>
  );
}

const isPetalsOverlay = window.location.search.includes("overlay=petals");
createRoot(document.getElementById("root")!).render(isPetalsOverlay ? <PetalsOverlay /> : <App />);
