export type UiLangPref = "system" | "en" | "kn";
export type ResolvedUiLang = "en" | "kn";

export function resolveUiLang(pref: UiLangPref): ResolvedUiLang {
  if (pref === "en" || pref === "kn") return pref;
  const sys = (typeof navigator !== "undefined" ? navigator.language : "en").toLowerCase();
  return sys.startsWith("kn") ? "kn" : "en";
}

export interface UiStrings {
  appName: string;
  tagline: string;
  floatingPill: string;
  hideToTray: string;
  settingsHelp: string;
  back: string;
  backToSetup: string;
  escHint: string;
  localWifi: string;
  speakHeadline1: string;
  speakHeadline2: string;
  phoneHeadline1: string;
  phoneHeadline2: string;
  phoneIntro: string;
  microphone: string;
  fontOutput: string;
  unicodeOption: string;
  startVoiceTyping: string;
  stopVoiceTyping: string;
  micSettings: string;
  orUsePhone: string;
  usePcMicInstead: string;
  scanToConnect: string;
  copyLanLink: string;
  linkCopied: string;
  resetToken: string;
  connected: string;
  noPcMicUsePhone: string;
  waitingForPhone: string;
  pcMicListening: string;
  pcMicDetected: string;
  asrMode: string;
  asrFormal: string;
  asrCasual: string;
  asrKanglish: string;
  asrUnprompted: string;
  asrModelReady: string;
  asrModelMissing: string;
  asrDataMissing: string;
  asrChecking: string;
  asrProcessing: string;
  asrListening: string;
  asrTranscribed: string;
  asrNoSpeech: string;
  speakTestTitle: string;
  phoneTestTitle: string;
  testVerifiedHide: string;
  testHintCollapse: string;
  receivedPrefix: string;
  webViewNoSpeech: string;
  pillReady: string;
  pillListening: string;
  pillTyping: string;
  pillPhoneLive: string;
  tabGeneral: string;
  tabGeneralSub: string;
  tabTyping: string;
  tabTypingSub: string;
  tabFonts: string;
  tabFontsDetecting: string;
  tabUpdates: string;
  tabUpdatesSub: string;
  appLanguage: string;
  appLanguageSub: string;
  langSystem: string;
  langEnglish: string;
  langKannada: string;
  flowerPalette: string;
  flowerPaletteSub: string;
  flowerSeasonal: string;
  seasonActiveLabel: string;
  snowfallTitle: string;
  snowfallSub: string;
  snowfallOn: string;
  snowfallOff: string;
  minimizeBtn: string;
  closeBtn: string;
  appTheme: string;
  appThemeSub: string;
  themeSystem: string;
  themeDark: string;
  themeLight: string;
  pillAnimTitle: string;
  pillAnimSub: string;
  animBloom: string;
  animWaves: string;
  animHalo: string;
  intensityTitle: string;
  intensitySub: string;
  intensityGentle: string;
  intensityBalanced: string;
  intensityVivid: string;
  micPermissionTitle: string;
  micPermissionSub: string;
  requestAccess: string;
  openMicSettings: string;
  importFontBtn: string;
  scanDownloads: string;
  installNotoBtn: string;
  installedBadge: string;
  notFoundBadge: string;
  installBtn: string;
  oneClickInstall: string;
  downloadBtn: string;
  showOtherFonts: string;
  hideOtherFonts: string;
  filesDetectedLabel: string;
  pasteModeTitle: string;
  pasteModeSub: string;
  handTypingTitle: string;
  handTypingDetecting: string;
  layoutOff: string;
  layoutPhonetic: string;
  layoutKagapa: string;
  layoutInscript: string;
  converterTitle: string;
  converterSub: string;
  converterPlaceholder: string;
  toUnicodeBtn: string;
  toNudiBtn: string;
  speakBtn: string;
  shortcutsTitle: string;
  shortcutsSub: string;
  quickTestUnicode: string;
  quickTestLegacy: string;
  noTextYet: string;
  airUpdateTitle: string;
  airUpdateSub: string;
  autoUpdateOn: string;
  autoUpdateOff: string;
  checkNow: string;
  checkingUpdates: string;
  aboutVersionTitle: string;
  aboutVersionSub: string;
  githubBtn: string;
  helpIssuesBtn: string;
  sanchayaTitle: string;
  sanchayaSub: string;
  upstreamRepoBtn: string;
  tipsTitle: string;
  tipsSub: string;
  installingKannadaFont: string;
}

export const UI_COPY: Record<ResolvedUiLang, UiStrings> = {
  en: {
    appName: "ಮಾತಾಡು ಮಲ್ಲಿಗೆ",
    tagline: "Speak Freely in Kannada.",
    floatingPill: "Floating Pill",
    hideToTray: "Hide to Tray",
    settingsHelp: "Settings & Help",
    back: "← Back",
    backToSetup: "← Back to Voice Setup",
    escHint: "Press Esc or click Back anytime",
    localWifi: "Local Wi-Fi",
    speakHeadline1: "ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡಿ.",
    speakHeadline2: "Start typing hands-free.",
    phoneHeadline1: "Use your phone as a mic.",
    phoneHeadline2: "Scan to start typing.",
    phoneIntro: "Scan the QR code with your phone on the same Wi-Fi/hotspot.",
    microphone: "Microphone",
    fontOutput: "Font / Output",
    unicodeOption: "Unicode Kannada (Modern apps, Word, Chrome)",
    startVoiceTyping: "Start Voice Typing",
    stopVoiceTyping: "Stop Voice Typing",
    micSettings: "Mic Settings",
    orUsePhone: "Or use your phone as a mic →",
    usePcMicInstead: "← Use detected PC microphone instead",
    scanToConnect: "Scan to connect",
    copyLanLink: "Copy LAN Link",
    linkCopied: "Link copied",
    resetToken: "Reset Token",
    connected: "Connected",
    noPcMicUsePhone: "No PC mic detected — use phone",
    waitingForPhone: "Waiting for phone...",
    pcMicListening: "Listening on PC Mic",
    pcMicDetected: "PC mic detected",
    asrMode: "Recognition style",
    asrFormal: "Formal (government / office)",
    asrCasual: "Casual (32 district dialects)",
    asrKanglish: "Kanglish",
    asrUnprompted: "Unprompted",
    asrModelReady: "Local Kannada ASR model is ready",
    asrModelMissing: "Local Kannada ASR model is not installed yet",
    asrDataMissing: "Offline lexicon resources are missing",
    asrChecking: "Checking local ASR model…",
    asrProcessing: "Transcribing offline…",
    asrListening: "Listening offline — speak for up to 30 seconds, then stop",
    asrTranscribed: "Typed:",
    asrNoSpeech: "No speech was detected. Try again closer to the microphone.",
    speakTestTitle: "ಮಾತಾಡಿ — Speak in Kannada to test",
    phoneTestTitle: "Phone connected — speak \"ಮಾತಾಡಿ\" in Kannada to test",
    testVerifiedHide: "ಮಾತಾಡಿ ✓ Verified — hiding to Floating Pill...",
    testHintCollapse: "As soon as your first spoken word types, this window hides into the Floating Pill.",
    receivedPrefix: "Typed:",
    webViewNoSpeech: "This WebView lacks built-in Kannada speech recognition — use your phone as a mic below.",
    pillReady: "Ready",
    pillListening: "Listening",
    pillTyping: "Typing...",
    pillPhoneLive: "Phone Live",
    tabGeneral: "General",
    tabGeneralSub: "Language, flower theme, pill",
    tabTyping: "Typing",
    tabTypingSub: "Paste mode, layouts, convert",
    tabFonts: "Fonts",
    tabFontsDetecting: "Detecting",
    tabUpdates: "Updates & About",
    tabUpdatesSub: "Air update, tips",
    appLanguage: "App Language",
    appLanguageSub: "Auto-installs Kannada font if needed.",
    langSystem: "System",
    langEnglish: "English",
    langKannada: "ಕನ್ನಡ",
    flowerPalette: "Flower Theme",
    flowerPaletteSub: "Pick a theme or match the season.",
    flowerSeasonal: "Seasonal",
    seasonActiveLabel: "Now:",
    snowfallTitle: "Flower Rain",
    snowfallSub: "Gentle petals when you speak or type.",
    snowfallOn: "On",
    snowfallOff: "Off",
    minimizeBtn: "Minimize",
    closeBtn: "Close",
    appTheme: "Appearance",
    appThemeSub: "Light, Dark, or System.",
    themeSystem: "System",
    themeDark: "Dark",
    themeLight: "Light",
    pillAnimTitle: "Pill Animation",
    pillAnimSub: "Logo stays visible while typing.",
    animBloom: "Bloom",
    animWaves: "Waves",
    animHalo: "Halo",
    intensityTitle: "Pulse Intensity",
    intensitySub: "Voice & typing pulse strength.",
    intensityGentle: "Gentle",
    intensityBalanced: "Balanced",
    intensityVivid: "Vivid",
    micPermissionTitle: "Mic Permission",
    micPermissionSub: "Allow mic in OS Privacy Settings.",
    requestAccess: "Request Access",
    openMicSettings: "Open Mic Settings",
    importFontBtn: "Import .ttf / .otf / .zip",
    scanDownloads: "Scan Downloads",
    installNotoBtn: "1-Click Noto Kannada (OFL)",
    installedBadge: "Installed",
    notFoundBadge: "Not found",
    installBtn: "Install",
    oneClickInstall: "1-Click Install",
    downloadBtn: "Download",
    showOtherFonts: "Show other supported fonts",
    hideOtherFonts: "Hide other fonts",
    filesDetectedLabel: "font files",
    pasteModeTitle: "Word / DTP Paste Mode",
    pasteModeSub: "Fixes Smart Quotes in Word / DTP.",
    handTypingTitle: "Hand-Typing Layout",
    handTypingDetecting: "Detecting...",
    layoutOff: "Off",
    layoutPhonetic: "Phonetic",
    layoutKagapa: "KaGaPa",
    layoutInscript: "InScript",
    converterTitle: "Nudi ↔ Unicode & Speak",
    converterSub: "Convert Unicode ↔ Nudi or listen.",
    converterPlaceholder: "Paste Kannada Unicode or Nudi text...",
    toUnicodeBtn: "→ Unicode",
    toNudiBtn: "→ Nudi",
    speakBtn: "Speak",
    shortcutsTitle: "Global Shortcuts",
    shortcutsSub: "Ctrl+Shift+K Mic · Ctrl+Shift+M Mode · --minimized Tray.",
    quickTestUnicode: "Quick Test · Unicode",
    quickTestLegacy: "Quick Test · Legacy Output",
    noTextYet: "No text received yet",
    airUpdateTitle: "Air Updates (OTA)",
    airUpdateSub: "Checks quietly when idle and online.",
    autoUpdateOn: "Auto On",
    autoUpdateOff: "Auto Off",
    checkNow: "Check Now",
    checkingUpdates: "Checking...",
    aboutVersionTitle: "Mathadu Mallige v0.1.0",
    aboutVersionSub: "Offline Kannada voice & Nudi bridge · GPL-3.0.",
    githubBtn: "GitHub",
    helpIssuesBtn: "Issues",
    sanchayaTitle: "Sanchaya Font Converter",
    sanchayaSub: "15 legacy font mappings · GPL-3.0.",
    upstreamRepoBtn: "Upstream",
    tipsTitle: "Quick Tips",
    tipsSub: "Pause WARP if QR fails · Use Paste Mode in Word.",
    installingKannadaFont: "Installing Noto Sans Kannada font for crisp Kannada UI...",
  },
  kn: {
    appName: "ಮಾತಾಡು ಮಲ್ಲಿಗೆ",
    tagline: "ಸ್ವಚ್ಛಂದವಾಗಿ ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡಿ.",
    floatingPill: "ತೇಲುವ ಗುಳಿಗೆ",
    hideToTray: "ಟ್ರೇಗೆ ಮರೆಮಾಡಿ",
    settingsHelp: "ಸೆಟ್ಟಿಂಗ್‌ಗಳು ಮತ್ತು ಸಹಾಯ",
    back: "← ಹಿಂದೆ",
    backToSetup: "← ಧ್ವನಿ ಸೆಟಪ್‌ಗೆ ಹಿಂತಿರುಗಿ",
    escHint: "ಹಿಂದೆ ಹೋಗಲು Esc ಒತ್ತಿ ಅಥವಾ ಹಿಂದೆ ಕ್ಲಿಕ್ ಮಾಡಿ",
    localWifi: "ಸ್ಥಳೀಯ Wi-Fi",
    speakHeadline1: "ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡಿ.",
    speakHeadline2: "ಕೈಯಿಲ್ಲದೆ ಟೈಪ್ ಮಾಡಿ.",
    phoneHeadline1: "ನಿಮ್ಮ ಫೋನನ್ನು ಮೈಕ್ ಆಗಿ ಬಳಸಿ.",
    phoneHeadline2: "ಟೈಪ್ ಮಾಡಲು ಸ್ಕ್ಯಾನ್ ಮಾಡಿ.",
    phoneIntro: "ಅದೇ Wi-Fi/ಹಾಟ್‌ಸ್ಪಾಟ್‌ನಲ್ಲಿರುವ ಫೋನಿನಿಂದ QR ಕೋಡ್ ಸ್ಕ್ಯಾನ್ ಮಾಡಿ.",
    microphone: "ಮೈಕ್ರೊಫೋನ್",
    fontOutput: "ಫಾಂಟ್ / ಔಟ್‌ಪುಟ್",
    unicodeOption: "ಯೂನಿಕೋಡ್ ಕನ್ನಡ (ಆಧುನಿಕ ಆ್ಯಪ್‌ಗಳು, ವರ್ಡ್, ಕ್ರೋಮ್)",
    startVoiceTyping: "ಧ್ವನಿ ಟೈಪಿಂಗ್ ಪ್ರಾರಂಭಿಸಿ",
    stopVoiceTyping: "ಧ್ವನಿ ಟೈಪಿಂಗ್ ನಿಲ್ಲಿಸಿ",
    micSettings: "ಮೈಕ್ ಸೆಟ್ಟಿಂಗ್‌ಗಳು",
    orUsePhone: "ಅಥವಾ ಫೋನನ್ನು ಮೈಕ್ ಆಗಿ ಬಳಸಿ →",
    usePcMicInstead: "← ಪತ್ತೆಯಾದ PC ಮೈಕ್ರೊಫೋನ್ ಬಳಸಿ",
    scanToConnect: "ಸಂಪರ್ಕಿಸಲು ಸ್ಕ್ಯಾನ್ ಮಾಡಿ",
    copyLanLink: "LAN ಲಿಂಕ್ ನಕಲಿಸಿ",
    linkCopied: "ಲಿಂಕ್ ನಕಲಿಸಲಾಗಿದೆ",
    resetToken: "ಟೋಕನ್ ಮರುಹೊಂದಿಸಿ",
    connected: "ಸಂಪರ್ಕಿತವಾಗಿದೆ",
    noPcMicUsePhone: "PC ಮೈಕ್ ಕಂಡುಬಂದಿಲ್ಲ — ಫೋನ್ ಬಳಸಿ",
    waitingForPhone: "ಫೋನ್‌ಗಾಗಿ ಕಾಯಲಾಗುತ್ತಿದೆ...",
    pcMicListening: "PC ಮೈಕ್ ಕೇಳಿಸಿಕೊಳ್ಳುತ್ತಿದೆ",
    pcMicDetected: "PC ಮೈಕ್ ಪತ್ತೆಯಾಗಿದೆ",
    asrMode: "ಧ್ವನಿ ಗುರುತಿಸುವಿಕೆ ಶೈಲಿ",
    asrFormal: "ಔಪಚಾರಿಕ (ಸರ್ಕಾರಿ / ಕಚೇರಿ)",
    asrCasual: "ಸಾಮಾನ್ಯ (32 ಜಿಲ್ಲೆಗಳ ಉಪಭಾಷೆಗಳು)",
    asrKanglish: "ಕಂಗ್ಲಿಷ್",
    asrUnprompted: "ಸೂಚನೆ ಇಲ್ಲದೆ",
    asrModelReady: "ಸ್ಥಳೀಯ ಕನ್ನಡ ASR ಮಾದರಿ ಸಿದ್ಧವಾಗಿದೆ",
    asrModelMissing: "ಸ್ಥಳೀಯ ಕನ್ನಡ ASR ಮಾದರಿ ಇನ್ನೂ ಸ್ಥಾಪಿತವಾಗಿಲ್ಲ",
    asrDataMissing: "ಆಫ್‌ಲೈನ್ ಶಬ್ದಕೋಶ ಸಂಪನ್ಮೂಲಗಳು ಕಾಣೆಯಾಗಿವೆ",
    asrChecking: "ಸ್ಥಳೀಯ ASR ಮಾದರಿಯನ್ನು ಪರಿಶೀಲಿಸಲಾಗುತ್ತಿದೆ…",
    asrProcessing: "ಆಫ್‌ಲೈನ್‌ನಲ್ಲಿ ಲಿಪ್ಯಂತರಗೊಳಿಸಲಾಗುತ್ತಿದೆ…",
    asrListening: "ಆಫ್‌ಲೈನ್‌ನಲ್ಲಿ ಕೇಳುತ್ತಿದೆ — 30 ಸೆಕೆಂಡುಗಳವರೆಗೆ ಮಾತನಾಡಿ, ನಂತರ ನಿಲ್ಲಿಸಿ",
    asrTranscribed: "ಟೈಪ್ ಮಾಡಲಾಗಿದೆ:",
    asrNoSpeech: "ಮಾತು ಪತ್ತೆಯಾಗಲಿಲ್ಲ. ಮೈಕ್ರೊಫೋನ್ ಹತ್ತಿರದಿಂದ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
    speakTestTitle: "ಮಾತಾಡಿ — ಪರೀಕ್ಷಿಸಲು ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡಿ",
    phoneTestTitle: "ಫೋನ್ ಸಂಪರ್ಕಿತವಾಗಿದೆ — ಪರೀಕ್ಷಿಸಲು \"ಮಾತಾಡಿ\" ಎಂದು ಹೇಳಿ",
    testVerifiedHide: "ಮಾತಾಡಿ ✓ ಖಚಿತವಾಗಿದೆ — ತೇಲುವ ಗುಳಿಗೆಗೆ ಮರೆಯಾಗುತ್ತಿದೆ...",
    testHintCollapse: "ಮೊದಲ ಪದ ಟೈಪ್ ಆದ ತಕ್ಷಣ, ಈ ವಿಂಡೋ ತೇಲುವ ಗುಳಿಗೆಯಾಗಿ ಚಿಕ್ಕದಾಗುತ್ತದೆ.",
    receivedPrefix: "ಟೈಪ್ ಆದದ್ದು:",
    webViewNoSpeech: "ಈ ವೆಬ್‌ವ್ಯೂನಲ್ಲಿ ಕನ್ನಡ ಧ್ವನಿ ಗುರುತಿಸುವಿಕೆ ಇಲ್ಲ — ಕೆಳಗೆ ನಿಮ್ಮ ಫೋನನ್ನು ಮೈಕ್ ಆಗಿ ಬಳಸಿ.",
    pillReady: "ಸಿದ್ಧ",
    pillListening: "ಕೇಳುತ್ತಿದೆ",
    pillTyping: "ಟೈಪ್ ಆಗುತ್ತಿದೆ...",
    pillPhoneLive: "ಫೋನ್ ಸಕ್ರಿಯ",
    tabGeneral: "ಸಾಮಾನ್ಯ",
    tabGeneralSub: "ಭಾಷೆ, ಹೂವಿನ ಥೀಮ್, ಗುಳಿಗೆ",
    tabTyping: "ಟೈಪಿಂಗ್",
    tabTypingSub: "ಪೇಸ್ಟ್ ಮೋಡ್, ಲೇಔಟ್, ಪರಿವರ್ತನೆ",
    tabFonts: "ಫಾಂಟ್‌ಗಳು",
    tabFontsDetecting: "ಪತ್ತೆಹಚ್ಚುತ್ತಿದೆ",
    tabUpdates: "ನವೀಕರಣ ಮತ್ತು ಬಗ್ಗೆ",
    tabUpdatesSub: "ಏರ್ ಅಪ್‌ಡೇಟ್, ಸಲಹೆಗಳು",
    appLanguage: "ಆ್ಯಪ್ ಭಾಷೆ",
    appLanguageSub: "ಅಗತ್ಯವಿದ್ದರೆ ಕನ್ನಡ ಫಾಂಟ್ ತಾನಾಗೇ ಬರುತ್ತದೆ.",
    langSystem: "ಸಿಸ್ಟಂ",
    langEnglish: "ಇಂಗ್ಲಿಷ್",
    langKannada: "ಕನ್ನಡ",
    flowerPalette: "ಹೂವಿನ ಥೀಮ್",
    flowerPaletteSub: "ಹೂವನ್ನು ಆರಿಸಿ ಅಥವಾ ಋತುಮಾನಕ್ಕೆ ಬಿಡಿ.",
    flowerSeasonal: "ಋತುಮಾನ",
    seasonActiveLabel: "ಈಗ:",
    snowfallTitle: "ಹೂವಿನ ಮಳೆ",
    snowfallSub: "ಮಾತಾಡುವಾಗ ಮತ್ತು ಟೈಪ್ ಮಾಡುವಾಗ ಹೂವು ಸುರಿಯುತ್ತದೆ.",
    snowfallOn: "ಚಾಲಿತ",
    snowfallOff: "ಆಫ್",
    minimizeBtn: "ಚಿಕ್ಕದಾಗಿಸಿ",
    closeBtn: "ಮುಚ್ಚಿ",
    appTheme: "ದೃಶ್ಯ ರೂಪ",
    appThemeSub: "ಲೈಟ್, ಡಾರ್ಕ್ ಅಥವಾ ಸಿಸ್ಟಂ.",
    themeSystem: "ಸಿಸ್ಟಂ",
    themeDark: "ಡಾರ್ಕ್",
    themeLight: "ಲೈಟ್",
    pillAnimTitle: "ಪಿಲ್ ಅನಿಮೇಷನ್",
    pillAnimSub: "ಟೈಪ್ ಮಾಡುವಾಗ ಲೋಗೋ ಕಾಣಿಸುತ್ತದೆ.",
    animBloom: "ಅರಳುವಿಕೆ",
    animWaves: "ಅಲೆಗಳು",
    animHalo: "ಪ್ರಭಾವಲಯ",
    intensityTitle: "ಅನಿಮೇಷನ್ ವೇಗ",
    intensitySub: "ಧ್ವನಿ ಮತ್ತು ಟೈಪಿಂಗ್ ವೇಗ.",
    intensityGentle: "ಮೃದು",
    intensityBalanced: "ಸಮತೋಲಿತ",
    intensityVivid: "ತೀವ್ರ",
    micPermissionTitle: "ಮೈಕ್ ಅನುಮತಿ",
    micPermissionSub: "OS ಸೆಟ್ಟಿಂಗ್‌ಗಳಲ್ಲಿ ಮೈಕ್ ಅನುಮತಿ ನೀಡಿ.",
    requestAccess: "ಅನುಮತಿ ಕೇಳಿ",
    openMicSettings: "ಮೈಕ್ ಸೆಟ್ಟಿಂಗ್‌ ತೆರೆಯಿರಿ",
    importFontBtn: ".ttf / .otf / .zip ಆಮದು ಮಾಡಿ",
    scanDownloads: "ಡೌನ್‌ಲೋಡ್‌ಗಳನ್ನು ಸ್ಕ್ಯಾನ್ ಮಾಡಿ",
    installNotoBtn: "1-ಕ್ಲಿಕ್ ನೋಟೋ ಕನ್ನಡ (OFL)",
    installedBadge: "ಇನ್‌ಸ್ಟಾಲ್ ಆಗಿದೆ",
    notFoundBadge: "ಕಂಡುಬಂದಿಲ್ಲ",
    installBtn: "ಇನ್‌ಸ್ಟಾಲ್ ಮಾಡಿ",
    oneClickInstall: "1-ಕ್ಲಿಕ್ ಇನ್‌ಸ್ಟಾಲ್",
    downloadBtn: "ಡೌನ್‌ಲೋಡ್",
    showOtherFonts: "ಇತರೆ ಬೆಂಬಲಿತ ಫಾಂಟ್‌ಗಳನ್ನು ತೋರಿಸಿ",
    hideOtherFonts: "ಇತರೆ ಫಾಂಟ್‌ಗಳನ್ನು ಮರೆಮಾಡಿ",
    filesDetectedLabel: "ಫಾಂಟ್ ಫೈಲ್‌ಗಳು",
    pasteModeTitle: "ವರ್ಡ್ / DTP ಪೇಸ್ಟ್ ಮೋಡ್",
    pasteModeSub: "ವರ್ಡ್ / DTP ನಲ್ಲಿ ಸ್ಮಾರ್ಟ್ ಕೋಟ್ಸ್ ತಪ್ಪಿಸುತ್ತದೆ.",
    handTypingTitle: "ಟೈಪಿಂಗ್ ಲೇಔಟ್",
    handTypingDetecting: "ಪತ್ತೆಹಚ್ಚುತ್ತಿದೆ...",
    layoutOff: "ಆಫ್",
    layoutPhonetic: "ಫೋನೆಟಿಕ್",
    layoutKagapa: "ಕಗಪ",
    layoutInscript: "ಇನ್‌ಸ್ಕ್ರಿಪ್ಟ್",
    converterTitle: "ನುಡಿ ↔ ಯೂನಿಕೋಡ್ ಮತ್ತು ಧ್ವನಿ",
    converterSub: "ಯೂನಿಕೋಡ್ ↔ ನುಡಿ ಪರಿವರ್ತಿಸಿ ಅಥವಾ ಕೇಳಿ.",
    converterPlaceholder: "ಕನ್ನಡ ಯೂನಿಕೋಡ್ ಅಥವಾ ನುಡಿ ಪಠ್ಯವನ್ನು ಅಂಟಿಸಿ...",
    toUnicodeBtn: "→ ಯೂನಿಕೋಡ್",
    toNudiBtn: "→ ನುಡಿ",
    speakBtn: "ಮಾತಾಡು",
    shortcutsTitle: "ಶಾರ್ಟ್‌ಕಟ್‌ಗಳು",
    shortcutsSub: "Ctrl+Shift+K ಮೈಕ್ · Ctrl+Shift+M ಮೋಡ್ · --minimized ಟ್ರೇ.",
    quickTestUnicode: "ತ್ವರಿತ ಪರೀಕ್ಷೆ · ಯೂನಿಕೋಡ್",
    quickTestLegacy: "ತ್ವರಿತ ಪರೀಕ್ಷೆ · ನುಡಿ",
    noTextYet: "ಇನ್ನೂ ಪಠ್ಯ ಬಂದಿಲ್ಲ",
    airUpdateTitle: "ಏರ್ ನವೀಕರಣಗಳು (OTA)",
    airUpdateSub: "ಬಳಸದಿದ್ದಾಗ ತಾನಾಗೇ ನವೀಕರಣ ಹುಡುಕುತ್ತದೆ.",
    autoUpdateOn: "ಸ್ವಯಂ ಚಾಲಿತ",
    autoUpdateOff: "ಸ್ವಯಂ ಆಫ್",
    checkNow: "ಈಗ ಪರಿಶೀಲಿಸಿ",
    checkingUpdates: "ಪರಿಶೀಲಿಸಲಾಗುತ್ತಿದೆ...",
    aboutVersionTitle: "ಮಾತಾಡು ಮಲ್ಲಿಗೆ v0.1.0",
    aboutVersionSub: "ಆಫ್‌ಲೈನ್ ಕನ್ನಡ ಧ್ವನಿ ಸೇತುವೆ · GPL-3.0.",
    githubBtn: "ಗಿಟ್‌ಹಬ್",
    helpIssuesBtn: "ದೂರುಗಳು",
    sanchayaTitle: "ಸಂಚಯ ಫಾಂಟ್ ಪರಿವರ್ತಕ",
    sanchayaSub: "15 ಶಾಸ್ತ್ರೀಯ ಫಾಂಟ್ ಮ್ಯಾಪಿಂಗ್‌ಗಳು · GPL-3.0.",
    upstreamRepoBtn: "ಮೂಲ ರೆಪೊ",
    tipsTitle: "ತ್ವರಿತ ಸಲಹೆಗಳು",
    tipsSub: "QR ಬಾರದಿದ್ದರೆ WARP ನಿಲ್ಲಿಸಿ · ವರ್ಡ್‌ನಲ್ಲಿ ಪೇಸ್ಟ್ ಮೋಡ್ ಬಳಸಿ.",
    installingKannadaFont: "ಸ್ಪಷ್ಟ ಕನ್ನಡ ಅಕ್ಷರಗಳಿಗಾಗಿ Noto Sans Kannada ಫಾಂಟ್ ಇನ್‌ಸ್ಟಾಲ್ ಆಗುತ್ತಿದೆ...",
  },
};
