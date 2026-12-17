mod app_context;
pub mod asr;
mod fonts;
pub mod indic_ctc;
mod injector;
mod keymaps;
mod server;
mod speech;
mod typing_engine;

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

use server::{InputMode, ServerState};
use tauri::{
    menu::{CheckMenuItem, Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Emitter, Manager, WebviewUrl, WebviewWindowBuilder,
};

struct TrayModes {
    unicode: CheckMenuItem<tauri::Wry>,
    nudi: CheckMenuItem<tauri::Wry>,
}

impl TrayModes {
    fn select(&self, mode: InputMode) {
        let _ = self.unicode.set_checked(mode == InputMode::Unicode);
        let _ = self.nudi.set_checked(mode == InputMode::Nudi);
    }
}

#[tauri::command]
fn get_connection_info(
    state: tauri::State<'_, ServerState>,
) -> Result<server::ConnectionInfo, String> {
    state.info()
}

#[tauri::command]
fn set_output_mode(
    app: AppHandle,
    state: tauri::State<'_, ServerState>,
    mode: InputMode,
) -> Result<(), String> {
    state.set_mode(mode);
    app.state::<TrayModes>().select(mode);
    app.emit("mode_changed", mode)
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn reset_session_token(
    state: tauri::State<'_, ServerState>,
) -> Result<server::ConnectionInfo, String> {
    state.reset_token();
    state.info()
}

#[tauri::command]
fn list_lan_interfaces() -> Result<Vec<server::LanInterface>, String> {
    server::list_lan_interfaces()
}

#[tauri::command]
fn set_lan_interface(
    state: tauri::State<'_, ServerState>,
    ip: String,
) -> Result<server::ConnectionInfo, String> {
    state.set_lan_ip(&ip)?;
    state.info()
}

#[tauri::command]
fn list_legacy_fonts(state: tauri::State<'_, ServerState>) -> Vec<server::LegacyFontInfo> {
    state.list_available_fonts()
}

#[tauri::command]
fn set_legacy_font(
    state: tauri::State<'_, ServerState>,
    font_id: String,
) -> Result<server::ConnectionInfo, String> {
    state.set_legacy_font(&font_id)?;
    state.info()
}

#[tauri::command]
fn scan_font_status() -> fonts::FontDetectionReport {
    fonts::scan_font_status()
}

#[tauri::command]
fn open_official_font_url(url: String) -> Result<(), String> {
    fonts::open_official_font_url(&url)
}

#[tauri::command]
fn install_font_bytes(
    filename: String,
    bytes: Vec<u8>,
) -> Result<fonts::FontInstallResult, String> {
    fonts::install_font_bytes(&filename, &bytes)
}

#[tauri::command]
fn scan_downloads_for_fonts() -> Result<Vec<fonts::DownloadFontCandidate>, String> {
    fonts::scan_downloads_for_fonts()
}

#[tauri::command]
fn install_font_from_downloads_path(path: String) -> Result<fonts::FontInstallResult, String> {
    fonts::install_font_from_downloads_path(&path)
}

#[tauri::command]
fn install_noto_kannada() -> Result<fonts::FontInstallResult, String> {
    fonts::install_noto_kannada()
}

#[tauri::command]
fn inject_pc_text(
    app: AppHandle,
    state: tauri::State<'_, ServerState>,
    text: String,
) -> Result<(), String> {
    let latest = state.inject_local_text(&text)?;
    let _ = app.emit("quick_test", latest);
    Ok(())
}

#[tauri::command]
fn inject_pc_edit(
    app: AppHandle,
    state: tauri::State<'_, ServerState>,
    insert: String,
    delete_count: usize,
) -> Result<(), String> {
    if delete_count > 256 || insert.len() > 4096 {
        return Err("Phone text edit exceeded the allowed size.".to_owned());
    }
    injector::inject_repeated_key(injector::Key::Backspace, delete_count)?;
    let (mode, font_id, custom_keymaps, paste_fallback) = state.injection_config();
    injector::inject_text_with_options(&insert, mode, &font_id, &custom_keymaps, paste_fallback)?;
    if !insert.is_empty() {
        state.record_test(&insert);
        let _ = app.emit("quick_test", (insert, String::new()));
    }
    Ok(())
}

#[tauri::command]
fn toggle_compact_mode(app: AppHandle, compact: bool) -> Result<(), String> {
    let Some(window) = app.get_webview_window("main") else {
        return Err("Main window unavailable".into());
    };
    #[cfg(target_os = "macos")]
    let (pill_w, pill_h, min_w, min_h) = (220.0_f64, 36.0_f64, 200.0_f64, 34.0_f64);
    #[cfg(not(target_os = "macos"))]
    let (pill_w, pill_h, min_w, min_h) = (276.0_f64, 46.0_f64, 240.0_f64, 42.0_f64);

    if compact {
        let _ = window.unmaximize();
        let _ = window.set_maximizable(false);
        let _ = window.set_resizable(false);
        let _ = window.set_min_size(Some(tauri::LogicalSize::new(min_w, min_h)));
        let _ = window.set_decorations(false);
        let _ = window.set_shadow(false);
        let _ = window.set_always_on_top(true);
        let _ = window.set_size(tauri::LogicalSize::new(pill_w, pill_h));
        if let Ok(Some(monitor)) = window.current_monitor() {
            let scale = monitor.scale_factor();
            let screen_w = monitor.size().width as f64 / scale;
            let x = ((screen_w - pill_w) / 2.0).max(0.0);
            let _ = window.set_position(tauri::LogicalPosition::new(x, 12.0));
        }
    } else {
        let _ = window.set_always_on_top(false);
        let _ = window.set_shadow(true);
        let _ = window.set_decorations(false);
        let _ = window.set_resizable(true);
        let _ = window.set_maximizable(true);
        let _ = window.unmaximize();
        let _ = window.set_min_size(Some(tauri::LogicalSize::new(640.0, 480.0)));
        let _ = window.set_size(tauri::LogicalSize::new(900.0, 640.0));
        let _ = window.center();
    }
    let _ = window.show();
    let _ = window.set_focus();
    let _ = app.emit("compact_mode_changed", compact);
    Ok(())
}

#[tauri::command]
fn hide_to_tray(app: AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.hide();
    }
}

#[tauri::command]
fn minimize_app_window(app: AppHandle) -> Result<(), String> {
    if let Some(window) = app.get_webview_window("main") {
        window.minimize().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn close_app_window(app: AppHandle) {
    let _ = app.remove_tray_by_id("mathadu-mallige-tray");
    for (_, win) in app.webview_windows() {
        let _ = win.close();
    }
    app.exit(0);
    std::process::exit(0);
}

#[tauri::command]
fn get_speech_engine_status() -> speech::SpeechEngineStatus {
    speech::current_speech_status()
}

#[tauri::command]
async fn get_default_pc_microphone() -> Option<String> {
    tauri::async_runtime::spawn_blocking(speech::default_input_device_name)
        .await
        .ok()
        .flatten()
}

#[tauri::command]
fn get_asr_status(app: tauri::AppHandle) -> asr::AsrStatus {
    asr::AsrAssets::resolve(&app).status()
}

#[derive(Clone, Default)]
struct LiveStreamState {
    stop_flag: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    worker: Arc<Mutex<Option<std::thread::JoinHandle<()>>>>,
    accumulated: Arc<Mutex<String>>,
}

impl LiveStreamState {
    fn stop_and_take(&self) -> String {
        if let Ok(mut sig) = self.stop_flag.lock() {
            if let Some(flag) = sig.take() {
                flag.store(true, Ordering::Relaxed);
            }
        }
        if let Ok(mut worker) = self.worker.lock() {
            if let Some(handle) = worker.take() {
                let _ = handle.join();
            }
        }
        self.accumulated
            .lock()
            .map(|mut s| std::mem::take(&mut *s))
            .unwrap_or_default()
    }

    fn reset(&self) {
        let _ = self.stop_and_take();
    }
}

#[derive(Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct LiveTranscriptPayload {
    chunk: String,
    full: String,
}

fn append_and_inject_chunk(
    app: &AppHandle,
    state: &ServerState,
    accumulated: &Arc<Mutex<String>>,
    raw_chunk: &str,
) {
    let trimmed = raw_chunk.trim();
    if trimmed.is_empty() {
        return;
    }
    let (chunk_to_inject, full) = {
        let Ok(mut acc) = accumulated.lock() else {
            return;
        };
        let last_word = acc.split_whitespace().last().unwrap_or("");
        let mut words = trimmed.split_whitespace().collect::<Vec<_>>();
        if !last_word.is_empty() && words.first().copied() == Some(last_word) {
            words.remove(0);
        }
        let deduped = words.join(" ");
        if deduped.is_empty() {
            return;
        }
        if !acc.is_empty() {
            acc.push(' ');
        }
        acc.push_str(&deduped);
        (deduped, acc.clone())
    };

    if let Ok(latest) = state.inject_local_text(&format!("{chunk_to_inject} ")) {
        let _ = app.emit("quick_test", latest);
    }
    let _ = app.emit(
        "pc_live_transcript",
        LiveTranscriptPayload {
            chunk: chunk_to_inject,
            full,
        },
    );
}

#[tauri::command]
async fn start_native_pc_mic(
    app: tauri::AppHandle,
    mic: tauri::State<'_, speech::NativeMicState>,
    runtime: tauri::State<'_, asr::AsrRuntime>,
    state: tauri::State<'_, ServerState>,
    live: tauri::State<'_, LiveStreamState>,
    mode: Option<asr::AsrMode>,
) -> Result<String, String> {
    live.reset();
    let warm_runtime = runtime.inner().clone();
    let warm_assets = asr::AsrAssets::resolve(&app);
    std::thread::spawn(move || {
        warm_runtime.warm_up(&warm_assets);
    });
    let mic_clone = mic.inner().clone();
    let app_for_mic = app.clone();
    let device_name = tauri::async_runtime::spawn_blocking(move || {
        mic_clone.start(move |level| {
            let _ = app_for_mic.emit("pc_mic_level", level);
        })
    })
    .await
    .map_err(|e| format!("Mic start worker failed: {e}"))??;

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_worker = Arc::clone(&stop_flag);
    let mic_stream = mic.inner().clone();
    let runtime_stream = runtime.inner().clone();
    let assets_stream = asr::AsrAssets::resolve(&app);
    let state_stream = state.inner().clone();
    let acc_stream = Arc::clone(&live.accumulated);
    let app_stream = app.clone();
    let asr_mode = mode.unwrap_or(asr::AsrMode::Casual);

    let handle = std::thread::Builder::new()
        .name("mallige-live-asr".to_string())
        .spawn(move || {
            while !stop_worker.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(200));
                if stop_worker.load(Ordering::Relaxed) {
                    break;
                }
                if let Some(chunk) = mic_stream.take_chunk_if_ready(40_000, 16_000 * 6, 0.005) {
                    if let Ok(text) = runtime_stream.transcribe(&assets_stream, &chunk, asr_mode) {
                        append_and_inject_chunk(&app_stream, &state_stream, &acc_stream, &text);
                    }
                }
            }
        })
        .map_err(|e| format!("Failed to start live ASR stream: {e}"))?;

    if let Ok(mut sig) = live.stop_flag.lock() {
        *sig = Some(stop_flag);
    }
    if let Ok(mut worker) = live.worker.lock() {
        *worker = Some(handle);
    }
    Ok(device_name)
}

#[tauri::command]
async fn stop_native_pc_mic(
    mic: tauri::State<'_, speech::NativeMicState>,
    live: tauri::State<'_, LiveStreamState>,
) -> Result<(), String> {
    let mic = mic.inner().clone();
    let live = live.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _ = live.stop_and_take();
        mic.stop();
    })
    .await
    .map_err(|e| format!("Mic stop worker failed: {e}"))
}

#[tauri::command]
async fn transcribe_pc_mic(
    app: tauri::AppHandle,
    mic: tauri::State<'_, speech::NativeMicState>,
    runtime: tauri::State<'_, asr::AsrRuntime>,
    state: tauri::State<'_, ServerState>,
    live: tauri::State<'_, LiveStreamState>,
    mode: asr::AsrMode,
) -> Result<String, String> {
    let live_clone = live.inner().clone();
    let mic_clone = mic.inner().clone();
    let runtime = runtime.inner().clone();
    let state = state.inner().clone();
    let assets = asr::AsrAssets::resolve(&app);
    tauri::async_runtime::spawn_blocking(move || {
        let prior = live_clone.stop_and_take();
        let samples = mic_clone.stop_and_take_recording();
        let acc = Arc::new(Mutex::new(prior));
        if samples.len() >= 4_000 {
            let tail = runtime.transcribe(&assets, &samples, mode)?;
            append_and_inject_chunk(&app, &state, &acc, &tail);
        }
        Ok(acc.lock().map(|s| s.clone()).unwrap_or_default())
    })
    .await
    .map_err(|e| format!("ASR worker failed: {e}"))?
}

#[tauri::command]
async fn transcribe_phone_audio(
    app: tauri::AppHandle,
    runtime: tauri::State<'_, asr::AsrRuntime>,
    pcm_samples: Vec<i16>,
    mode: asr::AsrMode,
) -> Result<String, String> {
    const MAX_PHONE_SAMPLES: usize = 16_000 * 30;
    if pcm_samples.is_empty() || pcm_samples.len() > MAX_PHONE_SAMPLES {
        return Err("Phone audio must contain between 1 sample and 30 seconds of audio.".into());
    }
    let samples = pcm_samples
        .into_iter()
        .map(|sample| sample as f32 / 32768.0)
        .collect::<Vec<_>>();
    let assets = asr::AsrAssets::resolve(&app);
    let runtime = runtime.inner().clone();
    tauri::async_runtime::spawn_blocking(move || runtime.transcribe(&assets, &samples, mode))
        .await
        .map_err(|error| format!("ASR worker failed: {error}"))?
}

#[tauri::command]
fn render_qr_svg(content: String) -> Result<String, String> {
    if content.len() > 2048 || !(content.starts_with("https://") || content.starts_with("http://"))
    {
        return Err("QR links must be HTTP or HTTPS and no longer than 2048 bytes.".into());
    }
    server::render_qr_svg(&content).map_err(|error| error.to_string())
}

#[tauri::command]
fn set_paste_fallback(
    state: tauri::State<'_, ServerState>,
    enabled: bool,
) -> Result<server::ConnectionInfo, String> {
    state.set_paste_fallback(enabled);
    state.info()
}

#[tauri::command]
fn match_font_to_keymap(font_name: String) -> Option<&'static str> {
    kannada_codec::match_font_to_legacy_id(&font_name)
}

#[tauri::command]
fn open_mic_privacy_settings() -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        std::process::Command::new("cmd")
            .args(["/C", "start", "", "ms-settings:privacy-microphone"])
            .creation_flags(0x0800_0000)
            .spawn()
            .map_err(|e| format!("Could not open Windows Microphone settings: {e}"))?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
            .spawn()
            .map_err(|e| format!("Could not open macOS Microphone settings: {e}"))?;
        Ok(())
    }

    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        std::process::Command::new("gnome-control-center")
            .arg("sound")
            .spawn()
            .map_err(|_| {
                "Open your system Sound / Privacy settings to allow microphone access.".to_owned()
            })?;
        Ok(())
    }
}

#[derive(Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct PetalsOverlayPayload {
    active: bool,
    flower: String,
    dark: bool,
}

#[tauri::command]
async fn sync_petals_overlay(
    app: AppHandle,
    active: bool,
    flower: String,
    dark: bool,
) -> Result<(), String> {
    if let Some(overlay) = app.get_webview_window("petals-overlay") {
        let _ = overlay.set_ignore_cursor_events(true);
        if active {
            let _ = overlay.show();
        } else {
            let _ = overlay.hide();
        }
        let _ = overlay.emit(
            "petals_overlay_update",
            PetalsOverlayPayload {
                active,
                flower,
                dark,
            },
        );
        return Ok(());
    }

    if !active {
        return Ok(());
    }

    let (w, h) = app
        .get_webview_window("main")
        .and_then(|m| m.current_monitor().ok().flatten())
        .map(|mon| {
            let s = mon.scale_factor();
            (mon.size().width as f64 / s, mon.size().height as f64 / s)
        })
        .unwrap_or((1280.0, 720.0));

    let overlay = WebviewWindowBuilder::new(
        &app,
        "petals-overlay",
        WebviewUrl::App("index.html?overlay=petals".into()),
    )
    .title("Mathadu Mallige Petals")
    .inner_size(w, h)
    .position(0.0, 0.0)
    .decorations(false)
    .transparent(true)
    .shadow(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .focused(false)
    .resizable(false)
    .visible(false)
    .build()
    .map_err(|e| e.to_string())?;

    let _ = overlay.set_ignore_cursor_events(true);
    let _ = overlay.show();
    let _ = overlay.emit(
        "petals_overlay_update",
        PetalsOverlayPayload {
            active,
            flower,
            dark,
        },
    );
    Ok(())
}

fn render_flower_icon(flower: &str, dark: bool) -> tauri::image::Image<'static> {
    // Petals and center of Mallige Hoovu always stay white + gold; only the surrounding badge changes per theme.
    let petal: [u8; 3] = [255, 255, 255];
    let center: [u8; 3] = [234, 179, 8];
    let bg: [u8; 3] = match (flower, dark) {
        ("sampige", true) => [56, 32, 8],
        ("sampige", false) => [180, 83, 9],
        ("sevantige", true) => [68, 14, 28],
        ("sevantige", false) => [190, 18, 60],
        ("kanakaambara", true) => [66, 25, 10],
        ("kanakaambara", false) => [194, 65, 12],
        ("neelambari", true) => [24, 22, 64],
        ("neelambari", false) => [67, 56, 202],
        (_, true) => [14, 28, 30],
        (_, false) => [15, 118, 110],
    };

    let size = 32_usize;
    let mut pixels = vec![0_u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 + 0.5 - 16.0;
            let fy = y as f32 + 0.5 - 16.0;
            let dist = (fx * fx + fy * fy).sqrt();
            let idx = (y * size + x) * 4;

            if dist > 15.2 {
                continue;
            }
            let edge_alpha = ((15.2 - dist).clamp(0.0, 1.0) * 255.0) as u8;

            // 7-petal Mallige Hoovu polar curve
            let angle = fy.atan2(fx);
            let lobe = (7.0 * angle).cos().max(0.0).powf(1.6);
            let petal_outer = 6.5 + 6.8 * lobe;

            let rgb = if dist <= 3.1 {
                center
            } else if dist <= petal_outer && dist >= 2.8 {
                petal
            } else {
                bg
            };

            pixels[idx] = rgb[0];
            pixels[idx + 1] = rgb[1];
            pixels[idx + 2] = rgb[2];
            pixels[idx + 3] = edge_alpha;
        }
    }
    tauri::image::Image::new_owned(pixels, size as u32, size as u32)
}

#[tauri::command]
fn set_flower_icon_theme(app: AppHandle, flower: String, dark: Option<bool>) -> Result<(), String> {
    let icon = render_flower_icon(&flower, dark.unwrap_or(true));
    if let Some(tray) = app.tray_by_id("mathadu-mallige-tray") {
        let _ = tray.set_icon(Some(icon.clone()));
    }
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.set_icon(icon);
    }
    Ok(())
}

#[tauri::command]
fn get_active_app_context() -> app_context::ActiveAppContext {
    app_context::current_app_context()
}

#[tauri::command]
fn focus_typing_target() {
    app_context::focus_last_external_or_notepad();
}

#[tauri::command]
fn get_typing_layout(
    state: tauri::State<'_, typing_engine::TypingEngineState>,
) -> typing_engine::TypingLayout {
    state.get_layout()
}

#[tauri::command]
fn set_typing_layout(
    state: tauri::State<'_, typing_engine::TypingEngineState>,
    server: tauri::State<'_, ServerState>,
    layout: typing_engine::TypingLayout,
) -> typing_engine::TypingLayout {
    state.set_layout(layout);
    state.ensure_hook(server.inner().clone());
    layout
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct ScriptConversionResult {
    detected_script: String,
    converted: String,
}

#[tauri::command]
fn convert_text_between_scripts(text: String, target: String) -> ScriptConversionResult {
    let detected_script = kannada_codec::detect_text_script(&text).to_owned();
    let converted = kannada_codec::convert_selected_text(&text, &target);
    ScriptConversionResult {
        detected_script,
        converted,
    }
}

#[tauri::command]
async fn check_for_app_update() -> Result<String, String> {
    let current = env!("CARGO_PKG_VERSION");
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let mut cmd = tokio::process::Command::new(curl_bin);
    cmd.args([
        "-fsSL",
        "--max-time",
        "5",
        "-H",
        "User-Agent: MathaduMallige-Updater",
        "https://api.github.com/repos/Gowda1007/mathadu-mallige/releases/latest",
    ]);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    let output = cmd
        .output()
        .await
        .map_err(|e| format!("Update check failed: {e}"))?;
    if !output.status.success() {
        return Ok(format!(
            "Up to date (v{current}) — no published release found yet."
        ));
    }
    let json: serde_json::Value =
        serde_json::from_slice(&output.stdout).unwrap_or(serde_json::Value::Null);
    if let Some(tag) = json.get("tag_name").and_then(|v| v.as_str()) {
        let latest = tag.trim_start_matches('v');
        if latest != current {
            Ok(format!("Update available: v{latest} (current v{current})"))
        } else {
            Ok(format!("You are on the latest version (v{current})."))
        }
    } else {
        Ok(format!("You are on v{current}."))
    }
}

fn show_qr_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

fn set_mode_from_tray(app: &AppHandle, mode: InputMode) {
    app.state::<ServerState>().set_mode(mode);
    app.state::<TrayModes>().select(mode);
    let _ = app.emit("mode_changed", mode);
}

fn build_tray(app: &mut tauri::App) -> tauri::Result<()> {
    let unicode = CheckMenuItem::with_id(
        app,
        "mode-unicode",
        "Mode: Unicode Kannada",
        true,
        true,
        None::<&str>,
    )?;
    let nudi = CheckMenuItem::with_id(
        app,
        "mode-nudi",
        "Mode: Legacy Nudi ASCII",
        true,
        false,
        None::<&str>,
    )?;
    let show = MenuItem::with_id(app, "show", "Show Full Window", true, None::<&str>)?;
    let mini = MenuItem::with_id(
        app,
        "mini",
        "Floating Pill (Always on Top)",
        true,
        None::<&str>,
    )?;
    let reset = MenuItem::with_id(app, "reset", "Reset Session Token", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&unicode, &nudi, &show, &mini, &reset, &quit])?;
    app.manage(TrayModes { unicode, nudi });

    let icon = app
        .default_window_icon()
        .cloned()
        .unwrap_or_else(|| tauri::image::Image::new_owned(vec![20, 107, 93, 255], 1, 1));
    TrayIconBuilder::with_id("mathadu-mallige-tray")
        .icon(icon)
        .tooltip("Mathadu Mallige - Modern Kannada Voice. Classic Nudi Support.")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let _ = tray.app_handle().emit("global_toggle_mic", ());
            }
        })
        .on_menu_event(|app, event| match event.id().as_ref() {
            "mode-unicode" => set_mode_from_tray(app, InputMode::Unicode),
            "mode-nudi" => set_mode_from_tray(app, InputMode::Nudi),
            "show" => {
                let _ = toggle_compact_mode(app.clone(), false);
            }
            "mini" => {
                let _ = toggle_compact_mode(app.clone(), true);
            }
            "reset" => {
                let _ = app.state::<ServerState>().reset_token();
                let _ = app.emit("token_reset", ());
            }
            "quit" => app.exit(0),
            _ => {}
        })
        .build(app)?;
    Ok(())
}

#[cfg(windows)]
fn clear_denied_webview_mic_pref() {
    let Ok(local_app_data) = std::env::var("LOCALAPPDATA") else {
        return;
    };
    let prefs_path = std::path::PathBuf::from(local_app_data)
        .join("com.mathadumallige.desktop")
        .join("EBWebView")
        .join("Default")
        .join("Preferences");
    let Ok(raw) = std::fs::read_to_string(&prefs_path) else {
        return;
    };
    let Ok(mut doc) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return;
    };
    let Some(mic_map) = doc
        .pointer_mut("/profile/content_settings/exceptions/media_stream_mic")
        .and_then(|v| v.as_object_mut())
    else {
        return;
    };
    let before = mic_map.len();
    mic_map.retain(|_, val| val.get("setting").and_then(|s| s.as_i64()) != Some(2));
    if mic_map.len() != before {
        if let Ok(updated) = serde_json::to_string(&doc) {
            let _ = std::fs::write(&prefs_path, updated);
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    #[cfg(windows)]
    clear_denied_webview_mic_pref();

    #[allow(unused_mut)]
    let mut builder = tauri::Builder::default()
        .on_permission_request(|_webview, kind| {
            use tauri::webview::{PermissionKind, PermissionResponse};
            match kind {
                PermissionKind::Microphone => PermissionResponse::Allow,
                _ => PermissionResponse::Default,
            }
        })
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_qr_window(app)
        }));

    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    {
        use tauri_plugin_global_shortcut::{Code, Modifiers, Shortcut, ShortcutState};
        let mic_shortcut = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyK);
        let mode_shortcut = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyM);
        builder = builder.plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(move |app, shortcut, event| {
                    if event.state() != ShortcutState::Pressed {
                        return;
                    }
                    if shortcut == &mic_shortcut {
                        let _ = app.emit("global_toggle_mic", ());
                    } else if shortcut == &mode_shortcut {
                        let state = app.state::<ServerState>();
                        let next = match state.current_mode() {
                            InputMode::Unicode => InputMode::Nudi,
                            InputMode::Nudi => InputMode::Unicode,
                        };
                        state.set_mode(next);
                        app.state::<TrayModes>().select(next);
                        let _ = app.emit("mode_changed", next);
                    }
                })
                .build(),
        );
    }

    let app = builder
        .invoke_handler(tauri::generate_handler![
            get_connection_info,
            set_output_mode,
            reset_session_token,
            list_lan_interfaces,
            set_lan_interface,
            list_legacy_fonts,
            set_legacy_font,
            scan_font_status,
            open_official_font_url,
            install_font_bytes,
            scan_downloads_for_fonts,
            install_font_from_downloads_path,
            install_noto_kannada,
            inject_pc_text,
            inject_pc_edit,
            toggle_compact_mode,
            hide_to_tray,
            minimize_app_window,
            close_app_window,
            get_speech_engine_status,
            get_default_pc_microphone,
            get_asr_status,
            start_native_pc_mic,
            stop_native_pc_mic,
            transcribe_pc_mic,
            transcribe_phone_audio,
            render_qr_svg,
            set_paste_fallback,
            match_font_to_keymap,
            open_mic_privacy_settings,
            get_active_app_context,
            focus_typing_target,
            get_typing_layout,
            set_typing_layout,
            convert_text_between_scripts,
            check_for_app_update,
            set_flower_icon_theme,
            sync_petals_overlay
        ])
        .setup(|app| {
            app.manage(typing_engine::TypingEngineState::default());
            app.manage(speech::NativeMicState::default());
            app.manage(asr::AsrRuntime::default());
            app.manage(LiveStreamState::default());
            let (listener, state) =
                tauri::async_runtime::block_on(server::bind()).map_err(std::io::Error::other)?;
            let info = state.info().map_err(std::io::Error::other)?;
            println!("Mobile voice bridge listening at {}", info.lan_url);
            app.manage(state.clone());
            build_tray(app)?;
            if std::env::args().any(|a| a == "--show-window") {
                show_qr_window(app.handle());
            } else if std::env::args().any(|a| a == "--minimized") {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.hide();
                }
            }
            #[cfg(not(any(target_os = "android", target_os = "ios")))]
            {
                use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut};
                let mic_shortcut =
                    Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyK);
                let mode_shortcut =
                    Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyM);
                if let Err(err) = app.global_shortcut().register(mic_shortcut) {
                    eprintln!("Could not register Ctrl+Shift+K shortcut: {err}");
                }
                if let Err(err) = app.global_shortcut().register(mode_shortcut) {
                    eprintln!("Could not register Ctrl+Shift+M shortcut: {err}");
                }
            }
            let app_handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                if let Err(error) = server::serve(listener, state, app_handle).await {
                    eprintln!("LAN server stopped: {error}");
                }
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            #[cfg(not(any(target_os = "android", target_os = "ios")))]
            {
                use tauri_plugin_global_shortcut::GlobalShortcutExt;
                let _ = app_handle.global_shortcut().unregister_all();
            }
        }
    });
}
