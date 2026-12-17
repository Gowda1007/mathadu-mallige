use crate::asr::{AsrAssets, AsrMode, AsrRuntime};
use crate::injector::{self, Key};
use crate::keymaps::{self, CustomKeymap};
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Query, State,
    },
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::get,
    Router,
};
use kannada_codec::LegacyFont;
use qrcode::{render::svg, QrCode};
use rand::distr::{Alphanumeric, SampleString};
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use std::{
    error::Error,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};
use tauri::{Emitter, Manager};
use tokio::{net::TcpListener, sync::watch};

const SESSION_TOKEN_LENGTH: usize = 16;
const MAX_WS_PAYLOAD_BYTES: usize = 16 * 1024;
const MAX_PHONE_AUDIO_SAMPLES: usize = 16_000 * 30;
const MAX_DELETE_COUNT: usize = 256;
const MOBILE_HTML: &str = include_str!("../mobile.html");

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum InputMode {
    Unicode,
    Nudi,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LanInterface {
    pub name: String,
    pub ip: String,
    pub is_vpn: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LegacyFontInfo {
    pub id: String,
    pub label: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ConnectionInfo {
    pub qr_svg: String,
    pub lan_url: String,
    pub lan_ip: String,
    pub vpn_detected: bool,
    pub vpn_hint: Option<String>,
    pub session_token: String,
    pub mode: InputMode,
    pub legacy_font: String,
    pub paste_fallback: bool,
    pub connected_clients: usize,
    pub last_unicode: String,
    pub last_nudi: String,
}

#[derive(Clone)]
pub struct ServerState {
    lan_ip: Arc<Mutex<Ipv4Addr>>,
    port: u16,
    token_tx: watch::Sender<String>,
    mode_tx: watch::Sender<InputMode>,
    legacy_font_id: Arc<Mutex<String>>,
    custom_keymaps: Arc<Vec<CustomKeymap>>,
    paste_fallback: Arc<AtomicBool>,
    connected_clients: Arc<AtomicUsize>,
    last_test: Arc<Mutex<(String, String)>>,
}

impl ServerState {
    pub fn current_lan_ip(&self) -> Result<Ipv4Addr, String> {
        self.lan_ip
            .lock()
            .map(|guard| *guard)
            .map_err(|_| "LAN interface state is unavailable".to_owned())
    }

    pub fn set_lan_ip(&self, ip: &str) -> Result<Ipv4Addr, String> {
        let parsed: Ipv4Addr = ip
            .trim()
            .parse()
            .map_err(|_| format!("Invalid IPv4 address: {ip}"))?;
        if parsed.is_loopback() || parsed.is_unspecified() {
            return Err(format!("LAN address is not reachable: {parsed}"));
        }
        let mut guard = self
            .lan_ip
            .lock()
            .map_err(|_| "LAN interface state is unavailable".to_owned())?;
        *guard = parsed;
        Ok(parsed)
    }

    pub fn info(&self) -> Result<ConnectionInfo, String> {
        let lan_ip = self.current_lan_ip()?;
        let token = self.token_tx.borrow().clone();
        let lan_url = format!("http://{lan_ip}:{}/?token={token}", self.port);
        let qr_svg = render_qr_svg(&lan_url).map_err(|error| error.to_string())?;
        let (last_unicode, last_nudi) = self
            .last_test
            .lock()
            .map_err(|_| "Quick Test state is unavailable")?
            .clone();
        let interfaces = list_lan_interfaces().unwrap_or_default();
        let vpn_detected = interfaces.iter().any(|iface| iface.is_vpn);
        let vpn_hint = if vpn_detected {
            Some(
                "VPN / Cloudflare WARP detected. On a phone hotspot, pause WARP if the phone cannot open the QR link, and select your Wi-Fi/Hotspot IP (192.168.x.x)."
                    .to_owned(),
            )
        } else {
            None
        };
        let legacy_font = self
            .legacy_font_id
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "nudi".to_owned());
        Ok(ConnectionInfo {
            qr_svg,
            lan_url,
            lan_ip: lan_ip.to_string(),
            vpn_detected,
            vpn_hint,
            session_token: token,
            mode: *self.mode_tx.borrow(),
            legacy_font,
            paste_fallback: self.paste_fallback.load(Ordering::Relaxed),
            connected_clients: self.connected_clients.load(Ordering::Relaxed),
            last_unicode,
            last_nudi,
        })
    }

    pub fn set_mode(&self, mode: InputMode) {
        self.mode_tx.send_replace(mode);
    }

    pub fn current_mode(&self) -> InputMode {
        *self.mode_tx.borrow()
    }

    pub fn set_paste_fallback(&self, enabled: bool) {
        self.paste_fallback.store(enabled, Ordering::Relaxed);
    }

    pub fn set_legacy_font(&self, id: &str) -> Result<(), String> {
        let is_builtin = LegacyFont::from_id(id).is_some();
        let is_custom = self.custom_keymaps.iter().any(|k| k.id == id);
        if !is_builtin && !is_custom {
            return Err(format!("Unsupported legacy font encoding: {id}"));
        }
        let mut guard = self
            .legacy_font_id
            .lock()
            .map_err(|_| "Legacy font state unavailable".to_owned())?;
        *guard = id.to_owned();
        Ok(())
    }

    pub fn list_available_fonts(&self) -> Vec<LegacyFontInfo> {
        let mut list: Vec<LegacyFontInfo> = LegacyFont::all()
            .iter()
            .map(|font| LegacyFontInfo {
                id: font.id().to_owned(),
                label: font.label().to_owned(),
            })
            .collect();
        for custom in self.custom_keymaps.iter() {
            list.push(LegacyFontInfo {
                id: custom.id.clone(),
                label: custom.label.clone(),
            });
        }
        list
    }

    pub fn reset_token(&self) -> String {
        let token = generate_session_token();
        self.token_tx.send_replace(token.clone());
        token
    }

    pub fn record_test(&self, text: &str) {
        let font_id = self
            .legacy_font_id
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "nudi".to_owned());
        let encoded =
            injector::encode_text_for_mode(text, InputMode::Nudi, &font_id, &self.custom_keymaps);
        if let Ok(mut latest) = self.last_test.lock() {
            *latest = (text.to_owned(), encoded);
        }
    }

    pub fn inject_local_text(&self, text: &str) -> Result<(String, String), String> {
        let (mode, font_id, custom_keymaps, paste) = self.injection_config();
        self.record_test(text);
        let latest = self
            .last_test
            .lock()
            .map(|value| value.clone())
            .unwrap_or_default();
        injector::inject_text_with_options(text, mode, &font_id, &custom_keymaps, paste)?;
        Ok(latest)
    }

    pub fn injection_config(&self) -> (InputMode, String, Arc<Vec<CustomKeymap>>, bool) {
        let mode = *self.mode_tx.borrow();
        let font_id = self
            .legacy_font_id
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "nudi".to_owned());
        let paste = self.paste_fallback.load(Ordering::Relaxed);
        (mode, font_id, Arc::clone(&self.custom_keymaps), paste)
    }
}

#[allow(dead_code)]
pub fn list_legacy_fonts() -> Vec<LegacyFontInfo> {
    LegacyFont::all()
        .iter()
        .map(|font| LegacyFontInfo {
            id: font.id().to_owned(),
            label: font.label().to_owned(),
        })
        .collect()
}

fn is_vpn_or_virtual_interface(name: &str, ip: Ipv4Addr) -> bool {
    let lower = name.to_ascii_lowercase();
    let name_match = [
        "warp",
        "cloudflare",
        "vpn",
        "wireguard",
        "wg",
        "tailscale",
        "zerotier",
        "tun",
        "tap",
        "utun",
        "vethernet",
        "hyper-v",
        "wsl",
        "docker",
        "vmware",
        "virtualbox",
    ]
    .iter()
    .any(|kw| lower.contains(kw));
    let octets = ip.octets();
    let cgnat_or_warp_ip =
        (octets[0] == 100 && (64..=127).contains(&octets[1])) || ip == Ipv4Addr::new(172, 16, 0, 2);
    name_match || cgnat_or_warp_ip
}

fn interface_rank(name: &str, ip: Ipv4Addr) -> (u8, String) {
    let is_vpn = is_vpn_or_virtual_interface(name, ip);
    let octets = ip.octets();
    let priority = if is_vpn {
        4
    } else if octets[0] == 192 && octets[1] == 168 {
        0 // Real Wi-Fi / phone hotspot LAN
    } else if ip.is_private() {
        1
    } else {
        2
    };
    (priority, ip.to_string())
}

pub fn list_lan_interfaces() -> Result<Vec<LanInterface>, String> {
    let interfaces = local_ip_address::list_afinet_netifas()
        .map_err(|error| format!("Could not enumerate network interfaces: {error}"))?;
    let mut items: Vec<((u8, String), LanInterface)> = interfaces
        .into_iter()
        .filter_map(|(name, addr)| match addr {
            IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => {
                let is_vpn = is_vpn_or_virtual_interface(&name, ip);
                Some((
                    interface_rank(&name, ip),
                    LanInterface {
                        name,
                        ip: ip.to_string(),
                        is_vpn,
                    },
                ))
            }
            _ => None,
        })
        .collect();
    items.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(items.into_iter().map(|(_, item)| item).collect())
}

pub async fn bind() -> Result<(TcpListener, ServerState), Box<dyn Error + Send + Sync>> {
    let lan_ip = list_lan_interfaces()
        .ok()
        .and_then(|ifaces| ifaces.into_iter().find(|i| !i.is_vpn))
        .and_then(|iface| iface.ip.parse::<Ipv4Addr>().ok())
        .or_else(|| match local_ip_address::local_ip().ok()? {
            IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => Some(ip),
            _ => None,
        })
        .ok_or_else(|| std::io::Error::other("No reachable IPv4 LAN interface found."))?;

    let listener = TcpListener::bind(SocketAddr::new(Ipv4Addr::UNSPECIFIED.into(), 0)).await?;
    let port = listener.local_addr()?.port();
    let (token_tx, _) = watch::channel(generate_session_token());
    let (mode_tx, _) = watch::channel(InputMode::Unicode);
    let custom_keymaps = Arc::new(keymaps::load_all_custom_keymaps());
    let state = ServerState {
        lan_ip: Arc::new(Mutex::new(lan_ip)),
        port,
        token_tx,
        mode_tx,
        legacy_font_id: Arc::new(Mutex::new("nudi".to_owned())),
        custom_keymaps,
        paste_fallback: Arc::new(AtomicBool::new(false)),
        connected_clients: Arc::new(AtomicUsize::new(0)),
        last_test: Arc::new(Mutex::new((String::new(), String::new()))),
    };
    Ok((listener, state))
}

pub async fn serve(
    listener: TcpListener,
    state: ServerState,
    app: tauri::AppHandle,
) -> std::io::Result<()> {
    let router = Router::new()
        .route("/", get(mobile_page))
        .route("/ws", get(websocket_handler))
        .with_state((state, app));
    axum::serve(listener, router).await
}

fn generate_session_token() -> String {
    Alphanumeric.sample_string(&mut rand::rng(), SESSION_TOKEN_LENGTH)
}

pub(crate) fn render_qr_svg(content: &str) -> Result<String, qrcode::types::QrError> {
    let code = QrCode::new(content)?;
    Ok(code.render::<svg::Color>().min_dimensions(240, 240).build())
}

async fn mobile_page() -> Response {
    let mut response = Html(MOBILE_HTML).into_response();
    let headers = response.headers_mut();
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store, max-age=0"),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    response
}

#[derive(Deserialize)]
struct WsQuery {
    token: String,
}

async fn websocket_handler(
    State((state, app)): State<(ServerState, tauri::AppHandle)>,
    headers: HeaderMap,
    Query(query): Query<WsQuery>,
    websocket: WebSocketUpgrade,
) -> Response {
    let Ok(lan_ip) = state.current_lan_ip() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    if !is_allowed_origin(&headers, lan_ip, state.port) {
        return StatusCode::FORBIDDEN.into_response();
    }
    if !matches_session_token(&state, &query.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    websocket
        .max_message_size(MAX_WS_PAYLOAD_BYTES)
        .on_upgrade(move |socket| handle_socket(socket, state, app))
        .into_response()
}

fn is_allowed_origin(headers: &HeaderMap, lan_ip: Ipv4Addr, port: u16) -> bool {
    let Some(raw) = headers.get(header::ORIGIN) else {
        return true;
    };
    let Ok(origin) = raw.to_str() else {
        return false;
    };
    let expected_lan = format!("http://{lan_ip}:{port}");
    let expected_lan_tls = format!("https://{lan_ip}:{port}");
    let expected_local = format!("http://localhost:{port}");
    let expected_loopback = format!("http://127.0.0.1:{port}");
    origin == expected_lan
        || origin == expected_lan_tls
        || origin == expected_local
        || origin == expected_loopback
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn matches_session_token(state: &ServerState, candidate: &str) -> bool {
    let current = state.token_tx.borrow();
    constant_time_eq(current.as_bytes(), candidate.as_bytes())
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientMessage {
    Edit {
        #[serde(rename = "deleteCount")]
        delete_count: usize,
        insert: String,
        #[serde(rename = "start")]
        _start: usize,
    },
    Draft {
        text: String,
    },
    Action {
        action: QuickAction,
    },
    AudioStart {
        mode: AsrMode,
    },
    AudioEnd,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum QuickAction {
    Space,
    Enter,
    Backspace,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerMessage {
    ModeSync { mode: InputMode },
    AudioResult { text: String },
    AudioError { message: String },
}

async fn handle_socket(mut socket: WebSocket, state: ServerState, app: tauri::AppHandle) {
    let mut mode_rx = state.mode_tx.subscribe();
    let mut token_rx = state.token_tx.subscribe();
    let connected = state.connected_clients.fetch_add(1, Ordering::Relaxed) + 1;
    let _ = app.emit("connection_state", connected);
    let mut audio_samples = Vec::<f32>::new();
    let mut audio_mode = AsrMode::Unprompted;
    let mut receiving_audio = false;
    let initial_mode = *mode_rx.borrow();
    if send_mode(&mut socket, initial_mode).await.is_err() {
        state.connected_clients.fetch_sub(1, Ordering::Relaxed);
        let _ = app.emit(
            "connection_state",
            state.connected_clients.load(Ordering::Relaxed),
        );
        return;
    }

    loop {
        tokio::select! {
            changed = token_rx.changed() => {
                if changed.is_err() || socket.send(Message::Close(None)).await.is_err() { break; }
                break;
            }
            changed = mode_rx.changed() => {
                if changed.is_err() { break; }
                let mode = *mode_rx.borrow_and_update();
                if send_mode(&mut socket, mode).await.is_err() { break; }
            }
            message = socket.recv() => match message {
                Some(Ok(Message::Text(payload))) => {
                    if payload.len() > MAX_WS_PAYLOAD_BYTES {
                        continue;
                    }
                    if let Ok(message) = serde_json::from_str::<ClientMessage>(payload.as_str()) {
                        match message {
                            ClientMessage::AudioStart { mode } => {
                                audio_samples.clear();
                                audio_mode = mode;
                                receiving_audio = true;
                                continue;
                            }
                            ClientMessage::AudioEnd => {
                                if !receiving_audio {
                                    continue;
                                }
                                receiving_audio = false;
                                let samples = std::mem::take(&mut audio_samples);
                                let result = transcribe_phone_audio(samples, audio_mode, &state, &app).await;
                                let response = match result {
                                    Ok(text) => ServerMessage::AudioResult { text },
                                    Err(message) => ServerMessage::AudioError { message },
                                };
                                if send_server_message(&mut socket, response).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                            other => {
                                if let Some(text) = message_text(&other) {
                                    state.record_test(&text);
                                    let latest = state
                                        .last_test
                                        .lock()
                                        .map(|value| value.clone())
                                        .unwrap_or_default();
                                    let _ = app.emit("quick_test", latest);
                                }
                                route_client_message(other, *mode_rx.borrow(), &state);
                            }
                        }
                    }
                }
                Some(Ok(Message::Close(_))) | None => break,
                Some(Ok(Message::Binary(payload))) => {
                    if !receiving_audio || payload.len() % 2 != 0 {
                        continue;
                    }
                    let incoming = payload
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&bytes| i16::from_le_bytes(bytes) as f32 / 32768.0)
                        .collect::<Vec<_>>();
                    if audio_samples.len().saturating_add(incoming.len()) > MAX_PHONE_AUDIO_SAMPLES {
                        receiving_audio = false;
                        audio_samples.clear();
                        if send_server_message(
                            &mut socket,
                            ServerMessage::AudioError {
                                message: "Phone recording exceeded the 30 second limit".to_owned(),
                            },
                        )
                        .await
                        .is_err()
                        {
                            break;
                        }
                    } else {
                        audio_samples.extend(incoming);
                    }
                }
                Some(Ok(Message::Ping(_))) | Some(Ok(Message::Pong(_))) => {}
                Some(Err(_)) => break,
            }
        }
    }
    let connected = state.connected_clients.fetch_sub(1, Ordering::Relaxed) - 1;
    let _ = app.emit("connection_state", connected);
}

async fn transcribe_phone_audio(
    samples: Vec<f32>,
    mode: AsrMode,
    state: &ServerState,
    app: &tauri::AppHandle,
) -> Result<String, String> {
    let runtime = app.state::<AsrRuntime>().inner().clone();
    let assets = AsrAssets::resolve(app);
    let text =
        tauri::async_runtime::spawn_blocking(move || runtime.transcribe(&assets, &samples, mode))
            .await
            .map_err(|error| format!("Phone audio ASR worker failed: {error}"))??;
    if text.is_empty() {
        return Err("No speech was recognized. Try speaking closer to the phone.".to_owned());
    }
    state.inject_local_text(&text)?;
    let latest = state
        .last_test
        .lock()
        .map(|value| value.clone())
        .unwrap_or_default();
    let _ = app.emit("quick_test", latest);
    Ok(text)
}

async fn send_server_message(socket: &mut WebSocket, message: ServerMessage) -> Result<(), ()> {
    let payload = serde_json::to_string(&message).map_err(|_| ())?;
    socket
        .send(Message::Text(payload.into()))
        .await
        .map_err(|_| ())
}

fn message_text(message: &ClientMessage) -> Option<String> {
    match message {
        ClientMessage::Edit { insert, .. } => Some(insert.clone()),
        ClientMessage::Draft { text } => Some(text.clone()),
        ClientMessage::Action { action } => Some(
            match action {
                QuickAction::Space => " ",
                QuickAction::Enter => "\n",
                QuickAction::Backspace => "\u{8}",
            }
            .to_owned(),
        ),
        ClientMessage::AudioStart { .. } | ClientMessage::AudioEnd => None,
    }
}

async fn send_mode(socket: &mut WebSocket, mode: InputMode) -> Result<(), ()> {
    let payload = serde_json::to_string(&ServerMessage::ModeSync { mode }).map_err(|_| ())?;
    socket
        .send(Message::Text(payload.into()))
        .await
        .map_err(|_| ())
}

fn is_valid_delete_count(delete_count: usize) -> bool {
    delete_count <= MAX_DELETE_COUNT
}

fn route_client_message(message: ClientMessage, mode: InputMode, state: &ServerState) {
    let font_id = state
        .legacy_font_id
        .lock()
        .map(|g| g.clone())
        .unwrap_or_else(|_| "nudi".to_owned());
    let paste = state.paste_fallback.load(Ordering::Relaxed);
    let result = match message {
        ClientMessage::Edit {
            insert,
            delete_count,
            ..
        } => {
            if !is_valid_delete_count(delete_count) {
                Err(format!(
                    "Rejected oversized edit: deleteCount {delete_count} exceeds {MAX_DELETE_COUNT}"
                ))
            } else {
                injector::inject_repeated_key(Key::Backspace, delete_count).and_then(|()| {
                    injector::inject_text_with_options(
                        &insert,
                        mode,
                        &font_id,
                        &state.custom_keymaps,
                        paste,
                    )
                })
            }
        }
        ClientMessage::Draft { text } => {
            injector::inject_text_with_options(&text, mode, &font_id, &state.custom_keymaps, paste)
        }
        ClientMessage::Action { action } => injector::inject_key(match action {
            QuickAction::Space => Key::Space,
            QuickAction::Enter => Key::Enter,
            QuickAction::Backspace => Key::Backspace,
        }),
        ClientMessage::AudioStart { .. } | ClientMessage::AudioEnd => return,
    };
    if let Err(error) = result {
        eprintln!("Could not inject mobile input: {error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    fn test_state() -> ServerState {
        let (token_tx, _) = watch::channel("a1B2c3".to_owned());
        let (mode_tx, _) = watch::channel(InputMode::Unicode);
        ServerState {
            lan_ip: Arc::new(Mutex::new(Ipv4Addr::new(192, 168, 1, 25))),
            port: 43127,
            token_tx,
            mode_tx,
            legacy_font_id: Arc::new(Mutex::new("nudi".to_owned())),
            custom_keymaps: Arc::new(Vec::new()),
            paste_fallback: Arc::new(AtomicBool::new(false)),
            connected_clients: Arc::new(AtomicUsize::new(0)),
            last_test: Arc::new(Mutex::new((String::new(), String::new()))),
        }
    }

    #[test]
    fn connection_info_has_tokenized_url_and_qr() {
        let info = test_state().info().unwrap();
        assert_eq!(info.lan_url, "http://192.168.1.25:43127/?token=a1B2c3");
        assert!(info.qr_svg.contains("<svg"));
        assert_eq!(info.session_token, "a1B2c3");
        assert_eq!(info.mode, InputMode::Unicode);
    }

    #[test]
    fn mode_updates_are_visible_to_subscribers() {
        let state = test_state();
        let receiver = state.mode_tx.subscribe();
        state.set_mode(InputMode::Nudi);
        assert_eq!(*receiver.borrow(), InputMode::Nudi);
        assert_eq!(state.info().unwrap().mode, InputMode::Nudi);
    }

    #[test]
    fn token_reset_changes_session_and_qr_url() {
        let state = test_state();
        let old = state.info().unwrap().session_token;
        let new = state.reset_token();
        let info = state.info().unwrap();
        assert_ne!(old, new);
        assert!(info.lan_url.ends_with(&format!("token={new}")));
    }

    #[test]
    fn stale_session_tokens_are_rejected() {
        assert!(!matches_session_token(&test_state(), "wrong"));
    }

    #[tokio::test]
    async fn root_route_serves_embedded_mobile_page() {
        use axum::http::{Request, StatusCode};
        let app = Router::new().route("/", get(mobile_page));
        let response = app
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-store, max-age=0"
        );
        assert_eq!(
            response
                .headers()
                .get(header::X_CONTENT_TYPE_OPTIONS)
                .unwrap(),
            "nosniff"
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&body).contains("Speak in Kannada"));
    }

    #[test]
    fn generated_session_token_meets_minimum_entropy_length() {
        let token = generate_session_token();
        assert!(token.len() >= 8);
        assert_eq!(token.len(), SESSION_TOKEN_LENGTH);
    }

    #[test]
    fn constant_time_eq_checks_length_and_bytes() {
        assert!(constant_time_eq(b"abcdef12", b"abcdef12"));
        assert!(!constant_time_eq(b"abcdef12", b"abcdef13"));
        assert!(!constant_time_eq(b"abcdef12", b"abcdef1"));
    }

    #[test]
    fn origin_check_blocks_cross_origin_and_allows_lan_origin() {
        let mut bad_headers = HeaderMap::new();
        bad_headers.insert(
            header::ORIGIN,
            HeaderValue::from_static("https://evil.example"),
        );
        assert!(!is_allowed_origin(
            &bad_headers,
            Ipv4Addr::new(192, 168, 1, 25),
            43127
        ));

        let mut good_headers = HeaderMap::new();
        good_headers.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://192.168.1.25:43127"),
        );
        assert!(is_allowed_origin(
            &good_headers,
            Ipv4Addr::new(192, 168, 1, 25),
            43127
        ));
        assert!(is_allowed_origin(
            &HeaderMap::new(),
            Ipv4Addr::new(192, 168, 1, 25),
            43127
        ));
    }

    #[test]
    fn oversized_delete_count_is_rejected() {
        assert!(is_valid_delete_count(5));
        assert!(is_valid_delete_count(MAX_DELETE_COUNT));
        assert!(!is_valid_delete_count(100_000));
    }

    #[test]
    fn set_lan_ip_validates_and_updates_connection_url() {
        let state = test_state();
        assert!(state.set_lan_ip("127.0.0.1").is_err());
        assert!(state.set_lan_ip("not-an-ip").is_err());
        assert!(state.set_lan_ip("10.0.0.42").is_ok());
        let info = state.info().unwrap();
        assert_eq!(info.lan_ip, "10.0.0.42");
        assert!(info.lan_url.starts_with("http://10.0.0.42:43127/?token="));
    }

    #[test]
    fn vpn_and_warp_interfaces_rank_below_wifi_hotspot() {
        let wifi = interface_rank("Wi-Fi", Ipv4Addr::new(192, 168, 43, 12));
        let warp = interface_rank("CloudflareWARP", Ipv4Addr::new(172, 16, 0, 2));
        assert!(wifi < warp);
        assert!(is_vpn_or_virtual_interface(
            "CloudflareWARP",
            Ipv4Addr::new(172, 16, 0, 2)
        ));
        assert!(!is_vpn_or_virtual_interface(
            "Wi-Fi",
            Ipv4Addr::new(192, 168, 43, 12)
        ));
    }
}
