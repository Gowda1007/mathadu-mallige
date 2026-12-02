use crate::injector::{self, Key};
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Query, State,
    },
    http::StatusCode,
    response::{Html, IntoResponse, Response},
    routing::get,
    Router,
};
use qrcode::{render::svg, QrCode};
use rand::distr::{Alphanumeric, SampleString};
use serde::{Deserialize, Serialize};
use std::{
    error::Error,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};
use tauri::Emitter;
use tokio::{net::TcpListener, sync::watch};

const SESSION_TOKEN_LENGTH: usize = 6;
const MOBILE_HTML: &str = include_str!("../mobile.html");

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum InputMode {
    Unicode,
    Nudi,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ConnectionInfo {
    pub qr_svg: String,
    pub lan_url: String,
    pub session_token: String,
    pub mode: InputMode,
    pub connected_clients: usize,
    pub last_unicode: String,
    pub last_nudi: String,
}

#[derive(Clone)]
pub struct ServerState {
    lan_ip: Ipv4Addr,
    port: u16,
    token_tx: watch::Sender<String>,
    mode_tx: watch::Sender<InputMode>,
    connected_clients: Arc<AtomicUsize>,
    last_test: Arc<Mutex<(String, String)>>,
}

impl ServerState {
    pub fn info(&self) -> Result<ConnectionInfo, String> {
        let token = self.token_tx.borrow().clone();
        let lan_url = format!("http://{}:{}/?token={token}", self.lan_ip, self.port);
        let qr_svg = render_qr_svg(&lan_url).map_err(|error| error.to_string())?;
        let (last_unicode, last_nudi) = self
            .last_test
            .lock()
            .map_err(|_| "Quick Test state is unavailable")?
            .clone();
        Ok(ConnectionInfo {
            qr_svg,
            lan_url,
            session_token: token,
            mode: *self.mode_tx.borrow(),
            connected_clients: self.connected_clients.load(Ordering::Relaxed),
            last_unicode,
            last_nudi,
        })
    }

    pub fn set_mode(&self, mode: InputMode) {
        self.mode_tx.send_replace(mode);
    }

    pub fn reset_token(&self) -> String {
        let token = generate_session_token();
        self.token_tx.send_replace(token.clone());
        token
    }

    fn record_test(&self, text: &str) {
        if let Ok(mut latest) = self.last_test.lock() {
            *latest = (text.to_owned(), kannada_codec::unicode_to_nudi(text));
        }
    }
}

pub async fn bind() -> Result<(TcpListener, ServerState), Box<dyn Error + Send + Sync>> {
    let address = local_ip_address::local_ip()?;
    let IpAddr::V4(lan_ip) = address else {
        return Err(std::io::Error::other(format!(
            "The active LAN address is not IPv4: {address}"
        ))
        .into());
    };
    if lan_ip.is_loopback() || lan_ip.is_unspecified() {
        return Err(std::io::Error::other(format!(
            "The active LAN address is not reachable: {lan_ip}"
        ))
        .into());
    }

    let listener = TcpListener::bind(SocketAddr::new(lan_ip.into(), 0)).await?;
    let port = listener.local_addr()?.port();
    let (token_tx, _) = watch::channel(generate_session_token());
    let (mode_tx, _) = watch::channel(InputMode::Unicode);
    let state = ServerState {
        lan_ip,
        port,
        token_tx,
        mode_tx,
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

fn render_qr_svg(content: &str) -> Result<String, qrcode::types::QrError> {
    let code = QrCode::new(content)?;
    Ok(code.render::<svg::Color>().min_dimensions(240, 240).build())
}

async fn mobile_page() -> Html<&'static str> {
    Html(MOBILE_HTML)
}

#[derive(Deserialize)]
struct WsQuery {
    token: String,
}

async fn websocket_handler(
    State((state, app)): State<(ServerState, tauri::AppHandle)>,
    Query(query): Query<WsQuery>,
    websocket: WebSocketUpgrade,
) -> Response {
    if !matches_session_token(&state, &query.token) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    websocket
        .on_upgrade(move |socket| handle_socket(socket, state, app))
        .into_response()
}

fn matches_session_token(state: &ServerState, candidate: &str) -> bool {
    *state.token_tx.borrow() == candidate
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
}

async fn handle_socket(mut socket: WebSocket, state: ServerState, app: tauri::AppHandle) {
    let mut mode_rx = state.mode_tx.subscribe();
    let mut token_rx = state.token_tx.subscribe();
    let connected = state.connected_clients.fetch_add(1, Ordering::Relaxed) + 1;
    let _ = app.emit("connection_state", connected);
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
                    if let Ok(message) = serde_json::from_str::<ClientMessage>(payload.as_str()) {
                        if let Some(text) = message_text(&message) {
                            state.record_test(&text);
                            let latest = state
                                .last_test
                                .lock()
                                .map(|value| value.clone())
                                .unwrap_or_default();
                            let _ = app.emit("quick_test", latest);
                        }
                        route_client_message(message, *mode_rx.borrow());
                    }
                }
                Some(Ok(Message::Close(_))) | None => break,
                Some(Ok(Message::Binary(_))) | Some(Ok(Message::Ping(_))) | Some(Ok(Message::Pong(_))) => {}
                Some(Err(_)) => break,
            }
        }
    }
    let connected = state.connected_clients.fetch_sub(1, Ordering::Relaxed) - 1;
    let _ = app.emit("connection_state", connected);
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
    }
}

async fn send_mode(socket: &mut WebSocket, mode: InputMode) -> Result<(), ()> {
    let payload = serde_json::to_string(&ServerMessage::ModeSync { mode }).map_err(|_| ())?;
    socket
        .send(Message::Text(payload.into()))
        .await
        .map_err(|_| ())
}

fn route_client_message(message: ClientMessage, mode: InputMode) {
    let result = match message {
        ClientMessage::Edit {
            insert,
            delete_count,
            ..
        } => injector::inject_repeated_key(Key::Backspace, delete_count)
            .and_then(|()| injector::inject_text(&insert, mode)),
        ClientMessage::Draft { text } => injector::inject_text(&text, mode),
        ClientMessage::Action { action } => injector::inject_key(match action {
            QuickAction::Space => Key::Space,
            QuickAction::Enter => Key::Enter,
            QuickAction::Backspace => Key::Backspace,
        }),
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
            lan_ip: Ipv4Addr::new(192, 168, 1, 25),
            port: 43127,
            token_tx,
            mode_tx,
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
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&body).contains("Speak in Kannada"));
    }
}
