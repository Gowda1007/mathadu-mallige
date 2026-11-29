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
};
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
pub struct ServerInfo {
    pub lan_ip: String,
    pub port: u16,
    pub token: String,
    pub url: String,
    pub qr_svg: String,
    pub mode: InputMode,
}

#[derive(Clone)]
pub struct ServerState {
    token: String,
    info: ServerInfo,
    mode_tx: watch::Sender<InputMode>,
}

impl ServerState {
    pub fn info(&self) -> ServerInfo {
        let mut info = self.info.clone();
        info.mode = *self.mode_tx.borrow();
        info
    }

    pub fn set_mode(&self, mode: InputMode) {
        self.mode_tx.send_replace(mode);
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
    let token = generate_session_token();
    let state = create_state(lan_ip, port, token)?;
    Ok((listener, state))
}

pub async fn serve(listener: TcpListener, state: ServerState) -> std::io::Result<()> {
    let app = Router::new()
        .route("/", get(mobile_page))
        .route("/ws", get(websocket_handler))
        .with_state(state);

    axum::serve(listener, app).await
}

fn create_state(
    lan_ip: Ipv4Addr,
    port: u16,
    token: String,
) -> Result<ServerState, qrcode::types::QrError> {
    let url = format!("http://{lan_ip}:{port}/?token={token}");
    let qr_svg = render_qr_svg(&url)?;
    let (mode_tx, _) = watch::channel(InputMode::Unicode);

    Ok(ServerState {
        token: token.clone(),
        info: ServerInfo {
            lan_ip: lan_ip.to_string(),
            port,
            token,
            url,
            qr_svg,
            mode: InputMode::Unicode,
        },
        mode_tx,
    })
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
    State(state): State<ServerState>,
    Query(query): Query<WsQuery>,
    websocket: WebSocketUpgrade,
) -> Response {
    if query.token != state.token {
        return StatusCode::UNAUTHORIZED.into_response();
    }

    websocket
        .on_upgrade(move |socket| handle_socket(socket, state))
        .into_response()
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
    Clear,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerMessage {
    Mode { mode: InputMode },
}

async fn handle_socket(mut socket: WebSocket, state: ServerState) {
    let mut mode_rx = state.mode_tx.subscribe();
    if send_mode(&mut socket, *mode_rx.borrow()).await.is_err() {
        return;
    }

    loop {
        tokio::select! {
            changed = mode_rx.changed() => {
                if changed.is_err() {
                    break;
                }
                let mode = *mode_rx.borrow_and_update();
                if send_mode(&mut socket, mode).await.is_err() {
                    break;
                }
            }
            message = socket.recv() => {
                match message {
                    Some(Ok(Message::Text(payload))) => {
                        let raw = payload.to_string();
                        println!("WebSocket message: {raw}");
                        match serde_json::from_str::<ClientMessage>(&raw) {
                            Ok(message) => log_client_message(message),
                            Err(error) => eprintln!("Invalid mobile message: {error}"),
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Binary(payload))) => {
                        eprintln!("Ignoring unexpected binary message ({} bytes)", payload.len());
                    }
                    Some(Ok(Message::Ping(_))) | Some(Ok(Message::Pong(_))) => {}
                    Some(Err(error)) => {
                        eprintln!("Mobile WebSocket receive failed: {error}");
                        break;
                    }
                }
            }
        }
    }
}

async fn send_mode(socket: &mut WebSocket, mode: InputMode) -> Result<(), ()> {
    let payload = match serde_json::to_string(&ServerMessage::Mode { mode }) {
        Ok(payload) => payload,
        Err(error) => {
            eprintln!("Could not serialize input mode: {error}");
            return Err(());
        }
    };

    socket
        .send(Message::Text(payload.into()))
        .await
        .map_err(|error| {
            eprintln!("Could not send input mode to mobile: {error}");
        })
}

fn log_client_message(message: ClientMessage) {
    match message {
        ClientMessage::Edit {
            insert,
            delete_count,
            _start,
        } => {
            println!("Mobile edit removes {delete_count} character(s)");
            log_unicode_text(&insert);
        }
        ClientMessage::Draft { text } => log_unicode_text(&text),
        ClientMessage::Action { action } => {
            let text = match action {
                QuickAction::Space => " ",
                QuickAction::Enter => "\n",
                QuickAction::Backspace => "\u{8}",
                QuickAction::Clear => "",
            };
            log_unicode_text(text);
        }
    }
}

fn log_unicode_text(text: &str) {
    println!("Raw Unicode: {text:?}");
    println!("Legacy Nudi: {:?}", kannada_codec::unicode_to_nudi(text));
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    fn test_state() -> ServerState {
        create_state(Ipv4Addr::new(192, 168, 1, 25), 43127, "a1B2c3".into())
            .expect("test QR code should render")
    }

    #[test]
    fn session_token_has_six_alphanumeric_characters() {
        let token = generate_session_token();
        assert_eq!(token.len(), SESSION_TOKEN_LENGTH);
        assert!(token
            .chars()
            .all(|character| character.is_ascii_alphanumeric()));
    }

    #[test]
    fn server_info_contains_tokenized_url_and_svg() {
        let state = test_state();
        let info = state.info();

        assert_eq!(info.url, "http://192.168.1.25:43127/?token=a1B2c3");
        assert!(info.qr_svg.contains("<svg"));
        assert_eq!(info.token, "a1B2c3");
        assert_eq!(info.mode, InputMode::Unicode);
    }

    #[test]
    fn mode_updates_are_visible_to_existing_subscribers() {
        let state = test_state();
        let receiver = state.mode_tx.subscribe();

        state.set_mode(InputMode::Nudi);

        assert_eq!(*receiver.borrow(), InputMode::Nudi);
        assert_eq!(state.info().mode, InputMode::Nudi);
    }

    #[tokio::test]
    async fn websocket_rejects_an_invalid_session_token() {
        let app = Router::new()
            .route("/", get(mobile_page))
            .route("/ws", get(websocket_handler))
            .with_state(test_state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/ws?token=wrong")
                    .header("connection", "upgrade")
                    .header("upgrade", "websocket")
                    .header("sec-websocket-version", "13")
                    .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
                    .body(Body::empty())
                    .expect("request should build"),
            )
            .await
            .expect("router should handle request");

        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn root_route_serves_the_embedded_mobile_page() {
        let app = Router::new()
            .route("/", get(mobile_page))
            .with_state(test_state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/")
                    .body(Body::empty())
                    .expect("request should build"),
            )
            .await
            .expect("router should handle request");

        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("embedded page body should be readable");
        assert!(String::from_utf8_lossy(&body).contains("Speak in Kannada"));
    }
}
