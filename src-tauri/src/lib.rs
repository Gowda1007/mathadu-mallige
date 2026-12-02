mod injector;
mod server;

use server::{InputMode, ServerState};
use tauri::{
    menu::{CheckMenuItem, Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Emitter, Manager,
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
    let show = MenuItem::with_id(app, "show", "Show QR Window", true, None::<&str>)?;
    let reset = MenuItem::with_id(app, "reset", "Reset Session Token", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&unicode, &nudi, &show, &reset, &quit])?;
    app.manage(TrayModes { unicode, nudi });

    let mark = ["10001", "11011", "10101", "10001", "10001"];
    let mut pixels = Vec::with_capacity(32 * 32 * 4);
    for y in 0_usize..32 {
        for x in 0_usize..32 {
            let cell_x = x.saturating_sub(8) / 3;
            let cell_y = y.saturating_sub(8) / 3;
            let is_mark = x >= 8
                && y >= 8
                && cell_y < mark.len()
                && cell_x < 5
                && mark[cell_y].as_bytes()[cell_x] == b'1';
            pixels.extend_from_slice(if is_mark {
                &[255, 255, 255, 255]
            } else {
                &[20, 107, 93, 255]
            });
        }
    }
    let icon = tauri::image::Image::new_owned(pixels, 32, 32);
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
                show_qr_window(tray.app_handle());
            }
        })
        .on_menu_event(|app, event| match event.id().as_ref() {
            "mode-unicode" => set_mode_from_tray(app, InputMode::Unicode),
            "mode-nudi" => set_mode_from_tray(app, InputMode::Nudi),
            "show" => show_qr_window(app),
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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_qr_window(app)
        }))
        .invoke_handler(tauri::generate_handler![
            get_connection_info,
            set_output_mode,
            reset_session_token
        ])
        .setup(|app| {
            let (listener, state) =
                tauri::async_runtime::block_on(server::bind()).map_err(std::io::Error::other)?;
            let info = state.info().map_err(std::io::Error::other)?;
            println!("Mobile voice bridge listening at {}", info.lan_url);
            app.manage(state.clone());
            build_tray(app)?;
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
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
