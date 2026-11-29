mod server;

#[tauri::command]
fn get_server_info(state: tauri::State<'_, server::ServerState>) -> server::ServerInfo {
    state.info()
}

#[tauri::command]
fn set_input_mode(state: tauri::State<'_, server::ServerState>, mode: server::InputMode) {
    state.set_mode(mode);
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![get_server_info, set_input_mode])
        .setup(|app| {
            let (listener, state) = tauri::async_runtime::block_on(server::bind())?;
            let info = state.info();
            println!(
                "Mobile voice bridge listening at http://{}:{}/",
                info.lan_ip, info.port
            );

            app.manage(state.clone());
            tauri::async_runtime::spawn(async move {
                if let Err(error) = server::serve(listener, state).await {
                    eprintln!("LAN server stopped: {error}");
                }
            });
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
