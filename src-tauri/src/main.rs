#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tauri::RunEvent;

fn main() {
    let app = local_ai_desk_lib::build_app();
    app.run(|app_handle, event| {
        match event {
            RunEvent::ExitRequested { .. } | RunEvent::Exit => {
                local_ai_desk_lib::kill_sidecar_sync(app_handle);
            }
            _ => {}
        }
    });
}
