#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod api;
mod gguf;
mod hardware;
mod hf;
mod installer;
mod manager;
mod presets;
mod recommend;
mod settings;
mod telemetry;

use api::{UserEvent, start_http_server};
use manager::{AppState, spawn_poller, start_preset, stop_all_servers};
use std::os::windows::process::CommandExt;
use std::process::Command;
use std::sync::{Arc, Mutex};
use tao::dpi::{LogicalPosition, LogicalSize};
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::window::{Icon as WindowIcon, WindowBuilder};
use telemetry::CREATE_NO_WINDOW;
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon as TrayIconImg, MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use windows_sys::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError};
use windows_sys::Win32::System::Threading::CreateMutexW;
use wry::{Rect, WebViewBuilder};

const ICON_32_RGBA: &[u8] = include_bytes!("../assets/icon-32.rgba");

fn acquire_single_instance() -> bool {
    let mut name: Vec<u16> = "Local\\LLMDeckSingleInstance\0".encode_utf16().collect();
    unsafe {
        let handle = CreateMutexW(std::ptr::null(), 1, name.as_mut_ptr());
        if handle.is_null() {
            return true;
        }
        GetLastError() != ERROR_ALREADY_EXISTS
    }
}

fn instance_port_path() -> std::path::PathBuf {
    settings::settings_path()
        .parent()
        .map(|p| p.join("instance.port"))
        .unwrap_or_else(|| std::path::PathBuf::from("instance.port"))
}

fn notify_existing_instance() -> bool {
    let Ok(raw) = std::fs::read_to_string(instance_port_path()) else {
        return false;
    };
    let Ok(port) = raw.trim().parse::<u16>() else {
        return false;
    };
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_millis(600)))
        .http_status_as_error(false)
        .build()
        .into();
    agent
        .post(&format!("http://127.0.0.1:{port}/api/show"))
        .send("")
        .map(|r| r.status().as_u16() == 200)
        .unwrap_or(false)
}

fn kill_stale_instances() {
    let me = std::process::id();
    let _ = Command::new("taskkill")
        .args(["/F", "/FI", &format!("PID ne {me}"), "/IM", "llm-deck.exe"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    std::thread::sleep(std::time::Duration::from_millis(250));
}

fn save_instance_port(port: u16) {
    let path = instance_port_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, port.to_string());
}

fn main() {
    if !acquire_single_instance() {
        if notify_existing_instance() {
            return;
        }
        // Existing process did not respond to /api/show (stale or zombie) - clean it up and start fresh.
        kill_stale_instances();
        let _ = acquire_single_instance();
    }

    let state = Arc::new(Mutex::new(AppState::new()));
    spawn_poller(Arc::clone(&state));

    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();
    let port = start_http_server(Arc::clone(&state), proxy.clone());
    save_instance_port(port);

    let win_icon = WindowIcon::from_rgba(ICON_32_RGBA.to_vec(), 32, 32).ok();
    let window = WindowBuilder::new()
        .with_title("LLM Deck")
        .with_window_icon(win_icon)
        .with_inner_size(LogicalSize::new(1180.0, 780.0))
        .with_min_inner_size(LogicalSize::new(820.0, 540.0))
        .build(&event_loop)
        .expect("create main window");

    // System tray menu
    let item_show = MenuItem::new("Show / Hide LLM Deck", true, None);
    let item_start = MenuItem::new("Start Basalt (LAN)", true, None);
    let item_stop = MenuItem::new("Stop Server", true, None);
    let item_quit = MenuItem::new("Quit", true, None);
    let tray_menu = Menu::new();
    let _ = tray_menu.append(&item_show);
    let _ = tray_menu.append(&PredefinedMenuItem::separator());
    let _ = tray_menu.append(&item_start);
    let _ = tray_menu.append(&item_stop);
    let _ = tray_menu.append(&PredefinedMenuItem::separator());
    let _ = tray_menu.append(&item_quit);

    let show_id = item_show.id().clone();
    let start_id = item_start.id().clone();
    let stop_id = item_stop.id().clone();
    let quit_id = item_quit.id().clone();

    let tray_icon_img = TrayIconImg::from_rgba(ICON_32_RGBA.to_vec(), 32, 32).ok();
    let mut tray_builder = TrayIconBuilder::new()
        .with_menu(Box::new(tray_menu))
        .with_tooltip("LLM Deck - Local LLM Control Panel");
    if let Some(ic) = tray_icon_img {
        tray_builder = tray_builder.with_icon(ic);
    }
    let _tray_icon = tray_builder.build().ok();

    let click_proxy = proxy.clone();
    TrayIconEvent::set_event_handler(Some(move |ev: TrayIconEvent| {
        if let TrayIconEvent::Click {
            button: MouseButton::Left,
            button_state: MouseButtonState::Up,
            ..
        } = ev
        {
            let _ = click_proxy.send_event(UserEvent::ShowWindow);
        }
    }));

    let menu_proxy = proxy.clone();
    let menu_state = Arc::clone(&state);
    MenuEvent::set_event_handler(Some(move |ev: MenuEvent| {
        if ev.id == show_id {
            let _ = menu_proxy.send_event(UserEvent::ToggleWindow);
        } else if ev.id == start_id {
            let st = Arc::clone(&menu_state);
            std::thread::spawn(move || {
                let _ = start_preset(&st, "basalt", true);
            });
        } else if ev.id == stop_id {
            let st = Arc::clone(&menu_state);
            std::thread::spawn(move || {
                let _ = stop_all_servers(&st);
            });
        } else if ev.id == quit_id {
            let _ = menu_proxy.send_event(UserEvent::Quit);
        }
    }));

    let initial_logical = window.inner_size().to_logical::<f64>(window.scale_factor());

    let main_webview = WebViewBuilder::new()
        .with_url(format!("http://127.0.0.1:{port}/"))
        .with_background_color((15, 17, 23, 255))
        .with_bounds(Rect {
            position: LogicalPosition::new(0.0, 0.0).into(),
            size: LogicalSize::new(initial_logical.width, initial_logical.height).into(),
        })
        .build_as_child(&window)
        .expect("create main webview");

    let mut basalt_top: f64 = 96.0;
    let mut basalt_visible = false;
    let mut basalt_loaded_url: Option<String> = None;
    let mut window_visible = true;

    let basalt_webview = WebViewBuilder::new()
        .with_url("about:blank")
        .with_background_color((15, 17, 23, 255))
        .with_visible(false)
        .with_bounds(Rect {
            position: LogicalPosition::new(0.0, basalt_top).into(),
            size: LogicalSize::new(
                initial_logical.width,
                (initial_logical.height - basalt_top).max(0.0),
            )
            .into(),
        })
        .build_as_child(&window)
        .expect("create basalt webview");

    let update_bounds = |w: &tao::window::Window,
                         main_wv: &wry::WebView,
                         basalt_wv: &wry::WebView,
                         top: f64| {
        let size = w.inner_size().to_logical::<f64>(w.scale_factor());
        let _ = main_wv.set_bounds(Rect {
            position: LogicalPosition::new(0.0, 0.0).into(),
            size: LogicalSize::new(size.width, size.height).into(),
        });
        let _ = basalt_wv.set_bounds(Rect {
            position: LogicalPosition::new(0.0, top).into(),
            size: LogicalSize::new(size.width, (size.height - top).max(0.0)).into(),
        });
    };

    let close_state = Arc::clone(&state);

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;

        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                let close_to_tray = close_state.lock().unwrap().settings.close_to_tray;
                if close_to_tray {
                    window.set_visible(false);
                    window_visible = false;
                } else {
                    let _ = manager::stop_all_servers(&close_state);
                    let _ = std::fs::remove_file(instance_port_path());
                    std::process::exit(0);
                }
            }
            Event::WindowEvent {
                event: WindowEvent::Resized(_),
                ..
            } => {
                update_bounds(&window, &main_webview, &basalt_webview, basalt_top);
            }
            Event::WindowEvent {
                event: WindowEvent::ScaleFactorChanged { .. },
                ..
            } => {
                update_bounds(&window, &main_webview, &basalt_webview, basalt_top);
            }
            Event::UserEvent(UserEvent::ShowWindow) => {
                window.set_visible(true);
                window.set_minimized(false);
                // Brief always-on-top toggle bypasses Windows foreground lock when restoring from tray
                window.set_always_on_top(true);
                window.set_focus();
                window.set_always_on_top(false);
                window_visible = true;
                update_bounds(&window, &main_webview, &basalt_webview, basalt_top);
            }
            Event::UserEvent(UserEvent::ToggleWindow) => {
                window_visible = !window_visible;
                window.set_visible(window_visible);
                if window_visible {
                    window.set_minimized(false);
                    window.set_focus();
                    update_bounds(&window, &main_webview, &basalt_webview, basalt_top);
                }
            }
            Event::UserEvent(UserEvent::Quit) => {
                let _ = manager::stop_all_servers(&close_state);
                let _ = std::fs::remove_file(instance_port_path());
                std::process::exit(0);
            }
            Event::UserEvent(UserEvent::BasaltView {
                visible,
                url,
                reload,
                top_px,
            }) => {
                basalt_top = top_px.max(48.0);
                if let Some(target_url) = url {
                    if reload || basalt_loaded_url.as_deref() != Some(target_url.as_str()) {
                        let _ = basalt_webview.load_url(&target_url);
                        basalt_loaded_url = Some(target_url);
                    }
                } else if reload && basalt_loaded_url.is_some() {
                    let _ = basalt_webview.reload();
                }
                if basalt_visible != visible {
                    let _ = basalt_webview.set_visible(visible);
                    basalt_visible = visible;
                }
                update_bounds(&window, &main_webview, &basalt_webview, basalt_top);
            }
            Event::UserEvent(UserEvent::OpenExternal(url)) => {
                if url.starts_with("http://") || url.starts_with("https://") {
                    let _ = Command::new("cmd")
                        .args(["/C", "start", "", &url])
                        .creation_flags(CREATE_NO_WINDOW)
                        .spawn();
                }
            }
            _ => {}
        }
    });
}
