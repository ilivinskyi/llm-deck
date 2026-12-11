use crate::hf::fetch_popular_models;
use crate::installer::{start_download_hf_repo, start_download_model, start_install_backend};
use crate::manager::{
    AppState, build_diagnostics, delete_preset_model, import_local_model, launch_opencode,
    read_basalt_config, read_logs, rescan_hardware, reset_stats, save_basalt_config, start_preset,
    stop_all_servers, test_running_inference, update_settings,
};
use crate::recommend::build_advice;
use crate::settings::AppSettings;
use crate::telemetry::{
    check_latest_updates, pick_folder_dialog, pick_model_file_dialog, query_disk_free_gb,
    read_api_key,
};
use serde::Deserialize;
use serde_json::json;
use std::sync::{Arc, Mutex};
use tao::event_loop::EventLoopProxy;
use tiny_http::{Header, Method, Request, Response, Server};

const INDEX_HTML: &str = include_str!("../ui/index.html");

#[derive(Debug, Clone)]
pub enum UserEvent {
    BasaltView {
        visible: bool,
        url: Option<String>,
        reload: bool,
        top_px: f64,
    },
    OpenExternal(String),
    ShowWindow,
    ToggleWindow,
    Quit,
}

#[derive(Deserialize)]
struct StartReq {
    preset: String,
    #[serde(default)]
    lan: bool,
}

#[derive(Deserialize)]
struct OpenCodeReq {
    preset: String,
}

#[derive(Deserialize)]
struct BasaltViewReq {
    visible: bool,
    url: Option<String>,
    #[serde(default)]
    reload: bool,
    #[serde(default = "default_top")]
    top_px: f64,
}

fn default_top() -> f64 {
    96.0
}

#[derive(Deserialize)]
struct ExternalReq {
    url: String,
}

#[derive(Deserialize)]
struct BasaltConfigSaveReq {
    #[serde(default)]
    file: Option<String>,
    content: String,
}

#[derive(Deserialize)]
struct DeleteModelReq {
    preset_id: String,
}

#[derive(Deserialize)]
struct ImportModelReq {
    #[serde(default)]
    path: Option<String>,
}

#[derive(Deserialize)]
struct InstallBackendReq {
    backend: String,
}

#[derive(Deserialize)]
struct DownloadModelReq {
    model_id: String,
}

#[derive(Deserialize)]
struct DownloadHfReq {
    repo_id: String,
}

#[derive(Deserialize)]
struct BrowseFolderReq {
    initial: Option<String>,
}

pub fn start_http_server(state: Arc<Mutex<AppState>>, proxy: EventLoopProxy<UserEvent>) -> u16 {
    let server = Server::http("127.0.0.1:0").expect("bind loopback HTTP server");
    let port = server.server_addr().to_ip().expect("IP addr").port();

    std::thread::spawn(move || {
        for req in server.incoming_requests() {
            let state = Arc::clone(&state);
            let proxy = proxy.clone();
            std::thread::spawn(move || handle_request(req, state, proxy));
        }
    });

    port
}

fn handle_request(mut req: Request, state: Arc<Mutex<AppState>>, proxy: EventLoopProxy<UserEvent>) {
    let url = req.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((&url, ""));

    match (req.method(), path) {
        (&Method::Get, "/") | (&Method::Get, "/index.html") => {
            let resp = Response::from_string(INDEX_HTML)
                .with_header(header("Content-Type", "text/html; charset=utf-8"))
                .with_header(header("Cache-Control", "no-store"));
            let _ = req.respond(resp);
        }
        (&Method::Get, "/api/state") => {
            let snap = state.lock().unwrap().snapshot();
            respond_json(req, 200, &snap);
        }
        (&Method::Get, "/api/stats") => {
            let snap = state.lock().unwrap().stats_snapshot();
            respond_json(req, 200, &snap);
        }
        (&Method::Get, "/api/key") => {
            let root = state.lock().unwrap().root.clone();
            let key = read_api_key(&root);
            respond_json(
                req,
                200,
                &json!({
                    "key": key,
                    "path": root.join("api-keys.txt").display().to_string(),
                }),
            );
        }
        (&Method::Get, "/api/logs") => {
            let root = state.lock().unwrap().root.clone();
            let file = query_param(query, "file");
            let lines = query_param(query, "lines")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(300)
                .clamp(20, 2000);
            let logs = read_logs(&root, file.as_deref(), lines);
            respond_json(req, 200, &logs);
        }
        (&Method::Post, "/api/start") => {
            let body = read_body(&mut req);
            match serde_json::from_str::<StartReq>(&body) {
                Ok(parsed) => match start_preset(&state, &parsed.preset, parsed.lan) {
                    Ok(()) => respond_json(req, 200, &json!({ "ok": true })),
                    Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e })),
                },
                Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e.to_string() })),
            }
        }
        (&Method::Post, "/api/stop") => match stop_all_servers(&state) {
            Ok(()) => respond_json(req, 200, &json!({ "ok": true })),
            Err(e) => respond_json(req, 500, &json!({ "ok": false, "error": e })),
        },
        (&Method::Post, "/api/open-opencode") => {
            let body = read_body(&mut req);
            let root = state.lock().unwrap().root.clone();
            match serde_json::from_str::<OpenCodeReq>(&body) {
                Ok(parsed) => match launch_opencode(&root, &parsed.preset) {
                    Ok(()) => respond_json(req, 200, &json!({ "ok": true })),
                    Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e })),
                },
                Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e.to_string() })),
            }
        }
        (&Method::Post, "/api/basalt-view") => {
            let body = read_body(&mut req);
            match serde_json::from_str::<BasaltViewReq>(&body) {
                Ok(parsed) => {
                    let _ = proxy.send_event(UserEvent::BasaltView {
                        visible: parsed.visible,
                        url: parsed.url,
                        reload: parsed.reload,
                        top_px: parsed.top_px,
                    });
                    respond_json(req, 200, &json!({ "ok": true }));
                }
                Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e.to_string() })),
            }
        }
        (&Method::Post, "/api/open-external") => {
            let body = read_body(&mut req);
            if let Ok(parsed) = serde_json::from_str::<ExternalReq>(&body) {
                let _ = proxy.send_event(UserEvent::OpenExternal(parsed.url));
            }
            respond_json(req, 200, &json!({ "ok": true }));
        }
        (&Method::Post, "/api/ping") => match test_running_inference(&state) {
            Ok(res) => respond_json(req, 200, &json!({ "ok": true, "result": res })),
            Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e })),
        },
        (&Method::Get, "/api/settings") => {
            let cfg = state.lock().unwrap().settings.clone();
            respond_json(req, 200, &cfg);
        }
        (&Method::Post, "/api/settings") => {
            let body = read_body(&mut req);
            match serde_json::from_str::<AppSettings>(&body) {
                Ok(mut parsed) => {
                    parsed.root_configured = true;
                    match update_settings(&state, parsed) {
                        Ok(saved) => respond_json(req, 200, &json!({ "ok": true, "settings": saved })),
                        Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e })),
                    }
                }
                Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e.to_string() })),
            }
        }
        (&Method::Post, "/api/browse-folder") => {
            let body = read_body(&mut req);
            let initial = serde_json::from_str::<BrowseFolderReq>(&body)
                .ok()
                .and_then(|r| r.initial)
                .unwrap_or_else(|| state.lock().unwrap().root.display().to_string());
            match pick_folder_dialog(&initial) {
                Some(path) => {
                    let free_gb = query_disk_free_gb(std::path::Path::new(&path));
                    respond_json(req, 200, &json!({ "ok": true, "path": path, "free_gb": free_gb }))
                }
                None => respond_json(req, 200, &json!({ "ok": false, "cancelled": true })),
            }
        }
        (&Method::Get, "/api/disk-free") => {
            let path = query_param(query, "path")
                .unwrap_or_else(|| state.lock().unwrap().root.display().to_string());
            let free_gb = query_disk_free_gb(std::path::Path::new(&path));
            respond_json(req, 200, &json!({ "ok": true, "path": path, "free_gb": free_gb }))
        }
        (&Method::Get, "/api/basalt-config") => {
            let root = state.lock().unwrap().root.clone();
            let file = query_param(query, "file");
            match read_basalt_config(&root, file.as_deref()) {
                Ok((path, content, fname)) => {
                    respond_json(req, 200, &json!({ "ok": true, "path": path, "file": fname, "content": content }))
                }
                Err(e) => respond_json(req, 404, &json!({ "ok": false, "error": e })),
            }
        }
        (&Method::Post, "/api/basalt-config") => {
            let body = read_body(&mut req);
            let root = state.lock().unwrap().root.clone();
            match serde_json::from_str::<BasaltConfigSaveReq>(&body) {
                Ok(parsed) => match save_basalt_config(&root, parsed.file.as_deref(), &parsed.content) {
                    Ok(path) => respond_json(req, 200, &json!({ "ok": true, "path": path })),
                    Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e })),
                },
                Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e.to_string() })),
            }
        }
        (&Method::Post, "/api/models/import") => {
            let body = read_body(&mut req);
            let req_path = serde_json::from_str::<ImportModelReq>(&body)
                .ok()
                .and_then(|r| r.path)
                .filter(|p| !p.trim().is_empty());
            let chosen = match req_path {
                Some(p) => Some(p),
                None => {
                    let init = state.lock().unwrap().root.join("models").display().to_string();
                    pick_model_file_dialog(&init)
                }
            };
            match chosen {
                Some(p) => match import_local_model(&state, std::path::Path::new(&p)) {
                    Ok(msg) => respond_json(req, 200, &json!({ "ok": true, "message": msg })),
                    Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e })),
                },
                None => respond_json(req, 200, &json!({ "ok": false, "cancelled": true })),
            }
        }
        (&Method::Post, "/api/models/delete") => {
            let body = read_body(&mut req);
            match serde_json::from_str::<DeleteModelReq>(&body) {
                Ok(parsed) => match delete_preset_model(&state, &parsed.preset_id) {
                    Ok(msg) => respond_json(req, 200, &json!({ "ok": true, "message": msg })),
                    Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e })),
                },
                Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e.to_string() })),
            }
        }
        (&Method::Post, "/api/open-models-folder") => {
            let dir = state.lock().unwrap().root.join("models");
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::process::Command::new("explorer.exe").arg(&dir).spawn();
            respond_json(req, 200, &json!({ "ok": true, "path": dir.display().to_string() }));
        }
        (&Method::Get, "/api/diagnostics") => {
            let text = build_diagnostics(&state);
            respond_json(req, 200, &json!({ "ok": true, "text": text }));
        }
        (&Method::Get, "/api/check-updates") => {
            let hw = state.lock().unwrap().hardware.clone();
            let items = check_latest_updates(&hw);
            respond_json(req, 200, &json!({ "ok": true, "items": items }));
        }
        (&Method::Post, "/api/stats/reset") => {
            reset_stats(&state);
            respond_json(req, 200, &json!({ "ok": true }));
        }
        (&Method::Post, "/api/show") => {
            let _ = proxy.send_event(UserEvent::ShowWindow);
            respond_json(req, 200, &json!({ "ok": true }));
        }
        (&Method::Get, "/api/wizard") => {
            let snap = state.lock().unwrap().wizard_snapshot();
            respond_json(req, 200, &snap);
        }
        (&Method::Post, "/api/wizard/rescan") => {
            let snap = rescan_hardware(&state);
            respond_json(req, 200, &snap);
        }
        (&Method::Get, "/api/wizard/job") => {
            let job = state.lock().unwrap().job.snapshot();
            respond_json(req, 200, &job);
        }
        (&Method::Post, "/api/wizard/cancel-job") => {
            state.lock().unwrap().job.request_cancel();
            respond_json(req, 200, &json!({ "ok": true }));
        }
        (&Method::Post, "/api/wizard/install-backend") => {
            let body = read_body(&mut req);
            match serde_json::from_str::<InstallBackendReq>(&body) {
                Ok(parsed) => {
                    let (root, hw, tracker) = {
                        let s = state.lock().unwrap();
                        (s.root.clone(), s.hardware.clone(), Arc::clone(&s.job))
                    };
                    match start_install_backend(&parsed.backend, root, hw, tracker) {
                        Ok(()) => respond_json(req, 200, &json!({ "ok": true })),
                        Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e })),
                    }
                }
                Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e.to_string() })),
            }
        }
        (&Method::Post, "/api/wizard/download-model") => {
            let body = read_body(&mut req);
            match serde_json::from_str::<DownloadModelReq>(&body) {
                Ok(parsed) => {
                    let (root, hw, tracker) = {
                        let s = state.lock().unwrap();
                        (s.root.clone(), s.hardware.clone(), Arc::clone(&s.job))
                    };
                    let advice = build_advice(&hw, &root);
                    let model = advice.models.into_iter().find(|m| m.id == parsed.model_id);
                    match model {
                        Some(m) => match start_download_model(m, root, tracker) {
                            Ok(()) => respond_json(req, 200, &json!({ "ok": true })),
                            Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e })),
                        },
                        None => respond_json(
                            req,
                            404,
                            &json!({ "ok": false, "error": format!("Model '{}' not in catalog for this hardware", parsed.model_id) }),
                        ),
                    }
                }
                Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e.to_string() })),
            }
        }
        (&Method::Get, "/api/wizard/hf-popular") => {
            let source = query_param(query, "source").unwrap_or_else(|| "unsloth".to_string());
            let hw = state.lock().unwrap().hardware.clone();
            match fetch_popular_models(&hw, &source) {
                Ok(models) => respond_json(req, 200, &json!({ "ok": true, "source": source, "models": models })),
                Err(e) => respond_json(req, 502, &json!({ "ok": false, "error": e })),
            }
        }
        (&Method::Post, "/api/wizard/download-hf") => {
            let body = read_body(&mut req);
            match serde_json::from_str::<DownloadHfReq>(&body) {
                Ok(parsed) => {
                    let (root, hw, tracker) = {
                        let s = state.lock().unwrap();
                        (s.root.clone(), s.hardware.clone(), Arc::clone(&s.job))
                    };
                    match start_download_hf_repo(parsed.repo_id, root, hw, tracker) {
                        Ok(()) => respond_json(req, 200, &json!({ "ok": true })),
                        Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e })),
                    }
                }
                Err(e) => respond_json(req, 400, &json!({ "ok": false, "error": e.to_string() })),
            }
        }
        (&Method::Post, "/api/quit") => {
            let _ = proxy.send_event(UserEvent::Quit);
            respond_json(req, 200, &json!({ "ok": true }));
        }
        _ => {
            let _ = req.respond(Response::from_string("Not found").with_status_code(404));
        }
    }
}

fn read_body(req: &mut Request) -> String {
    let mut body = String::new();
    let _ = req.as_reader().read_to_string(&mut body);
    body
}

fn respond_json<T: serde::Serialize>(req: Request, status: u16, value: &T) {
    let payload = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    let resp = Response::from_string(payload)
        .with_status_code(status)
        .with_header(header("Content-Type", "application/json; charset=utf-8"))
        .with_header(header("Cache-Control", "no-store"));
    let _ = req.respond(resp);
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).unwrap()
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=')?;
        if k == key {
            return Some(url_decode(v));
        }
    }
    None
}

pub(crate) fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_decode_handles_percent_and_plus() {
        assert_eq!(url_decode("basalt.log.out"), "basalt.log.out");
        assert_eq!(url_decode("my+log%20file%2F1"), "my log file/1");
    }
}
