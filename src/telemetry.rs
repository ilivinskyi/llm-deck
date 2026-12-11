use crate::hardware::HardwareProfile;
use crate::presets::{Engine, PRESETS, Preset, load_custom_presets};
use crate::recommend::{BASALT_ADA_VERSION, BASALT_VERSION, LLAMA_BUILD};
use serde::Serialize;
use serde_json::Value;
use std::net::{SocketAddr, TcpStream, UdpSocket};
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::Command;
use std::time::Duration;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Default, Serialize)]
pub struct GpuInfo {
    pub name: String,
    pub vram_used_mib: u64,
    pub vram_total_mib: u64,
    pub util_pct: u32,
    pub temp_c: u32,
    pub power_w: f32,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct MemoryInfo {
    pub ram_total_gb: f64,
    pub ram_used_gb: f64,
    pub ram_free_gb: f64,
    pub commit_limit_gb: f64,
    pub commit_used_gb: f64,
    pub commit_free_gb: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LiveMetrics {
    pub decode_tps: Option<f64>,
    pub prefill_tps: Option<f64>,
    pub requests_total: Option<u64>,
    pub tokens_generated: Option<u64>,
    pub tokens_prompt: Option<u64>,
    pub expert_hit_pct: Option<f64>,
    pub active_slots: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PingResult {
    pub latency_ms: u64,
    pub reply: String,
    pub decode_tps: Option<f64>,
    pub prefill_tps: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunningServer {
    pub preset_id: String,
    pub name: String,
    pub engine: Engine,
    pub port: u16,
    pub max_context: Option<u64>,
    pub lan: bool,
    pub loaded: bool,
    pub loading: bool,
}

pub fn query_gpu() -> Option<GpuInfo> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout);
    let first = line.lines().next()?;
    let parts: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
    if parts.len() < 6 {
        return None;
    }
    Some(GpuInfo {
        name: parts[0].to_string(),
        vram_used_mib: parts[1].parse().unwrap_or(0),
        vram_total_mib: parts[2].parse().unwrap_or(0),
        util_pct: parts[3].parse().unwrap_or(0),
        temp_c: parts[4].parse().unwrap_or(0),
        power_w: parts[5].parse().unwrap_or(0.0),
    })
}

pub fn query_disk_free_gb(path: &Path) -> Option<f64> {
    // Walk up to the nearest existing ancestor (or drive root) so non-existent install folders work too.
    let mut cur = path.to_path_buf();
    while !cur.exists() {
        if !cur.pop() {
            break;
        }
    }
    let query_path = if cur.as_os_str().is_empty() {
        path.to_path_buf()
    } else {
        cur
    };
    let mut wide: Vec<u16> = query_path
        .as_os_str()
        .to_string_lossy()
        .encode_utf16()
        .collect();
    wide.push(0);
    let mut free_avail: u64 = 0;
    let mut total_bytes: u64 = 0;
    let mut total_free: u64 = 0;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_avail,
            &mut total_bytes,
            &mut total_free,
        )
    };
    if ok == 0 {
        return None;
    }
    Some(((free_avail as f64 / (1024.0 * 1024.0 * 1024.0)) * 10.0).round() / 10.0)
}

pub fn pick_folder_dialog(initial: &str) -> Option<String> {
    let safe_init = initial.replace('\'', "''");
    let script = format!(
        "Add-Type -AssemblyName System.Windows.Forms; \
         $d = New-Object System.Windows.Forms.FolderBrowserDialog; \
         $d.Description = 'Choose folder for LLM Deck engines and models'; \
         $d.ShowNewFolderButton = $true; \
         if (Test-Path '{safe_init}') {{ $d.SelectedPath = '{safe_init}' }}; \
         if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $d.SelectedPath }}"
    );
    let out = Command::new("powershell.exe")
        .args(["-NoProfile", "-STA", "-Command", &script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if chosen.is_empty() { None } else { Some(chosen) }
}

pub fn pick_model_file_dialog(initial: &str) -> Option<String> {
    let safe_init = initial.replace('\'', "''");
    let script = format!(
        "Add-Type -AssemblyName System.Windows.Forms; \
         $d = New-Object System.Windows.Forms.OpenFileDialog; \
         $d.Title = 'Select a pre-downloaded .gguf or .basalt model file'; \
         $d.Filter = 'Local LLM Models (*.gguf;*.basalt)|*.gguf;*.basalt|All files (*.*)|*.*'; \
         if (Test-Path '{safe_init}') {{ $d.InitialDirectory = '{safe_init}' }}; \
         if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $d.FileName }}"
    );
    let out = Command::new("powershell.exe")
        .args(["-NoProfile", "-STA", "-Command", &script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if chosen.is_empty() { None } else { Some(chosen) }
}

pub fn is_port_in_use(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok()
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateItem {
    pub name: String,
    pub current: String,
    pub latest: Option<String>,
    pub update_available: bool,
    pub url: String,
}

fn fetch_github_latest_tag(repo: &str) -> Option<String> {
    let url = format!("https://api.github.com/repos/{repo}/releases/latest");
    let out = Command::new("curl.exe")
        .args(["-sS", "-L", "--max-time", "8", "-H", "User-Agent: llm-deck", &url])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let v: Value = serde_json::from_slice(&out.stdout).ok()?;
    v.get("tag_name").and_then(|t| t.as_str()).map(|s| s.to_string())
}

pub fn check_latest_updates(hw: &HardwareProfile) -> Vec<UpdateItem> {
    let app_cur = format!("v{}", env!("CARGO_PKG_VERSION"));
    let app_latest = fetch_github_latest_tag("ilivinskyi/llm-deck");
    let (basalt_name, basalt_repo, basalt_cur) = if hw.is_ada {
        ("Basalt-Ada", "KurrynDev13/Basalt-Ada", BASALT_ADA_VERSION)
    } else {
        ("Basalt", "jesdga95/basalt", BASALT_VERSION)
    };
    let basalt_latest = fetch_github_latest_tag(basalt_repo);
    let llama_latest = fetch_github_latest_tag("ggml-org/llama.cpp");

    vec![
        UpdateItem {
            name: "LLM Deck".to_string(),
            update_available: app_latest.as_deref().is_some_and(|l| l != app_cur),
            current: app_cur,
            latest: app_latest,
            url: "https://github.com/ilivinskyi/llm-deck/releases".to_string(),
        },
        UpdateItem {
            name: basalt_name.to_string(),
            update_available: basalt_latest.as_deref().is_some_and(|l| l != basalt_cur),
            current: basalt_cur.to_string(),
            latest: basalt_latest,
            url: format!("https://github.com/{basalt_repo}/releases"),
        },
        UpdateItem {
            name: "llama.cpp".to_string(),
            update_available: llama_latest.as_deref().is_some_and(|l| l != LLAMA_BUILD),
            current: LLAMA_BUILD.to_string(),
            latest: llama_latest,
            url: "https://github.com/ggml-org/llama.cpp/releases".to_string(),
        },
    ]
}

pub fn query_memory() -> MemoryInfo {
    let mut st: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    st.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
    if ok == 0 {
        return MemoryInfo::default();
    }
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let ram_total = st.ullTotalPhys as f64 / GIB;
    let ram_free = st.ullAvailPhys as f64 / GIB;
    let commit_limit = st.ullTotalPageFile as f64 / GIB;
    let commit_free = st.ullAvailPageFile as f64 / GIB;
    MemoryInfo {
        ram_total_gb: round1(ram_total),
        ram_used_gb: round1((ram_total - ram_free).max(0.0)),
        ram_free_gb: round1(ram_free),
        commit_limit_gb: round1(commit_limit),
        commit_used_gb: round1((commit_limit - commit_free).max(0.0)),
        commit_free_gb: round1(commit_free),
    }
}

pub fn detect_lan_ip() -> Option<String> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("1.1.1.1:80").ok()?;
    let ip = sock.local_addr().ok()?.ip();
    if ip.is_loopback() {
        None
    } else {
        Some(ip.to_string())
    }
}

pub fn read_api_key(root: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(root.join("api-keys.txt")).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn http_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_millis(450)))
        .http_status_as_error(false)
        .build()
        .into()
}

pub fn detect_running_server(root: &Path) -> Option<RunningServer> {
    let agent = http_agent();
    let mut checked_ports = Vec::new();
    for p in PRESETS {
        if checked_ports.contains(&p.port) {
            continue;
        }
        checked_ports.push(p.port);
        let url = format!("http://127.0.0.1:{}/health", p.port);
        let Ok(mut resp) = agent.get(&url).call() else {
            continue;
        };
        let status = resp.status().as_u16();
        if status != 200 && status != 503 {
            continue;
        }
        let body = resp.body_mut().read_to_string().unwrap_or_default();
        let json: Value = serde_json::from_str(&body).unwrap_or(Value::Null);

        if p.engine == Engine::Basalt {
            let loaded = json.get("loaded").and_then(|v| v.as_bool()).unwrap_or(false);
            let loading = json.get("loading").and_then(|v| v.as_bool()).unwrap_or(false);
            let max_ctx = json.get("max_context").and_then(|v| v.as_u64());
            let lan = json.get("api_key").and_then(|v| v.as_bool()).unwrap_or(false);
            let cmdline = basalt_cmdline();
            let model_str = json
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            let (preset_id, name) = if model_str.contains("mxfp8")
                || cmdline.contains("basalt_config.mxfp8.json")
            {
                ("basalt-mxfp8", "Qwen4-35B-A3B MXFP8")
            } else if model_str.contains("ada") || cmdline.contains("basalt_config.ada.json") {
                ("basalt-ada-q5", "Qwen4-35B-A3B UD-Q5_K_XL (Ada)")
            } else if max_ctx.unwrap_or(0) >= 524_288 {
                ("basalt-512k", p.name)
            } else {
                ("basalt", p.name)
            };
            return Some(RunningServer {
                preset_id: preset_id.to_string(),
                name: name.to_string(),
                engine: Engine::Basalt,
                port: p.port,
                max_context: max_ctx,
                lan,
                loaded,
                loading,
            });
        } else {
            let ok = json.get("status").and_then(|v| v.as_str()) == Some("ok");
            let loading = json.get("status").and_then(|v| v.as_str()) == Some("loading model")
                || status == 503;
            if !ok && !loading {
                continue;
            }
            // In LAN mode, llama-server requires an API key on /v1/models and returns 401 without one.
            let lan = agent
                .get(&format!("http://127.0.0.1:{}/v1/models", p.port))
                .call()
                .map(|r| r.status().as_u16() == 401)
                .unwrap_or(false);
            let preset_id = resolve_llama_preset(p);
            return Some(RunningServer {
                preset_id,
                name: p.name.to_string(),
                engine: Engine::Llama,
                port: p.port,
                max_context: None,
                lan,
                loaded: ok,
                loading,
            });
        }
    }
    // Check custom HF presets on port 8090 (or any custom port not already checked).
    for cp in load_custom_presets(root) {
        if checked_ports.contains(&cp.port) {
            continue;
        }
        checked_ports.push(cp.port);
        let url = format!("http://127.0.0.1:{}/health", cp.port);
        let Ok(mut resp) = agent.get(&url).call() else {
            continue;
        };
        let status = resp.status().as_u16();
        if status != 200 && status != 503 {
            continue;
        }
        let body = resp.body_mut().read_to_string().unwrap_or_default();
        let json: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
        let ok = json.get("status").and_then(|v| v.as_str()) == Some("ok");
        let loading =
            json.get("status").and_then(|v| v.as_str()) == Some("loading model") || status == 503;
        if !ok && !loading {
            continue;
        }
        let lan = agent
            .get(&format!("http://127.0.0.1:{}/v1/models", cp.port))
            .call()
            .map(|r| r.status().as_u16() == 401)
            .unwrap_or(false);
        return Some(RunningServer {
            preset_id: cp.id,
            name: cp.name,
            engine: Engine::Llama,
            port: cp.port,
            max_context: Some(cp.llama_tune.as_ref().map(|t| t.ctx as u64).unwrap_or(65_536)),
            lan,
            loaded: ok,
            loading,
        });
    }
    None
}

fn resolve_llama_preset(p: &Preset) -> String {
    p.id.to_string()
}

fn basalt_cmdline() -> String {
    let out = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Process -Filter \"Name='basalt.exe'\" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty CommandLine) -join ' '",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let Ok(out) = out else {
        return String::new();
    };
    String::from_utf8_lossy(&out.stdout).to_ascii_lowercase()
}

pub fn any_server_process_alive() -> bool {
    let out = Command::new("tasklist")
        .args(["/NH", "/FO", "CSV"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let Ok(out) = out else {
        return false;
    };
    let text = String::from_utf8_lossy(&out.stdout).to_lowercase();
    text.contains("\"basalt.exe\"") || text.contains("\"llama-server.exe\"")
}

pub fn query_live_metrics(server: &RunningServer, api_key: Option<&str>) -> LiveMetrics {
    let agent = http_agent();
    let url = format!("http://127.0.0.1:{}/metrics", server.port);
    let mut req = agent.get(&url);
    if let Some(key) = api_key {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }
    let Ok(mut resp) = req.call() else {
        return LiveMetrics::default();
    };
    if resp.status().as_u16() != 200 {
        return LiveMetrics::default();
    }
    let body = resp.body_mut().read_to_string().unwrap_or_default();
    match server.engine {
        Engine::Basalt => parse_basalt_metrics(&body),
        Engine::Llama => parse_llama_prometheus(&body),
    }
}

pub fn ping_inference(server: &RunningServer, api_key: Option<&str>) -> Result<PingResult, String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .build()
        .into();
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", server.port);
    let payload = serde_json::json!({
        "messages": [{"role": "user", "content": "Reply with just the single word: ok"}],
        "max_tokens": 64,
        "temperature": 0.1
    });
    let mut req = agent.post(&url).header("Content-Type", "application/json");
    if let Some(key) = api_key {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }
    let started = std::time::Instant::now();
    let mut resp = req
        .send(payload.to_string())
        .map_err(|e| format!("request failed: {e}"))?;
    let latency_ms = started.elapsed().as_millis() as u64;
    let status = resp.status().as_u16();
    let body = resp.body_mut().read_to_string().unwrap_or_default();
    if status != 200 {
        return Err(format!("HTTP {status}: {}", body.chars().take(180).collect::<String>()));
    }
    let v: Value = serde_json::from_str(&body).map_err(|e| format!("invalid JSON: {e}"))?;
    let reply = v
        .pointer("/choices/0/message/content")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .trim()
        .chars()
        .take(80)
        .collect::<String>();
    let decode_tps = v
        .pointer("/timings/predicted_per_second")
        .and_then(|x| x.as_f64())
        .map(round1);
    let prefill_tps = v
        .pointer("/timings/prompt_per_second")
        .and_then(|x| x.as_f64())
        .map(round1);
    Ok(PingResult {
        latency_ms,
        reply: if reply.is_empty() { "(empty)".to_string() } else { reply },
        decode_tps,
        prefill_tps,
    })
}

pub(crate) fn parse_basalt_metrics(body: &str) -> LiveMetrics {
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return LiveMetrics::default();
    };
    let mut m = LiveMetrics::default();
    // Basalt /metrics JSON has totals, live/last request figures, and slots.
    if let Some(t) = v.get("totals") {
        m.requests_total = t.get("requests").and_then(|x| x.as_u64());
        m.tokens_generated = t
            .get("completion_tokens")
            .or_else(|| t.get("tokens_generated"))
            .or_else(|| t.get("tg_tokens"))
            .and_then(|x| x.as_u64());
        m.tokens_prompt = t
            .get("prompt_tokens")
            .or_else(|| t.get("pp_tokens"))
            .and_then(|x| x.as_u64());
    }
    if let Some(live) = v.get("live") {
        m.decode_tps = live
            .get("decode_tps")
            .or_else(|| live.get("tg_tps"))
            .or_else(|| live.get("tps"))
            .and_then(|x| x.as_f64());
        m.prefill_tps = live
            .get("prefill_tps")
            .or_else(|| live.get("pp_tps"))
            .and_then(|x| x.as_f64());
    }
    if m.decode_tps.is_none() {
        m.decode_tps = v
            .get("last")
            .and_then(|l| l.get("tg_tps").or_else(|| l.get("decode_tps")))
            .and_then(|x| x.as_f64());
    }
    if m.prefill_tps.is_none() {
        m.prefill_tps = v
            .get("last")
            .and_then(|l| l.get("pp_tps").or_else(|| l.get("prefill_tps")))
            .and_then(|x| x.as_f64());
    }
    if let Some(slots) = v.get("slots").and_then(|s| s.as_array()) {
        let active = slots
            .iter()
            .filter(|s| s.get("busy").and_then(|b| b.as_bool()).unwrap_or(false))
            .count() as u64;
        m.active_slots = Some(active);
    }
    m
}

pub(crate) fn parse_llama_prometheus(body: &str) -> LiveMetrics {
    let mut m = LiveMetrics::default();
    for line in body.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val_str) = parts.next() else { continue };
        let Ok(val) = val_str.parse::<f64>() else {
            continue;
        };
        if key.starts_with("llamacpp:tokens_predicted_total") {
            m.tokens_generated = Some(val as u64);
        } else if key.starts_with("llamacpp:prompt_tokens_total") {
            m.tokens_prompt = Some(val as u64);
        } else if key.starts_with("llamacpp:predicted_tokens_seconds") {
            m.decode_tps = Some(round1(val));
        } else if key.starts_with("llamacpp:prompt_tokens_seconds") {
            m.prefill_tps = Some(round1(val));
        } else if key.starts_with("llamacpp:requests_processing") {
            m.active_slots = Some(val as u64);
        }
    }
    m
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_basalt_metrics_json() {
        let sample = r#"{
            "totals": { "requests": 14, "completion_tokens": 9820, "prompt_tokens": 120400 },
            "live": { "decode_tps": 284.5, "prefill_tps": 12900.0 },
            "slots": [ { "busy": true }, { "busy": false } ]
        }"#;
        let m = parse_basalt_metrics(sample);
        assert_eq!(m.requests_total, Some(14));
        assert_eq!(m.tokens_generated, Some(9820));
        assert_eq!(m.tokens_prompt, Some(120400));
        assert_eq!(m.decode_tps, Some(284.5));
        assert_eq!(m.prefill_tps, Some(12900.0));
        assert_eq!(m.active_slots, Some(1));
    }

    #[test]
    fn parses_basalt_last_fallback() {
        let sample = r#"{ "last": { "tg_tps": 73.6, "pp_tps": 13133.0 } }"#;
        let m = parse_basalt_metrics(sample);
        assert_eq!(m.decode_tps, Some(73.6));
        assert_eq!(m.prefill_tps, Some(13133.0));
    }

    #[test]
    fn parses_llama_prometheus_metrics() {
        let sample = "\
# HELP llamacpp:tokens_predicted_total Total predicted tokens
llamacpp:tokens_predicted_total 4321
llamacpp:prompt_tokens_total 55000
llamacpp:predicted_tokens_seconds 65.43
llamacpp:prompt_tokens_seconds 3410.89
llamacpp:requests_processing 1
";
        let m = parse_llama_prometheus(sample);
        assert_eq!(m.tokens_generated, Some(4321));
        assert_eq!(m.tokens_prompt, Some(55000));
        assert_eq!(m.decode_tps, Some(65.4));
        assert_eq!(m.prefill_tps, Some(3410.9));
        assert_eq!(m.active_slots, Some(1));
    }

    #[test]
    fn memory_query_reports_positive_totals() {
        let mem = query_memory();
        assert!(mem.ram_total_gb > 1.0);
        assert!(mem.commit_limit_gb >= mem.ram_total_gb - 1.0);
    }
}
