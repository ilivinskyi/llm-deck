use crate::gguf::{build_imported_preset, total_model_size_gb};
use crate::hardware::{HardwareProfile, detect_hardware};
use crate::installer::{JobSnapshot, JobTracker, build_harness_prompt, ensure_api_key};
use crate::presets::{
    CustomPreset, Engine, PRESETS, Preset, find_custom_preset, find_preset, load_custom_presets,
    remove_custom_preset, upsert_custom_preset,
};
use crate::recommend::{
    HardwareAdvice, LlamaTune, build_advice, generate_basalt_ada_config,
    generate_basalt_mxfp8_config,
};
use crate::settings::{AppSettings, load_settings, save_settings};
use crate::telemetry::{
    CREATE_NO_WINDOW, GpuInfo, LiveMetrics, MemoryInfo, PingResult, RunningServer,
    any_server_process_alive, detect_lan_ip, detect_running_server, is_port_in_use, ping_inference,
    query_disk_free_gb, query_gpu, query_live_metrics, query_memory, read_api_key,
};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct TelemetryPoint {
    pub ts: String,
    pub vram_gb: f64,
    pub ram_free_gb: f64,
    pub gpu_util: u32,
    pub decode_tps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub preset_id: String,
    pub name: String,
    pub engine: String,
    pub lan: bool,
    pub started_at: DateTime<Utc>,
    pub ended_at: Option<DateTime<Utc>>,
    pub duration_sec: u64,
    pub peak_vram_mib: u64,
    pub peak_decode_tps: f64,
    pub requests: u64,
    pub tokens_generated: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelTotal {
    pub sessions: u64,
    pub total_sec: u64,
    pub peak_vram_mib: u64,
    pub total_tokens: u64,
    pub total_requests: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PersistentStats {
    pub history: Vec<SessionRecord>,
    pub totals: HashMap<String, ModelTotal>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LogFileInfo {
    pub name: String,
    pub size_bytes: u64,
    pub modified: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LogsResponse {
    pub files: Vec<LogFileInfo>,
    pub selected: Option<String>,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PresetStatus {
    pub id: String,
    pub name: String,
    pub ctx: String,
    pub port: u16,
    pub engine: Engine,
    pub supports_lan: bool,
    pub opencode_model: String,
    pub note: String,
    pub installed: bool,
    pub backend_installed: bool,
    pub size_gb: Option<f64>,
    pub is_custom: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct WizardSnapshot {
    pub root: String,
    pub root_free_gb: Option<f64>,
    pub root_needs_choice: bool,
    pub needs_setup: bool,
    pub hardware: HardwareProfile,
    pub advice: HardwareAdvice,
    pub job: JobSnapshot,
    pub harness_prompt: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AppSnapshot {
    pub root: String,
    pub lan_ip: Option<String>,
    pub has_api_key: bool,
    pub needs_setup: bool,
    pub gpu: Option<GpuInfo>,
    pub memory: MemoryInfo,
    pub running: Option<RunningServer>,
    pub metrics: LiveMetrics,
    pub process_alive: bool,
    pub starting_preset: Option<String>,
    pub starting_lan: bool,
    pub last_error: Option<String>,
    pub settings: AppSettings,
    pub job_active: bool,
    pub presets: Vec<PresetStatus>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatsSnapshot {
    pub series: Vec<TelemetryPoint>,
    pub active_session: Option<SessionRecord>,
    pub history: Vec<SessionRecord>,
    pub totals: HashMap<String, ModelTotal>,
}

pub struct AppState {
    pub settings: AppSettings,
    pub root: PathBuf,
    pub hardware: HardwareProfile,
    pub job: Arc<JobTracker>,
    pub lan_ip: Option<String>,
    pub gpu: Option<GpuInfo>,
    pub memory: MemoryInfo,
    pub running: Option<RunningServer>,
    pub metrics: LiveMetrics,
    pub process_alive: bool,
    pub starting_preset: Option<String>,
    pub starting_lan: bool,
    pub starting_since: Option<Instant>,
    pub last_error: Option<String>,
    pub series: VecDeque<TelemetryPoint>,
    pub active_session: Option<SessionRecord>,
    pub stats: PersistentStats,
}

impl AppState {
    pub fn new() -> Self {
        let settings = load_settings();
        let root = PathBuf::from(&settings.llm_root);
        let hardware = detect_hardware(&root);
        let stats = load_stats(&root);
        Self {
            settings,
            hardware,
            job: Arc::new(JobTracker::new()),
            lan_ip: detect_lan_ip(),
            gpu: query_gpu(),
            memory: query_memory(),
            running: None,
            metrics: LiveMetrics::default(),
            process_alive: false,
            starting_preset: None,
            starting_lan: false,
            starting_since: None,
            last_error: None,
            series: VecDeque::with_capacity(120),
            active_session: None,
            stats,
            root,
        }
    }

    pub fn needs_setup(&self) -> bool {
        let b = &self.hardware.backends;
        !b.basalt_installed && !b.llama_installed
    }

    pub fn snapshot(&self) -> AppSnapshot {
        let mut presets: Vec<PresetStatus> = PRESETS
            .iter()
            .map(|p| {
                let backend_installed = match p.engine {
                    Engine::Basalt => {
                        self.hardware.backends.basalt_installed
                            && self.hardware.backends.basalt_venv_ready
                    }
                    Engine::Llama => self.hardware.backends.llama_installed,
                };
                let model_path = preset_model_path(&self.root, p.id);
                let installed = model_path.as_ref().is_some_and(|path| path.exists());
                let size_gb = if installed {
                    model_path.as_ref().map(|path| total_model_size_gb(path))
                } else {
                    None
                };
                PresetStatus {
                    id: p.id.to_string(),
                    name: p.name.to_string(),
                    ctx: p.ctx.to_string(),
                    port: p.port,
                    engine: p.engine,
                    supports_lan: p.supports_lan,
                    opencode_model: p.opencode_model.to_string(),
                    note: p.note.to_string(),
                    installed,
                    backend_installed,
                    size_gb,
                    is_custom: false,
                }
            })
            .collect();
        for cp in load_custom_presets(&self.root) {
            let entry_path = cp.resolved_model_path(&self.root);
            let installed = entry_path.exists();
            let size_gb = if installed {
                Some(total_model_size_gb(&entry_path))
            } else {
                None
            };
            let backend_installed = match cp.engine {
                Engine::Basalt => {
                    self.hardware.backends.basalt_installed
                        && self.hardware.backends.basalt_venv_ready
                }
                Engine::Llama => self.hardware.backends.llama_installed,
            };
            presets.push(PresetStatus {
                id: cp.id,
                name: cp.name,
                ctx: cp.ctx,
                port: cp.port,
                engine: cp.engine,
                supports_lan: true,
                opencode_model: cp.opencode_model,
                note: cp.note,
                installed,
                backend_installed,
                size_gb,
                is_custom: true,
            });
        }
        AppSnapshot {
            root: self.root.display().to_string(),
            lan_ip: self.lan_ip.clone(),
            has_api_key: read_api_key(&self.root).is_some(),
            needs_setup: self.needs_setup(),
            gpu: self.gpu.clone(),
            memory: self.memory.clone(),
            running: self.running.clone(),
            metrics: self.metrics.clone(),
            process_alive: self.process_alive,
            starting_preset: self.starting_preset.clone(),
            starting_lan: self.starting_lan,
            last_error: self.last_error.clone(),
            settings: self.settings.clone(),
            job_active: self.job.is_active(),
            presets,
        }
    }

    pub fn wizard_snapshot(&self) -> WizardSnapshot {
        let advice = build_advice(&self.hardware, &self.root);
        let harness_prompt = build_harness_prompt(&self.root, self.lan_ip.as_deref(), &advice);
        let b = &self.hardware.backends;
        let has_existing_runtime =
            b.basalt_installed || b.llama_installed || self.root.join("models").exists();
        WizardSnapshot {
            root: self.root.display().to_string(),
            root_free_gb: query_disk_free_gb(&self.root),
            root_needs_choice: !self.settings.root_configured && !has_existing_runtime,
            needs_setup: self.needs_setup(),
            hardware: self.hardware.clone(),
            advice,
            job: self.job.snapshot(),
            harness_prompt,
        }
    }

    pub fn stats_snapshot(&self) -> StatsSnapshot {
        StatsSnapshot {
            series: self.series.iter().cloned().collect(),
            active_session: self.active_session.clone(),
            history: self.stats.history.clone(),
            totals: self.stats.totals.clone(),
        }
    }
}

pub fn spawn_poller(state: Arc<Mutex<AppState>>) {
    std::thread::spawn(move || loop {
        let root = { state.lock().unwrap().root.clone() };
        let gpu = query_gpu();
        let memory = query_memory();
        let running = detect_running_server(&root);
        let process_alive = running.is_some() || any_server_process_alive();
        let api_key = read_api_key(&root);
        let metrics = running
            .as_ref()
            .filter(|r| r.loaded)
            .map(|r| query_live_metrics(r, api_key.as_deref()))
            .unwrap_or_default();

        {
            let mut s = state.lock().unwrap();
            s.gpu = gpu.clone();
            s.memory = memory.clone();
            s.running = running.clone();
            s.metrics = metrics.clone();
            s.process_alive = process_alive;

            // Clear starting banner once loaded or if process died after > 6s
            if let Some(started) = s.starting_since {
                if running.as_ref().is_some_and(|r| r.loaded) {
                    s.starting_preset = None;
                    s.starting_since = None;
                    s.last_error = None;
                } else if !process_alive && started.elapsed() > Duration::from_secs(6) {
                    let failed = s.starting_preset.take().unwrap_or_default();
                    s.starting_since = None;
                    let tail = read_crash_tail(&s.root, &failed);
                    s.last_error = Some(if tail.is_empty() {
                        format!("Failed to start '{failed}'. Check the Logs tab for details.")
                    } else {
                        format!("Failed to start '{failed}': {tail}")
                    });
                } else if started.elapsed() > Duration::from_secs(150) {
                    let failed = s.starting_preset.take().unwrap_or_default();
                    s.starting_since = None;
                    s.last_error = Some(format!("Timed out waiting for '{failed}' to become ready."));
                }
            }

            // Record rolling telemetry sample
            let vram_gb = gpu
                .as_ref()
                .map(|g| ((g.vram_used_mib as f64 / 1024.0) * 100.0).round() / 100.0)
                .unwrap_or(0.0);
            let point = TelemetryPoint {
                ts: Utc::now().format("%H:%M:%S").to_string(),
                vram_gb,
                ram_free_gb: memory.ram_free_gb,
                gpu_util: gpu.as_ref().map(|g| g.util_pct).unwrap_or(0),
                decode_tps: metrics.decode_tps.unwrap_or(0.0),
            };
            if s.series.len() >= 90 {
                s.series.pop_front();
            }
            s.series.push_back(point);

            // Update active session & persist on transitions
            update_session(&mut s, running.as_ref(), gpu.as_ref(), &metrics);
        }

        std::thread::sleep(Duration::from_secs(2));
    });
}

fn update_session(
    s: &mut AppState,
    running: Option<&RunningServer>,
    gpu: Option<&GpuInfo>,
    metrics: &LiveMetrics,
) {
    let vram = gpu.map(|g| g.vram_used_mib).unwrap_or(0);
    let now = Utc::now();

    match running.filter(|r| r.loaded) {
        Some(r) => {
            let same = s
                .active_session
                .as_ref()
                .is_some_and(|a| a.preset_id == r.preset_id && a.lan == r.lan);
            if !same {
                finalize_active_session(s, now);
                s.active_session = Some(SessionRecord {
                    preset_id: r.preset_id.clone(),
                    name: r.name.clone(),
                    engine: match r.engine {
                        Engine::Basalt => "basalt".to_string(),
                        Engine::Llama => "llama.cpp".to_string(),
                    },
                    lan: r.lan,
                    started_at: now,
                    ended_at: None,
                    duration_sec: 0,
                    peak_vram_mib: vram,
                    peak_decode_tps: metrics.decode_tps.unwrap_or(0.0),
                    requests: metrics.requests_total.unwrap_or(0),
                    tokens_generated: metrics.tokens_generated.unwrap_or(0),
                });
            } else if let Some(active) = s.active_session.as_mut() {
                active.duration_sec = (now - active.started_at).num_seconds().max(0) as u64;
                active.peak_vram_mib = active.peak_vram_mib.max(vram);
                if let Some(tps) = metrics.decode_tps {
                    active.peak_decode_tps = active.peak_decode_tps.max(tps);
                }
                if let Some(req) = metrics.requests_total {
                    active.requests = active.requests.max(req);
                }
                if let Some(tok) = metrics.tokens_generated {
                    active.tokens_generated = active.tokens_generated.max(tok);
                }
            }
        }
        None => {
            if s.active_session.is_some() {
                finalize_active_session(s, now);
            }
        }
    }
}

fn finalize_active_session(s: &mut AppState, now: DateTime<Utc>) {
    let Some(mut sess) = s.active_session.take() else {
        return;
    };
    sess.ended_at = Some(now);
    sess.duration_sec = (now - sess.started_at).num_seconds().max(1) as u64;
    let entry = s.stats.totals.entry(sess.preset_id.clone()).or_default();
    entry.sessions += 1;
    entry.total_sec += sess.duration_sec;
    entry.peak_vram_mib = entry.peak_vram_mib.max(sess.peak_vram_mib);
    entry.total_tokens += sess.tokens_generated;
    entry.total_requests += sess.requests;

    s.stats.history.insert(0, sess);
    s.stats.history.truncate(100);
    save_stats(&s.root, &s.stats);
}

pub fn stop_all_servers(state: &Arc<Mutex<AppState>>) -> Result<(), String> {
    let _ = Command::new("taskkill")
        .args(["/F", "/T", "/IM", "basalt.exe"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let _ = Command::new("taskkill")
        .args(["/F", "/T", "/IM", "llama-server.exe"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    // Brief wait for processes to exit and free VRAM
    for _ in 0..15 {
        if !any_server_process_alive() {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let mut s = state.lock().unwrap();
    finalize_active_session(&mut s, Utc::now());
    s.starting_preset = None;
    s.starting_since = None;
    s.running = None;
    s.process_alive = false;
    Ok(())
}

pub fn start_preset(state: &Arc<Mutex<AppState>>, preset_id: &str, lan: bool) -> Result<(), String> {
    let (root, hw) = {
        let s = state.lock().unwrap();
        (s.root.clone(), s.hardware.clone())
    };
    let builtin = find_preset(preset_id);
    let custom = if builtin.is_none() {
        find_custom_preset(&root, preset_id)
    } else {
        None
    };
    if builtin.is_none() && custom.is_none() {
        return Err(format!("Unknown preset: {preset_id}"));
    }
    if let Some(p) = builtin {
        if lan && !p.supports_lan {
            return Err(format!("Preset '{preset_id}' does not support LAN mode."));
        }
    }
    if lan {
        ensure_api_key(&root)?;
    }

    stop_all_servers(state)?;

    let target_port = builtin
        .map(|p| p.port)
        .or_else(|| custom.as_ref().map(|c| c.port))
        .unwrap_or(8085);
    if is_port_in_use(target_port) {
        return Err(format!(
            "Port {target_port} is already in use by another application. Stop that app or change the port in Settings."
        ));
    }

    let log_dir = root.join("logs");
    let _ = fs::create_dir_all(&log_dir);
    let err_log = File::create(log_dir.join(format!("{preset_id}.log")))
        .map_err(|e| format!("Failed to create stderr log: {e}"))?;
    let out_log = File::create(log_dir.join(format!("{preset_id}.log.out")))
        .map_err(|e| format!("Failed to create stdout log: {e}"))?;

    let mut cmd = if let Some(p) = builtin {
        build_direct_launch_command(&root, &hw, p, lan)?
    } else {
        build_custom_launch_command(&root, &hw, custom.as_ref().unwrap(), lan)?
    };
    cmd.stdout(Stdio::from(out_log))
        .stderr(Stdio::from(err_log))
        .stdin(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW);

    cmd.spawn()
        .map_err(|e| format!("Failed to launch '{preset_id}': {e}"))?;

    let mut s = state.lock().unwrap();
    s.starting_preset = Some(preset_id.to_string());
    s.starting_lan = lan;
    s.starting_since = Some(Instant::now());
    s.last_error = None;
    Ok(())
}

pub fn rescan_hardware(state: &Arc<Mutex<AppState>>) -> WizardSnapshot {
    let root = state.lock().unwrap().root.clone();
    let hw = detect_hardware(&root);
    let mut s = state.lock().unwrap();
    s.hardware = hw;
    s.wizard_snapshot()
}

pub fn preset_model_path(root: &Path, preset_id: &str) -> Option<PathBuf> {
    let m = root.join("models");
    let rel = match preset_id {
        "basalt" | "basalt-512k" => r"Qwen4-35B-A3B-Basalt\Qwen4-35B-A3B-NVFP4.basalt",
        "basalt-mxfp8" => r"Qwen4-35B-A3B-Basalt\Qwen4-35B-A3B-MXFP8.basalt",
        "basalt-ada-q5" => r"Qwen4-35B-A3B-Basalt\Qwen4-35B-A3B-UD-Q5_K_XL.basalt",
        "qwen4" => r"Qwen4-35B-A3B\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "27b" => r"Qwen3.8-27B\Qwen3.8-27B-UD-IQ3_S.gguf",
        "gemma4-26b" => r"gemma-4-26B-A4B\gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
        "gemma4-12b" => r"gemma-4-12b\gemma-4-12b-it-Q4_K_M.gguf",
        "qwen35-9b" => r"Qwen3.5-9B\Qwen3.5-9B-Q4_K_M.gguf",
        "qwen35-4b" => r"Qwen3.5-4B\Qwen3.5-4B-Q4_K_M.gguf",
        _ => return None,
    };
    Some(m.join(rel))
}

fn default_llama_tune(preset_id: &str, hw: &HardwareProfile) -> Option<(&'static str, LlamaTune)> {
    let vram_gb = hw.vram_gb;
    let use_fa = !hw.is_pascal;
    let moe_offload = if vram_gb >= 30.0 {
        0
    } else if vram_gb >= 23.0 {
        12
    } else if vram_gb >= 15.0 {
        26
    } else {
        34
    };
    match preset_id {
        "qwen4" => Some((
            "qwen4-35b-a3b",
            LlamaTune {
                ctx: if vram_gb >= 15.0 { 196_608 } else { 65_536 },
                slots: if vram_gb >= 15.0 { 2 } else { 1 },
                cpu_moe: moe_offload,
                ubatch: 4096,
                kv_type: "q8_0".to_string(),
                flash_attn: use_fa,
                temp: 1.0,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.0,
                presence_penalty: 0.0,
                repeat_penalty: 1.0,
                lazy_mode: true,
                tensor_overrides: vec!["per_layer_token_embd=CPU".to_string()],
            },
        )),
        "qwen4-192k" => Some((
            "qwen4-35b-a3b",
            LlamaTune {
                ctx: 196_608,
                slots: 1,
                cpu_moe: moe_offload,
                ubatch: 4096,
                kv_type: "q8_0".to_string(),
                flash_attn: use_fa,
                temp: 1.0,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.0,
                presence_penalty: 0.0,
                repeat_penalty: 1.0,
                lazy_mode: true,
                tensor_overrides: vec!["per_layer_token_embd=CPU".to_string()],
            },
        )),
        "35b" => Some((
            "qwen3.6-35b-a3b",
            LlamaTune {
                ctx: 196_608,
                slots: 1,
                cpu_moe: moe_offload,
                ubatch: 4096,
                kv_type: "q8_0".to_string(),
                flash_attn: use_fa,
                temp: 0.6,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.0,
                presence_penalty: 0.0,
                repeat_penalty: 1.0,
                lazy_mode: false,
                tensor_overrides: vec![],
            },
        )),
        "27b" => Some((
            "qwen3.8-27b",
            LlamaTune {
                ctx: if vram_gb >= 23.0 { 131_072 } else { 65_536 },
                slots: 1,
                cpu_moe: 0,
                ubatch: 1024,
                kv_type: "q8_0".to_string(),
                flash_attn: use_fa,
                temp: 0.6,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.0,
                presence_penalty: 0.5,
                repeat_penalty: 1.0,
                lazy_mode: false,
                tensor_overrides: vec![],
            },
        )),
        "27b-q3" => Some((
            "qwen3.8-27b-q3kxl",
            LlamaTune {
                ctx: 32_768,
                slots: 1,
                cpu_moe: 0,
                ubatch: 1024,
                kv_type: "q8_0".to_string(),
                flash_attn: use_fa,
                temp: 0.6,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.0,
                presence_penalty: 0.5,
                repeat_penalty: 1.0,
                lazy_mode: false,
                tensor_overrides: vec![],
            },
        )),
        "devstral" => Some((
            "devstral-small-2-24b",
            LlamaTune {
                ctx: 32_768,
                slots: 1,
                cpu_moe: 0,
                ubatch: 1024,
                kv_type: "q8_0".to_string(),
                flash_attn: use_fa,
                temp: 0.15,
                top_p: 0.95,
                top_k: 40,
                min_p: 0.01,
                presence_penalty: 0.0,
                repeat_penalty: 1.0,
                lazy_mode: false,
                tensor_overrides: vec![],
            },
        )),
        "gemma4-26b" => Some((
            "gemma-4-26b-a4b",
            LlamaTune {
                ctx: 65_536,
                slots: 1,
                cpu_moe: 0,
                ubatch: 2048,
                kv_type: "q8_0".to_string(),
                flash_attn: use_fa,
                temp: 0.7,
                top_p: 0.95,
                top_k: 64,
                min_p: 0.0,
                presence_penalty: 0.0,
                repeat_penalty: 1.0,
                lazy_mode: false,
                tensor_overrides: vec![],
            },
        )),
        "gemma4-12b" => Some((
            "gemma-4-12b-it",
            LlamaTune {
                ctx: if hw.ram_total_gb < 12.0 { 16_384 } else { 65_536 },
                slots: 1,
                cpu_moe: 0,
                ubatch: 2048,
                kv_type: "q8_0".to_string(),
                flash_attn: use_fa,
                temp: 0.7,
                top_p: 0.95,
                top_k: 64,
                min_p: 0.0,
                presence_penalty: 0.0,
                repeat_penalty: 1.0,
                lazy_mode: false,
                tensor_overrides: vec![],
            },
        )),
        "qwen35-9b" => Some((
            "qwen3.5-9b",
            LlamaTune {
                ctx: if hw.ram_total_gb < 12.0 { 16_384 } else { 32_768 },
                slots: 1,
                cpu_moe: 0,
                ubatch: 2048,
                kv_type: "q8_0".to_string(),
                flash_attn: use_fa,
                temp: 0.6,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.0,
                presence_penalty: 0.0,
                repeat_penalty: 1.0,
                lazy_mode: false,
                tensor_overrides: vec![],
            },
        )),
        "qwen35-4b" => Some((
            "qwen3.5-4b",
            LlamaTune {
                ctx: if vram_gb < 5.0 || hw.ram_total_gb < 12.0 { 8_192 } else { 32_768 },
                slots: 1,
                cpu_moe: 0,
                ubatch: 1024,
                kv_type: "q8_0".to_string(),
                flash_attn: use_fa,
                temp: 0.6,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.0,
                presence_penalty: 0.0,
                repeat_penalty: 1.0,
                lazy_mode: false,
                tensor_overrides: vec![],
            },
        )),
        _ => None,
    }
}

fn build_direct_launch_command(
    root: &Path,
    hw: &HardwareProfile,
    preset: &Preset,
    lan: bool,
) -> Result<Command, String> {
    let model_path = preset_model_path(root, preset.id)
        .ok_or_else(|| format!("No model path defined for '{}'", preset.id))?;
    if !model_path.exists() {
        return Err(format!(
            "Model file not found: {}. Download it in the Setup Wizard tab.",
            model_path.display()
        ));
    }
    let key_file = root.join("api-keys.txt");

    match preset.engine {
        Engine::Basalt => {
            let basalt_dir = root.join("basalt");
            let exe = basalt_dir.join("bin").join("basalt.exe");
            if !exe.exists() {
                return Err(format!(
                    "Basalt is not installed ({}). Install it in the Setup Wizard tab.",
                    exe.display()
                ));
            }
            let cfg = if preset.id == "basalt-mxfp8" {
                let p = basalt_dir.join("basalt_config.mxfp8.json");
                if !p.exists() {
                    let _ = fs::write(&p, generate_basalt_mxfp8_config(hw.vram_gb, hw.ram_total_gb));
                }
                p
            } else if preset.id == "basalt-ada-q5" {
                let p = basalt_dir.join("basalt_config.ada.json");
                if !p.exists() {
                    let _ = fs::write(&p, generate_basalt_ada_config(hw.vram_gb, hw.ram_total_gb));
                }
                p
            } else {
                basalt_dir.join("basalt_config.json")
            };
            let venv_py = basalt_dir.join(".venv").join("Scripts").join("python.exe");
            let mut cmd = Command::new(&exe);
            // Reuse CUDA 13 runtime DLLs from <root>\llama.cpp
            let cur_path = std::env::var("PATH").unwrap_or_default();
            cmd.env("PATH", format!("{};{cur_path}", root.join("llama.cpp").display()));
            cmd.args(["serve", "--config"])
                .arg(&cfg)
                .arg("--python")
                .arg(&venv_py);
            if preset.id == "basalt-512k" {
                cmd.args(["--max-context", "524288"]);
            }
            if lan {
                cmd.args(["--host", "0.0.0.0", "--api-key-file"]).arg(&key_file);
            }
            Ok(cmd)
        }
        Engine::Llama => {
            let exe = root.join("llama.cpp").join("llama-server.exe");
            if !exe.exists() {
                return Err(format!(
                    "llama.cpp is not installed ({}). Install it in the Setup Wizard tab.",
                    exe.display()
                ));
            }
            let (alias, tune) = default_llama_tune(preset.id, hw)
                .ok_or_else(|| format!("No llama.cpp tune for '{}'", preset.id))?;
            let batch = tune.ubatch.max(2048);
            let listen_host = if lan { "0.0.0.0" } else { "127.0.0.1" };
            let threads = hw.cpu_recommended_threads.max(4);
            let fa_flag = if tune.flash_attn { "on" } else { "off" };

            let mut cmd = Command::new(&exe);
            cmd.arg("-m")
                .arg(&model_path)
                .args([
                    "--alias",
                    alias,
                    "--host",
                    listen_host,
                    "--port",
                    &preset.port.to_string(),
                    "-c",
                    &tune.ctx.to_string(),
                    "-ngl",
                    "99",
                    "-fit",
                    "off",
                    "-fa",
                    fa_flag,
                    "-ctk",
                    &tune.kv_type,
                    "-ctv",
                    &tune.kv_type,
                    "-b",
                    &batch.to_string(),
                    "-ub",
                    &tune.ubatch.to_string(),
                    "--jinja",
                    "-np",
                    &tune.slots.to_string(),
                    "-t",
                    &threads.to_string(),
                    "--temp",
                    &tune.temp.to_string(),
                    "--top-p",
                    &tune.top_p.to_string(),
                    "--top-k",
                    &tune.top_k.to_string(),
                    "--min-p",
                    &tune.min_p.to_string(),
                    "--presence-penalty",
                    &tune.presence_penalty.to_string(),
                    "--repeat-penalty",
                    &tune.repeat_penalty.to_string(),
                    "--metrics",
                ]);
            if tune.cpu_moe > 0 {
                cmd.args(["--n-cpu-moe", &tune.cpu_moe.to_string()]);
            }
            if tune.lazy_mode {
                cmd.args(["--load-mode", "mmap", "--lazy-mode", "on"]);
            }
            for ov in &tune.tensor_overrides {
                cmd.args(["-ot", ov]);
            }
            if lan {
                cmd.arg("--api-key-file").arg(&key_file);
            }
            Ok(cmd)
        }
    }
}

fn build_custom_launch_command(
    root: &Path,
    hw: &HardwareProfile,
    preset: &CustomPreset,
    lan: bool,
) -> Result<Command, String> {
    let model_path = preset.resolved_model_path(root);
    if !model_path.exists() {
        return Err(format!(
            "Model file not found: {}. Download or re-import it in the Setup Wizard tab.",
            model_path.display()
        ));
    }
    let key_file = root.join("api-keys.txt");

    if preset.engine == Engine::Basalt {
        let basalt_dir = root.join("basalt");
        let exe = basalt_dir.join("bin").join("basalt.exe");
        if !exe.exists() {
            return Err(format!(
                "Basalt is not installed ({}). Install it in the Setup Wizard tab.",
                exe.display()
            ));
        }
        let cfg_path = basalt_dir.join(format!("basalt_config.{}.json", preset.id));
        if !cfg_path.exists() {
            let cfg_json = serde_json::json!({
                "version": 2,
                "models": [{
                    "model": model_path.display().to_string(),
                    "alias": preset.model_alias,
                    "gpu": "0",
                    "max-context": 262144,
                    "kv": "int8",
                    "vision": "dynamic",
                    "max-running": 1,
                    "fit-max-tokens": true,
                    "thinking-loop-tokens": 256
                }],
                "engine": {
                    "resident-experts": true,
                    "resident-budget-gib": if hw.ram_total_gb >= 48.0 { 10 } else { 5 },
                    "expert-cache": "auto",
                    "vram-reserve-mib": 1024,
                    "ram-reserve-mib": 2048,
                    "checkpoint-pool-mib": 1024,
                    "conversation-cache-mib": 1024,
                    "conversation-cache-slots": 4,
                    "ple-io": "direct",
                    "stall-seconds": 120
                },
                "server": { "host": "127.0.0.1", "port": preset.port }
            });
            let _ = fs::write(&cfg_path, serde_json::to_string_pretty(&cfg_json).unwrap_or_default());
        }
        let venv_py = basalt_dir.join(".venv").join("Scripts").join("python.exe");
        let mut cmd = Command::new(&exe);
        let cur_path = std::env::var("PATH").unwrap_or_default();
        cmd.env("PATH", format!("{};{cur_path}", root.join("llama.cpp").display()));
        cmd.args(["serve", "--config"])
            .arg(&cfg_path)
            .arg("--python")
            .arg(&venv_py);
        if lan {
            cmd.args(["--host", "0.0.0.0", "--api-key-file"]).arg(&key_file);
        }
        return Ok(cmd);
    }

    let exe = root.join("llama.cpp").join("llama-server.exe");
    if !exe.exists() {
        return Err(format!(
            "llama.cpp is not installed ({}). Install it in the Setup Wizard tab.",
            exe.display()
        ));
    }
    let default_tune = LlamaTune {
        ctx: 32_768,
        slots: 1,
        cpu_moe: 0,
        ubatch: 2048,
        kv_type: "q8_0".to_string(),
        flash_attn: !hw.is_pascal,
        temp: 0.7,
        top_p: 0.95,
        top_k: 40,
        min_p: 0.0,
        presence_penalty: 0.0,
        repeat_penalty: 1.0,
        lazy_mode: false,
        tensor_overrides: vec![],
    };
    let tune = preset.llama_tune.as_ref().unwrap_or(&default_tune);
    let batch = tune.ubatch.max(2048);
    let listen_host = if lan { "0.0.0.0" } else { "127.0.0.1" };
    let threads = hw.cpu_recommended_threads.max(4);
    let fa_flag = if tune.flash_attn { "on" } else { "off" };

    let mut cmd = Command::new(&exe);
    cmd.arg("-m")
        .arg(&model_path)
        .args([
            "--alias",
            &preset.model_alias,
            "--host",
            listen_host,
            "--port",
            &preset.port.to_string(),
            "-c",
            &tune.ctx.to_string(),
            "-ngl",
            "99",
            "-fit",
            "off",
            "-fa",
            fa_flag,
            "-ctk",
            &tune.kv_type,
            "-ctv",
            &tune.kv_type,
            "-b",
            &batch.to_string(),
            "-ub",
            &tune.ubatch.to_string(),
            "--jinja",
            "-np",
            &tune.slots.to_string(),
            "-t",
            &threads.to_string(),
            "--temp",
            &tune.temp.to_string(),
            "--top-p",
            &tune.top_p.to_string(),
            "--top-k",
            &tune.top_k.to_string(),
            "--min-p",
            &tune.min_p.to_string(),
            "--presence-penalty",
            &tune.presence_penalty.to_string(),
            "--repeat-penalty",
            &tune.repeat_penalty.to_string(),
            "--metrics",
        ]);
    if tune.cpu_moe > 0 {
        cmd.args(["--n-cpu-moe", &tune.cpu_moe.to_string()]);
    }
    if lan {
        cmd.arg("--api-key-file").arg(&key_file);
    }
    Ok(cmd)
}

pub fn launch_opencode(root: &Path, preset_id: &str) -> Result<(), String> {
    let model = if let Some(p) = find_preset(preset_id) {
        p.opencode_model.to_string()
    } else if let Some(cp) = find_custom_preset(root, preset_id) {
        cp.opencode_model
    } else {
        return Err(format!("Unknown preset: {preset_id}"));
    };
    // Prefer Windows Terminal if installed, else pwsh.
    let wt = Command::new("wt")
        .args([
            "new-tab",
            "pwsh",
            "-NoExit",
            "-Command",
            &format!("opencode -m {model}"),
        ])
        .spawn();
    if wt.is_ok() {
        return Ok(());
    }
    Command::new("pwsh")
        .args([
            "-NoExit",
            "-Command",
            &format!("opencode -m {model}"),
        ])
        .spawn()
        .map_err(|e| format!("Failed to launch opencode terminal: {e}"))?;
    Ok(())
}

pub fn read_logs(root: &Path, requested_file: Option<&str>, max_lines: usize) -> LogsResponse {
    let log_dir = root.join("logs");
    let mut entries: Vec<(std::time::SystemTime, LogFileInfo)> = Vec::new();
    if let Ok(rd) = fs::read_dir(&log_dir) {
        for e in rd.flatten() {
            let Ok(meta) = e.metadata() else { continue };
            if !meta.is_file() {
                continue;
            }
            let name = e.file_name().to_string_lossy().to_string();
            if !(name.ends_with(".log") || name.ends_with(".log.out")) {
                continue;
            }
            let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            let dt: DateTime<Utc> = mtime.into();
            entries.push((
                mtime,
                LogFileInfo {
                    name,
                    size_bytes: meta.len(),
                    modified: dt.format("%Y-%m-%d %H:%M:%S").to_string(),
                },
            ));
        }
    }
    entries.sort_by(|a, b| b.0.cmp(&a.0));
    let files: Vec<LogFileInfo> = entries.into_iter().map(|(_, f)| f).collect();

    // Pick requested file (validated against directory traversal), else newest non-empty file.
    let selected = requested_file
        .filter(|name| files.iter().any(|f| f.name == *name))
        .map(|s| s.to_string())
        .or_else(|| {
            files
                .iter()
                .find(|f| f.size_bytes > 0)
                .or_else(|| files.first())
                .map(|f| f.name.clone())
        });

    let content = selected
        .as_ref()
        .and_then(|name| fs::read(log_dir.join(name)).ok())
        .map(|bytes| {
            let text = String::from_utf8_lossy(&bytes);
            let lines: Vec<&str> = text.lines().collect();
            let start = lines.len().saturating_sub(max_lines);
            lines[start..].join("\n")
        })
        .unwrap_or_default();

    LogsResponse {
        files,
        selected,
        content,
    }
}

pub fn update_settings(state: &Arc<Mutex<AppState>>, mut new_cfg: AppSettings) -> Result<AppSettings, String> {
    new_cfg.llm_root = new_cfg.llm_root.trim().to_string();
    if new_cfg.llm_root.is_empty() {
        return Err("LLM root path cannot be empty.".to_string());
    }
    save_settings(&new_cfg)?;
    let mut s = state.lock().unwrap();
    let root_changed = s.root != PathBuf::from(&new_cfg.llm_root);
    s.settings = new_cfg.clone();
    s.root = PathBuf::from(&new_cfg.llm_root);
    if root_changed {
        s.hardware = detect_hardware(&s.root);
        s.stats = load_stats(&s.root);
    }
    Ok(new_cfg)
}

pub fn reset_stats(state: &Arc<Mutex<AppState>>) {
    let mut s = state.lock().unwrap();
    s.stats = PersistentStats::default();
    save_stats(&s.root, &s.stats);
}

pub fn test_running_inference(state: &Arc<Mutex<AppState>>) -> Result<PingResult, String> {
    let (running, root) = {
        let s = state.lock().unwrap();
        (s.running.clone(), s.root.clone())
    };
    let srv = running
        .filter(|r| r.loaded)
        .ok_or_else(|| "No loaded server is running.".to_string())?;
    let key = read_api_key(&root);
    ping_inference(&srv, key.as_deref())
}

pub fn import_local_model(state: &Arc<Mutex<AppState>>, file_path: &Path) -> Result<String, String> {
    let (root, hw) = {
        let s = state.lock().unwrap();
        (s.root.clone(), s.hardware.clone())
    };
    let (preset, summary) = build_imported_preset(file_path, &hw)?;
    upsert_custom_preset(&root, preset)?;
    Ok(summary)
}

pub fn delete_preset_model(state: &Arc<Mutex<AppState>>, preset_id: &str) -> Result<String, String> {
    let (root, running_id) = {
        let s = state.lock().unwrap();
        (
            s.root.clone(),
            s.running.as_ref().map(|r| r.preset_id.clone()),
        )
    };
    if running_id.as_deref() == Some(preset_id) {
        return Err("Stop the server before deleting its model.".to_string());
    }
    let models_root = root.join("models");

    if let Some(cp) = find_custom_preset(&root, preset_id) {
        let path = cp.resolved_model_path(&root);
        let inside_models = path.starts_with(&models_root);
        let _ = remove_custom_preset(&root, preset_id);
        if inside_models && path.exists() {
            let freed = total_model_size_gb(&path);
            if let Some(parent) = path.parent() {
                if parent != models_root && parent.starts_with(&models_root) {
                    let _ = fs::remove_dir_all(parent);
                } else {
                    let _ = fs::remove_file(&path);
                }
            }
            return Ok(format!("Deleted '{}' (freed ~{freed:.1} GB).", cp.name));
        }
        return Ok(format!(
            "Removed imported preset '{}' (external file kept on disk).",
            cp.name
        ));
    }

    let Some(path) = preset_model_path(&root, preset_id) else {
        return Err(format!("Unknown preset: {preset_id}"));
    };
    if !path.exists() {
        return Err("Model file is already removed.".to_string());
    }
    let freed = total_model_size_gb(&path);
    // Delete sibling shards if split GGUF, otherwise just the file.
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    if let Some(idx) = fname.find("-00001-of-") {
        let prefix = &fname[..idx];
        if let Some(parent) = path.parent() {
            if let Ok(rd) = fs::read_dir(parent) {
                for e in rd.flatten() {
                    let n = e.file_name().to_string_lossy().to_string();
                    if n.starts_with(prefix) && n.ends_with(".gguf") {
                        let _ = fs::remove_file(e.path());
                    }
                }
            }
        }
    } else {
        fs::remove_file(&path).map_err(|e| format!("Failed to delete {}: {e}", path.display()))?;
    }
    Ok(format!("Deleted model for '{preset_id}' (freed ~{freed:.1} GB)."))
}

pub fn build_diagnostics(state: &Arc<Mutex<AppState>>) -> String {
    let (root, hw, running, last_err) = {
        let s = state.lock().unwrap();
        (
            s.root.clone(),
            s.hardware.clone(),
            s.running.clone(),
            s.last_error.clone(),
        )
    };
    let key = read_api_key(&root);
    let logs = read_logs(&root, None, 30);
    let mut log_text = logs.content;
    if let Some(ref k) = key {
        if !k.is_empty() {
            log_text = log_text.replace(k, "<REDACTED>");
        }
    }
    format!(
        "=== LLM Deck Diagnostics (v{}) ===\n\
         GPU: {} ({:.1} GB VRAM, sm_{}, driver {})\n\
         CPU/RAM: {} threads, {:.1} GB {} ({} MT/s), Commit {:.1} GB\n\
         Root: {} (free: {} GB)\n\
         Running: {}\n\
         Last Error: {}\n\n\
         --- Recent Log ({}) ---\n{}",
        env!("CARGO_PKG_VERSION"),
        if hw.gpu_present { &hw.gpu_name } else { "None" },
        hw.vram_gb,
        hw.compute_cap,
        hw.driver_version,
        hw.cpu_logical_cores,
        hw.ram_total_gb,
        hw.ram_type,
        hw.ram_speed_mts,
        hw.commit_limit_gb,
        root.display(),
        query_disk_free_gb(&root)
            .map(|g| format!("{g:.1}"))
            .unwrap_or_else(|| "?".to_string()),
        running
            .map(|r| format!("{} (port {}, loaded={})", r.preset_id, r.port, r.loaded))
            .unwrap_or_else(|| "None".to_string()),
        last_err.unwrap_or_else(|| "None".to_string()),
        logs.selected.unwrap_or_else(|| "none".to_string()),
        log_text
    )
}

fn read_crash_tail(root: &Path, preset_id: &str) -> String {
    let log_dir = root.join("logs");
    for name in [format!("{preset_id}.log"), format!("{preset_id}.log.out")] {
        let p = log_dir.join(&name);
        if let Ok(text) = fs::read_to_string(&p) {
            let lines: Vec<&str> = text
                .lines()
                .map(|l| l.trim())
                .filter(|l| !l.is_empty())
                .collect();
            if !lines.is_empty() {
                let start = lines.len().saturating_sub(3);
                return lines[start..].join(" | ");
            }
        }
    }
    String::new()
}

const ALLOWED_BASALT_CFGS: &[&str] = &[
    "basalt_config.json",
    "basalt_config.mxfp8.json",
    "basalt_config.ada.json",
];

fn safe_basalt_cfg_name(requested: Option<&str>) -> &'static str {
    let req = requested.unwrap_or("basalt_config.json").trim();
    ALLOWED_BASALT_CFGS
        .iter()
        .copied()
        .find(|&name| name == req)
        .unwrap_or("basalt_config.json")
}

pub fn read_basalt_config(root: &Path, file: Option<&str>) -> Result<(String, String, &'static str), String> {
    let fname = safe_basalt_cfg_name(file);
    let path = root.join("basalt").join(fname);
    let text = fs::read_to_string(&path)
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    Ok((path.display().to_string(), text, fname))
}

pub fn save_basalt_config(root: &Path, file: Option<&str>, raw: &str) -> Result<String, String> {
    let fname = safe_basalt_cfg_name(file);
    // Validate JSON syntax before touching the file
    let parsed: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| format!("Invalid JSON: {e}"))?;
    let pretty = serde_json::to_string_pretty(&parsed).map_err(|e| e.to_string())?;
    let path = root.join("basalt").join(fname);
    if path.exists() {
        let stamp = Utc::now().format("%Y-%m-%d-%H%M%S");
        let backup = root
            .join("basalt")
            .join(format!("{fname}.bak-{stamp}"));
        let _ = fs::copy(&path, &backup);
    }
    fs::write(&path, pretty).map_err(|e| format!("Write failed: {e}"))?;
    Ok(path.display().to_string())
}

fn stats_path(root: &Path) -> PathBuf {
    root.join("logs").join("llm-deck-stats.json")
}

fn load_stats(root: &Path) -> PersistentStats {
    fs::read_to_string(stats_path(root))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_stats(root: &Path, stats: &PersistentStats) {
    let path = stats_path(root);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(stats) {
        let _ = fs::write(path, json);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("llm-deck-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn read_logs_picks_non_empty_and_blocks_traversal() {
        let root = temp_dir("logs");
        let log_dir = root.join("logs");
        fs::create_dir_all(&log_dir).unwrap();
        fs::write(log_dir.join("basalt.log"), "").unwrap();
        fs::write(log_dir.join("basalt.log.out"), "line1\nline2\nline3\n").unwrap();
        fs::write(root.join("secret.txt"), "top-secret").unwrap();

        let res = read_logs(&root, None, 2);
        assert_eq!(res.selected.as_deref(), Some("basalt.log.out"));
        assert_eq!(res.content, "line2\nline3");

        // Attempt path traversal - must fall back to valid log file, never read secret.txt
        let bad = read_logs(&root, Some("../secret.txt"), 10);
        assert!(!bad.content.contains("top-secret"));
        assert_eq!(bad.selected.as_deref(), Some("basalt.log.out"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn save_basalt_config_validates_and_backs_up() {
        let root = temp_dir("bcfg");
        let bdir = root.join("basalt");
        fs::create_dir_all(&bdir).unwrap();
        fs::write(bdir.join("basalt_config.json"), r#"{"version": 2}"#).unwrap();

        assert!(save_basalt_config(&root, None, "{not valid json").is_err());
        assert!(save_basalt_config(&root, None, r#"{"version":2,"ok":true}"#).is_ok());

        let backups: Vec<_> = fs::read_dir(&bdir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("basalt_config.json.bak-"))
            .collect();
        assert_eq!(backups.len(), 1);

        let _ = fs::remove_dir_all(&root);
    }
}
