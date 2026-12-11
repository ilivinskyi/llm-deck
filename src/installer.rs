use crate::hardware::HardwareProfile;
use crate::hf::resolve_best_gguf;
use crate::presets::{CustomPreset, upsert_custom_preset};
use crate::recommend::{
    BASALT_ADA_VERSION, BASALT_VERSION, HardwareAdvice, LLAMA_BUILD, LlamaTune,
    ModelRecommendation, generate_basalt_ada_config, generate_basalt_config,
};
use crate::telemetry::{CREATE_NO_WINDOW, query_disk_free_gb};
use serde::Serialize;
use std::fs;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Clone, Default, Serialize)]
pub struct JobSnapshot {
    pub active: bool,
    pub job_id: String,
    pub title: String,
    pub stage: String,
    pub progress_pct: Option<f64>,
    pub downloaded_mb: f64,
    pub total_mb: Option<f64>,
    pub log_lines: Vec<String>,
    pub error: Option<String>,
    pub done: bool,
}

pub struct JobTracker {
    pub snap: Mutex<JobSnapshot>,
    pub cancel: AtomicBool,
    pub child_pid: Mutex<Option<u32>>,
}

impl JobTracker {
    pub fn new() -> Self {
        Self {
            snap: Mutex::new(JobSnapshot::default()),
            cancel: AtomicBool::new(false),
            child_pid: Mutex::new(None),
        }
    }

    pub fn snapshot(&self) -> JobSnapshot {
        self.snap.lock().unwrap().clone()
    }

    pub fn is_active(&self) -> bool {
        self.snap.lock().unwrap().active
    }

    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        if let Some(pid) = *self.child_pid.lock().unwrap() {
            let _ = Command::new("taskkill")
                .args(["/F", "/T", "/PID", &pid.to_string()])
                .creation_flags(CREATE_NO_WINDOW)
                .output();
        }
    }

    fn begin(&self, job_id: &str, title: &str) -> Result<(), String> {
        let mut s = self.snap.lock().unwrap();
        if s.active {
            return Err(format!("Another job is already running: {}", s.title));
        }
        self.cancel.store(false, Ordering::SeqCst);
        *s = JobSnapshot {
            active: true,
            job_id: job_id.to_string(),
            title: title.to_string(),
            stage: "Starting...".to_string(),
            progress_pct: Some(0.0),
            downloaded_mb: 0.0,
            total_mb: None,
            log_lines: vec![format!("Started: {title}")],
            error: None,
            done: false,
        };
        Ok(())
    }

    fn set_stage(&self, stage: impl Into<String>) {
        let msg = stage.into();
        let mut s = self.snap.lock().unwrap();
        s.stage = msg.clone();
        push_log(&mut s.log_lines, msg);
    }

    fn set_progress(&self, dl_bytes: u64, total_bytes: Option<u64>) {
        let mut s = self.snap.lock().unwrap();
        s.downloaded_mb = ((dl_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
        s.total_mb = total_bytes.map(|t| ((t as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0);
        s.progress_pct = total_bytes
            .filter(|&t| t > 0)
            .map(|t| ((dl_bytes as f64 / t as f64) * 1000.0).round() / 10.0)
            .map(|p| p.clamp(0.0, 100.0));
    }

    fn log(&self, line: impl Into<String>) {
        let mut s = self.snap.lock().unwrap();
        push_log(&mut s.log_lines, line.into());
    }

    fn finish_ok(&self, msg: impl Into<String>) {
        let m = msg.into();
        let mut s = self.snap.lock().unwrap();
        s.active = false;
        s.done = true;
        s.stage = m.clone();
        s.progress_pct = Some(100.0);
        push_log(&mut s.log_lines, m);
    }

    fn finish_err(&self, err: impl Into<String>) {
        let e = err.into();
        let mut s = self.snap.lock().unwrap();
        s.active = false;
        s.done = false;
        s.error = Some(e.clone());
        s.stage = "Failed".to_string();
        push_log(&mut s.log_lines, format!("ERROR: {e}"));
    }
}

fn push_log(lines: &mut Vec<String>, line: String) {
    lines.push(line);
    if lines.len() > 60 {
        let drop_n = lines.len() - 60;
        lines.drain(0..drop_n);
    }
}

pub fn ensure_api_key(root: &Path) -> Result<String, String> {
    let key_file = root.join("api-keys.txt");
    if let Ok(raw) = fs::read_to_string(&key_file) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    fs::create_dir_all(root).map_err(|e| format!("create root dir: {e}"))?;
    // Generate a 64-hex random key using timestamp + process entropy + SystemTime nanos (no extra RNG crate)
    let mut seed: u128 = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(1)
        ^ ((std::process::id() as u128) << 64);
    let mut hex = String::with_capacity(64);
    for _ in 0..8 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let chunk = (seed >> 64) as u32;
        hex.push_str(&format!("{chunk:08x}"));
    }
    let key = format!("sk-llm-{hex}");
    fs::write(&key_file, &key).map_err(|e| format!("write api-keys.txt: {e}"))?;
    Ok(key)
}

pub fn start_install_backend(
    backend_id: &str,
    root: PathBuf,
    hw: HardwareProfile,
    tracker: Arc<JobTracker>,
) -> Result<(), String> {
    match backend_id {
        "llama" => {
            let cuda = if hw.recommended_cuda.is_empty() {
                "13.5".to_string()
            } else {
                hw.recommended_cuda.clone()
            };
            tracker.begin("install-llama", &format!("Install llama.cpp {LLAMA_BUILD} (CUDA {cuda})"))?;
            std::thread::spawn(move || {
                if let Err(e) = run_install_llama(&root, &cuda, &tracker) {
                    tracker.finish_err(e);
                } else {
                    tracker.finish_ok(format!("llama.cpp (CUDA {cuda}) installed and ready."));
                }
            });
            Ok(())
        }
        "basalt" => {
            tracker.begin("install-basalt", &format!("Install Basalt {BASALT_VERSION} + CUDA 13.5 DLLs"))?;
            std::thread::spawn(move || {
                if let Err(e) = run_install_basalt(&root, &hw, &tracker) {
                    tracker.finish_err(e);
                } else {
                    tracker.finish_ok("Basalt installed and configured.");
                }
            });
            Ok(())
        }
        other => Err(format!("Built-in installer does not support backend '{other}'.")),
    }
}

pub fn start_download_model(
    model: ModelRecommendation,
    root: PathBuf,
    tracker: Arc<JobTracker>,
) -> Result<(), String> {
    tracker.begin(
        &format!("model-{}", model.id),
        &format!("Download {} ({:.1} GB)", model.name, model.size_gb),
    )?;
    std::thread::spawn(move || {
        if let Err(e) = run_download_model(&model, &root, &tracker) {
            tracker.finish_err(e);
        } else {
            tracker.finish_ok(format!("{} downloaded and ready to start.", model.name));
        }
    });
    Ok(())
}

pub fn start_download_hf_repo(
    repo_id: String,
    root: PathBuf,
    hw: HardwareProfile,
    tracker: Arc<JobTracker>,
) -> Result<(), String> {
    tracker.begin(&format!("hf-{repo_id}"), &format!("Download {repo_id}"))?;
    std::thread::spawn(move || {
        if let Err(e) = run_download_hf_repo(&repo_id, &root, &hw, &tracker) {
            tracker.finish_err(e);
        } else {
            tracker.finish_ok(format!("{repo_id} downloaded & auto-configured in Overview."));
        }
    });
    Ok(())
}

fn run_download_hf_repo(
    repo_id: &str,
    root: &Path,
    hw: &HardwareProfile,
    tracker: &JobTracker,
) -> Result<(), String> {
    tracker.set_stage(format!("Resolving best GGUF quant in {repo_id} for your GPU..."));
    let resolved = resolve_best_gguf(repo_id, hw)?;
    if let Some(free_gb) = query_disk_free_gb(root) {
        let needed = resolved.total_gb + 2.0;
        if free_gb < needed {
            return Err(format!(
                "Not enough free disk space in {}: need {:.1} GB (model {:.1} GB + 2 GB headroom), only {:.1} GB free.",
                root.display(), needed, resolved.total_gb, free_gb
            ));
        }
    }
    tracker.log(format!(
        "Selected {} ({:.1} GB, {} file(s), {})",
        resolved.quant_label,
        resolved.total_gb,
        resolved.files.len(),
        if resolved.fits_vram { "100% VRAM" } else { "MoE CPU offload" }
    ));

    let model_dir = root.join("models").join(&resolved.dir_name);
    fs::create_dir_all(&model_dir).map_err(|e| format!("create model dir: {e}"))?;
    let _ = ensure_api_key(root);

    let total_files = resolved.files.len();
    for (idx, rel) in resolved.files.iter().enumerate() {
        if tracker.cancel.load(Ordering::SeqCst) {
            return Err("Cancelled by user.".to_string());
        }
        let dest = model_dir.join(rel.replace('/', "\\"));
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create shard dir: {e}"))?;
        }
        let url = format!("https://huggingface.co/{repo_id}/resolve/main/{rel}");
        tracker.set_stage(format!("Downloading file {}/{total_files}: {rel}", idx + 1));
        download_file_with_progress(&url, &dest, tracker)?;
    }

    // Build safe auto-tuned llama.cpp config on the fly
    let ctx: u32 = if resolved.fits_vram && hw.vram_gb >= 15.0 {
        65_536
    } else if hw.vram_gb >= 8.0 && hw.ram_total_gb >= 12.0 {
        32_768
    } else {
        16_384
    };
    let cpu_moe: u32 = if resolved.fits_vram {
        0
    } else if hw.vram_gb >= 23.0 {
        12
    } else if hw.vram_gb >= 15.0 {
        26
    } else {
        34
    };
    let tune = LlamaTune {
        ctx,
        slots: 1,
        cpu_moe,
        ubatch: if hw.vram_gb >= 11.0 { 2048 } else { 1024 },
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
    let ctx_label = format!("{}k", ctx / 1024);
    let custom = CustomPreset {
        id: resolved.preset_id.clone(),
        name: resolved.display_name.clone(),
        ctx: ctx_label,
        port: 8090,
        engine: crate::presets::Engine::Llama,
        opencode_model: format!("local-llm/{}", resolved.model_alias),
        note: format!(
            "Auto-tuned llama.cpp GGUF ({:.1} GB, {}) from {}",
            resolved.total_gb,
            if resolved.fits_vram { "100% VRAM" } else { "MoE offload" },
            resolved.repo_id
        ),
        repo_id: resolved.repo_id,
        dir_name: resolved.dir_name,
        entry_file: resolved.entry_file,
        custom_path: None,
        model_alias: resolved.model_alias,
        llama_tune: Some(tune),
    };
    tracker.set_stage("Saving auto-generated preset to custom-presets.json...");
    upsert_custom_preset(root, custom)?;
    Ok(())
}

fn run_install_llama(root: &Path, cuda: &str, tracker: &JobTracker) -> Result<(), String> {
    let dl = root.join("_dl");
    let llama_dir = root.join("llama.cpp");
    fs::create_dir_all(&dl).map_err(|e| format!("create _dl: {e}"))?;
    fs::create_dir_all(&llama_dir).map_err(|e| format!("create llama.cpp: {e}"))?;
    let _ = ensure_api_key(root);

    let llama_url = format!(
        "https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/llama-{LLAMA_BUILD}-bin-win-cuda-{cuda}-x64.zip"
    );
    let cudart_url = format!(
        "https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/cudart-llama-bin-win-cuda-{cuda}-x64.zip"
    );

    let llama_zip = dl.join(format!("llama-{LLAMA_BUILD}-bin-win-cuda-{cuda}-x64.zip"));
    let cudart_zip = dl.join(format!("cudart-llama-bin-win-cuda-{cuda}-x64.zip"));

    download_file_with_progress(&llama_url, &llama_zip, tracker)?;
    download_file_with_progress(&cudart_url, &cudart_zip, tracker)?;

    tracker.set_stage("Extracting llama.cpp...");
    extract_zip(&llama_zip, &llama_dir)?;
    tracker.set_stage(format!("Extracting CUDA {cuda} runtime DLLs..."));
    extract_zip(&cudart_zip, &llama_dir)?;
    Ok(())
}

fn run_install_basalt(root: &Path, hw: &HardwareProfile, tracker: &JobTracker) -> Result<(), String> {
    let dl = root.join("_dl");
    let basalt_dir = root.join("basalt");
    let llama_dir = root.join("llama.cpp");
    fs::create_dir_all(&dl).map_err(|e| format!("create _dl: {e}"))?;
    fs::create_dir_all(&basalt_dir).map_err(|e| format!("create basalt: {e}"))?;
    fs::create_dir_all(&llama_dir).map_err(|e| format!("create llama.cpp: {e}"))?;
    let _ = ensure_api_key(root);

    // Ensure CUDA 13.5 runtime DLLs are present in <root>\llama.cpp
    if !llama_dir.join("cudart64_13.dll").exists() {
        let cudart_url = format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/cudart-llama-bin-win-cuda-13.5-x64.zip"
        );
        let cudart_zip = dl.join(format!("cudart-llama-bin-win-cuda-13.5-x64.zip"));
        download_file_with_progress(&cudart_url, &cudart_zip, tracker)?;
        tracker.set_stage("Extracting CUDA 13.5 runtime DLLs...");
        extract_zip(&cudart_zip, &llama_dir)?;
    }

    let (zip_name, basalt_url, label) = if hw.is_ada {
        let z = format!("basalt-{BASALT_ADA_VERSION}-windows-x64");
        let u = format!(
            "https://github.com/KurrynDev13/Basalt-Ada/releases/download/{BASALT_ADA_VERSION}/{z}.zip"
        );
        (z, u, "Basalt-Ada")
    } else {
        let z = format!("basalt-{BASALT_VERSION}-windows-x64");
        let u = format!(
            "https://github.com/jesdga95/basalt/releases/download/{BASALT_VERSION}/{z}.zip"
        );
        (z, u, "Basalt")
    };
    let basalt_zip = dl.join(format!("{zip_name}.zip"));
    download_file_with_progress(&basalt_url, &basalt_zip, tracker)?;

    tracker.set_stage(format!("Extracting {label} release..."));
    let tmp_extract = dl.join("_basalt_extract");
    let _ = fs::remove_dir_all(&tmp_extract);
    fs::create_dir_all(&tmp_extract).map_err(|e| format!("create extract dir: {e}"))?;
    extract_zip(&basalt_zip, &tmp_extract)?;
    let nested = tmp_extract.join(&zip_name);
    let src_dir = if nested.is_dir() { nested } else { tmp_extract.clone() };
    copy_dir_recursive(&src_dir, &basalt_dir)?;
    let _ = fs::remove_dir_all(&tmp_extract);

    // Create Python venv + install requirements
    let venv_py = basalt_dir.join(".venv").join("Scripts").join("python.exe");
    let reqs = basalt_dir.join("requirements.txt");
    if !venv_py.exists() {
        tracker.set_stage("Creating Python 3.12 venv for Basalt...");
        if hw.backends.has_uv {
            run_checked(
                "uv",
                &["venv", "--python", "3.12", &basalt_dir.join(".venv").to_string_lossy()],
                tracker,
            )?;
        } else if hw.backends.has_python {
            run_checked(
                "python",
                &["-m", "venv", &basalt_dir.join(".venv").to_string_lossy()],
                tracker,
            )?;
        } else {
            return Err("Python 3.12 or uv is required for Basalt. Install uv with: winget install -e --id astral-sh.uv".to_string());
        }
    }

    if reqs.exists() {
        tracker.set_stage("Installing Basalt Python dependencies...");
        if hw.backends.has_uv {
            run_checked(
                "uv",
                &[
                    "pip",
                    "install",
                    "--python",
                    &venv_py.to_string_lossy(),
                    "-r",
                    &reqs.to_string_lossy(),
                ],
                tracker,
            )?;
        } else {
            run_checked(
                &venv_py.to_string_lossy(),
                &["-m", "pip", "install", "-r", &reqs.to_string_lossy()],
                tracker,
            )?;
        }
    }

    // Write hardware-tuned Basalt config if missing
    if hw.is_ada {
        let ada_cfg = basalt_dir.join("basalt_config.ada.json");
        if !ada_cfg.exists() {
            tracker.set_stage("Writing hardware-tuned basalt_config.ada.json...");
            let cfg = generate_basalt_ada_config(hw.vram_gb, hw.ram_total_gb);
            fs::write(&ada_cfg, cfg).map_err(|e| format!("write basalt_config.ada.json: {e}"))?;
        }
    }
    let cfg_path = basalt_dir.join("basalt_config.json");
    if !cfg_path.exists() {
        tracker.set_stage("Writing hardware-tuned basalt_config.json...");
        let cfg = if hw.is_ada {
            generate_basalt_ada_config(hw.vram_gb, hw.ram_total_gb)
        } else {
            generate_basalt_config(hw.vram_gb, hw.ram_total_gb)
        };
        fs::write(&cfg_path, cfg).map_err(|e| format!("write basalt_config.json: {e}"))?;
    }
    Ok(())
}

fn run_download_model(
    model: &ModelRecommendation,
    root: &Path,
    tracker: &JobTracker,
) -> Result<(), String> {
    if let Some(free_gb) = query_disk_free_gb(root) {
        let needed = model.size_gb + 2.0;
        if free_gb < needed {
            return Err(format!(
                "Not enough free disk space in {}: need {:.1} GB (model {:.1} GB + 2 GB headroom), only {:.1} GB free.",
                root.display(), needed, model.size_gb, free_gb
            ));
        }
    }
    let model_dir = root.join("models").join(&model.dir_name);
    fs::create_dir_all(&model_dir).map_err(|e| format!("create model dir: {e}"))?;
    let _ = ensure_api_key(root);

    let total_files = model.files.len();
    for (idx, rel) in model.files.iter().enumerate() {
        if tracker.cancel.load(Ordering::SeqCst) {
            return Err("Download cancelled.".to_string());
        }
        let dest = model_dir.join(rel.replace('/', "\\"));
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create subdir: {e}"))?;
        }
        let url = format!("https://huggingface.co/{}/resolve/main/{}", model.hf_repo, rel);
        tracker.log(format!("File {}/{}: {rel}", idx + 1, total_files));
        download_file_with_progress(&url, &dest, tracker)?;
    }
    Ok(())
}

fn probe_content_length(url: &str) -> Option<u64> {
    let out = Command::new("curl.exe")
        .args(["-s", "-I", "-L", url])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut len: Option<u64> = None;
    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("content-length:") {
            if let Ok(v) = rest.trim().parse::<u64>() {
                len = Some(v);
            }
        }
    }
    len
}

fn download_file_with_progress(url: &str, dest: &Path, tracker: &JobTracker) -> Result<(), String> {
    let file_name = dest
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".to_string());

    if dest.exists() {
        let sz = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
        if sz > 0 {
            tracker.log(format!("Cached: {file_name} ({:.1} MB)", sz as f64 / 1_048_576.0));
            return Ok(());
        }
    }

    let part = PathBuf::from(format!("{}.part", dest.display()));
    let total = probe_content_length(url);
    tracker.set_stage(format!("Downloading {file_name}..."));

    let mut child = Command::new("curl.exe")
        .args(["-L", "--fail", "--retry", "3", "-C", "-", "-sS", "-o"])
        .arg(&part)
        .arg(url)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("spawn curl.exe: {e}"))?;

    *tracker.child_pid.lock().unwrap() = Some(child.id());

    loop {
        if tracker.cancel.load(Ordering::SeqCst) {
            let _ = child.kill();
            *tracker.child_pid.lock().unwrap() = None;
            return Err("Cancelled by user.".to_string());
        }
        let cur = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        tracker.set_progress(cur, total);
        match child.try_wait() {
            Ok(Some(status)) => {
                *tracker.child_pid.lock().unwrap() = None;
                if !status.success() {
                    let mut err_msg = String::new();
                    if let Some(mut stderr) = child.stderr.take() {
                        use std::io::Read;
                        let _ = stderr.read_to_string(&mut err_msg);
                    }
                    return Err(format!("Download failed ({file_name}): {}", err_msg.trim()));
                }
                break;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(350)),
            Err(e) => {
                *tracker.child_pid.lock().unwrap() = None;
                return Err(format!("wait curl.exe: {e}"));
            }
        }
    }

    fs::rename(&part, dest).map_err(|e| format!("finalize {file_name}: {e}"))?;
    let final_sz = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    tracker.set_progress(final_sz, Some(final_sz));
    tracker.log(format!("Downloaded {file_name} ({:.1} MB)", final_sz as f64 / 1_048_576.0));
    Ok(())
}

fn extract_zip(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let script = format!(
        "Expand-Archive -Force -LiteralPath '{}' -DestinationPath '{}'",
        zip_path.display().to_string().replace('\'', "''"),
        dest_dir.display().to_string().replace('\'', "''")
    );
    let shell = if crate::hardware::command_exists("pwsh") {
        "pwsh"
    } else {
        "powershell.exe"
    };
    let out = Command::new(shell)
        .args(["-NoProfile", "-Command", &script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("extract zip: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "Expand-Archive failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| e.to_string())?;
    for entry in fs::read_dir(src).map_err(|e| e.to_string())?.flatten() {
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else {
            fs::copy(&from, &to).map_err(|e| format!("copy {}: {e}", from.display()))?;
        }
    }
    Ok(())
}

fn run_checked(bin: &str, args: &[&str], tracker: &JobTracker) -> Result<(), String> {
    tracker.log(format!("> {bin} {}", args.join(" ")));
    let out = Command::new(bin)
        .args(args)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("run {bin}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!(
            "{bin} exited with error: {}",
            stderr.trim().chars().take(240).collect::<String>()
                + if stderr.trim().is_empty() { stdout.trim() } else { "" }
        ));
    }
    Ok(())
}

/// Generates a harness-agnostic setup prompt that the user can paste into any AI coding agent or
/// harness (OpenCode, Claude Code, Cline, Roo Code, Continue, Cursor, Aider, Zed, etc.) to
/// configure it for the local OpenAI-compatible server.
pub fn build_harness_prompt(
    root: &Path,
    lan_ip: Option<&str>,
    advice: &HardwareAdvice,
) -> String {
    let key_file = root.join("api-keys.txt").display().to_string();
    let lan_note = match lan_ip {
        Some(ip) => format!("http://{ip}:<port>/v1 (when started with LAN mode enabled)"),
        None => "http://<PC-LAN-IP>:<port>/v1 (when started with LAN mode enabled)".to_string(),
    };
    let mut model_lines = String::new();
    for m in &advice.models {
        let status = if m.installed { "installed" } else { "recommended" };
        let ctx_tokens = m
            .llama_tune
            .as_ref()
            .map(|t| t.ctx / t.slots.max(1))
            .unwrap_or(262_144);
        let extra = if m.id == "qwen4" && m.backend == "llama" {
            " | NOTE: llama.cpp Qwen4 rejects reasoning_effort=\"medium\"; pin to \"high\" (supported: low, high, xhigh)"
        } else {
            ""
        };
        model_lines.push_str(&format!(
            "- preset `{}` [{}]: backend={}, port={}, model_id=\"{}\", context={}, output_limit=32768, tools=true, reasoning={}{}\n",
            m.id, status, m.backend, m.port, m.model_alias, ctx_tokens, m.is_reasoning, extra
        ));
    }
    let default_line = advice
        .models
        .first()
        .map(|m| format!("port {} / model_id \"{}\"", m.port, m.model_alias))
        .unwrap_or_else(|| "port 8085 / model_id \"qwen4-35b-a3b\"".to_string());

    format!(
        "Configure my AI coding harness/client (whichever tool this session is running in: OpenCode, Cline, Roo Code, Continue, Aider, Zed, Claude Code, etc.) to use my local OpenAI-compatible LLM server managed by LLM Deck.\n\n\
Server details:\n\
- API format: OpenAI-compatible (`/v1/chat/completions`, `/v1/models`, unauthenticated `/health`)\n\
- Local URL (same PC): http://127.0.0.1:<port>/v1\n\
- LAN URL (from another machine on your network): {lan_note}\n\
- Auth: Bearer API key stored in `{key_file}` (required in LAN mode; optional on localhost). Read it from the file or reference it via your harness's file/env secret syntax - do not hardcode secrets in tracked git repos.\n\
- Only one model runs at a time on the GPU, so only the active model's port responds.\n\
- Default model: {default_line}\n\n\
Models for this hardware ({}):\n\
{model_lines}\n\
Instructions:\n\
1. Locate my harness's config file and back it up before editing.\n\
2. Add OpenAI-compatible provider entries for the models above without removing my existing providers, MCP servers, or unrelated settings.\n\
3. Set the default model to `{default_line}` and apply any model-specific notes (such as pinning `reasoning_effort` to `high` for llama.cpp Qwen4).\n\
4. Validate the updated config file syntax.\n\
5. Test connectivity against the currently running server (`GET /health` and `GET /v1/models` with the Bearer key) and report the result with the API key redacted.",
        advice.tier_summary
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{InstalledBackends, apply_nvidia_smi_line};
    use crate::recommend::build_advice;

    #[test]
    fn generates_harness_agnostic_prompt_with_models_and_qwen4_note() {
        let mut hw = HardwareProfile {
            cpu_logical_cores: 16,
            cpu_recommended_threads: 8,
            ram_total_gb: 32.0,
            ram_type: "DDR5".to_string(),
            ram_speed_mts: 6000,
            commit_limit_gb: 64.0,
            pagefile_ok: true,
            recommended_cuda: "13.5".to_string(),
            backends: InstalledBackends {
                has_uv: true,
                ..Default::default()
            },
            ..Default::default()
        };
        apply_nvidia_smi_line(&mut hw, "NVIDIA GeForce RTX 5070 Ti, 16303, 12.0, 621.47");
        let root = PathBuf::from(r"C:\LLM");
        let adv = build_advice(&hw, &root);
        let prompt = build_harness_prompt(&root, Some("192.0.2.10"), &adv);
        assert!(prompt.contains("OpenAI-compatible"));
        assert!(prompt.contains("192.0.2.10"));
        assert!(prompt.contains("reasoning_effort=\"medium\""));
        assert!(prompt.contains("qwen4-35b-a3b"));
    }
}
