use crate::telemetry::CREATE_NO_WINDOW;
use serde::{Deserialize, Serialize};
use std::fs;
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppSettings {
    pub llm_root: String,
    pub default_lan: bool,
    pub close_to_tray: bool,
    pub auto_start: bool,
    #[serde(default)]
    pub root_configured: bool,
}

impl Default for AppSettings {
    fn default() -> Self {
        let llm_root = std::env::var("LLM_ROOT").unwrap_or_else(|_| {
            std::env::var("LOCALAPPDATA")
                .map(|p| format!(r"{p}\LLMDeck\runtime"))
                .unwrap_or_else(|_| r"C:\LLM".to_string())
        });
        Self {
            llm_root,
            default_lan: true,
            close_to_tray: false,
            auto_start: query_autostart(),
            root_configured: false,
        }
    }
}

pub fn settings_path() -> PathBuf {
    let base = std::env::var("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    base.join("LLMDeck").join("settings.json")
}

pub fn load_settings() -> AppSettings {
    let mut cfg = fs::read_to_string(settings_path())
        .ok()
        .and_then(|s| serde_json::from_str::<AppSettings>(&s).ok())
        .unwrap_or_default();
    if cfg.llm_root.trim().is_empty() {
        cfg.llm_root = AppSettings::default().llm_root;
    }
    cfg.auto_start = query_autostart();
    cfg
}

pub fn save_settings(cfg: &AppSettings) -> Result<(), String> {
    let path = settings_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create settings dir: {e}"))?;
    }
    let json = serde_json::to_string_pretty(cfg).map_err(|e| e.to_string())?;
    fs::write(&path, json).map_err(|e| format!("write settings: {e}"))?;
    apply_autostart(cfg.auto_start)?;
    Ok(())
}

const RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
const RUN_VALUE: &str = "LLMDeck";

pub fn query_autostart() -> bool {
    Command::new("reg")
        .args(["query", RUN_KEY, "/v", RUN_VALUE])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

pub fn apply_autostart(enable: bool) -> Result<(), String> {
    if enable {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let quoted = format!("\"{}\"", exe.display());
        let out = Command::new("reg")
            .args([
                "add", RUN_KEY, "/v", RUN_VALUE, "/t", "REG_SZ", "/d", &quoted, "/f",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|e| format!("reg add: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
    } else {
        let _ = Command::new("reg")
            .args(["delete", RUN_KEY, "/v", RUN_VALUE, "/f"])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
    }
    Ok(())
}
