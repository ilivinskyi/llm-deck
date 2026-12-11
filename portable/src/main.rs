#![windows_subsystem = "windows"]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const APP_EXE: &[u8] = include_bytes!("../../target/release/llm-deck.exe");
const WEBVIEW_DLL: &[u8] = include_bytes!("../../target/release/WebView2Loader.dll");
const VERSION: &str = env!("CARGO_PKG_VERSION");

fn write_if_needed(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Ok(meta) = fs::metadata(path) {
        if meta.len() == bytes.len() as u64 {
            return Ok(());
        }
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes)?;
    let _ = fs::remove_file(path);
    fs::rename(&tmp, path)?;
    Ok(())
}

fn runtime_dir() -> PathBuf {
    let base = env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir());
    base.join("LLMDeck").join(format!("portable-{VERSION}"))
}

fn main() {
    let dir = runtime_dir();
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let exe_path = dir.join("llm-deck.exe");
    let dll_path = dir.join("WebView2Loader.dll");

    // If llm-deck.exe is already running from this folder, write_if_needed skips overwriting
    // when sizes match, and spawning it triggers single-instance window focus!
    let _ = write_if_needed(&dll_path, WEBVIEW_DLL);
    let _ = write_if_needed(&exe_path, APP_EXE);

    let args: Vec<String> = env::args().skip(1).collect();
    let _ = Command::new(&exe_path)
        .args(&args)
        .current_dir(&dir)
        .spawn();
}
