use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/app.rc");
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=assets/icon-32.rgba");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    // 1. Compile Windows resource file (app icon + version metadata) using windres if available.
    embed_windows_resources(&out_dir);

    // 2. On x86_64-pc-windows-gnu, webview2-com-sys links dynamically against WebView2Loader.dll.
    // Copy x64\WebView2Loader.dll next to the built exe so it launches cleanly outside `cargo run`.
    let Some(build_dir) = out_dir.ancestors().nth(3) else {
        return;
    };
    let Some(profile_dir) = build_dir.parent() else {
        return;
    };
    if let Some(dll) = find_webview2_loader(build_dir) {
        let dest = profile_dir.join("WebView2Loader.dll");
        let _ = fs::copy(&dll, &dest);
    }
}

fn embed_windows_resources(out_dir: &Path) {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let rc_path = manifest_dir.join("assets").join("app.rc");
    if !rc_path.exists() {
        return;
    }
    let obj_path = out_dir.join("app_res.o");
    let status = Command::new("windres")
        .arg(&rc_path)
        .arg("-O")
        .arg("coff")
        .arg("-o")
        .arg(&obj_path)
        .current_dir(manifest_dir.join("assets"))
        .status();
    if let Ok(st) = status {
        if st.success() {
            println!("cargo:rustc-link-arg={}", obj_path.display());
        }
    }
}

fn find_webview2_loader(dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name()?.to_string_lossy();
            if name.starts_with("webview2-com-sys") {
                if let Some(found) = find_x64_dll(&path) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn find_x64_dll(dir: &Path) -> Option<PathBuf> {
    let direct = dir.join("out").join("x64").join("WebView2Loader.dll");
    if direct.exists() {
        return Some(direct);
    }
    for entry in fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let candidate = path.join("out").join("x64").join("WebView2Loader.dll");
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    None
}
