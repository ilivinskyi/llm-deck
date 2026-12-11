use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let root_dir = manifest_dir.parent().expect("repo root");
    let assets_dir = root_dir.join("assets");
    let rc_path = assets_dir.join("app.rc");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    println!("cargo:rerun-if-changed={}", rc_path.display());
    println!("cargo:rerun-if-changed={}", root_dir.join("target/release/llm-deck.exe").display());
    println!("cargo:rerun-if-changed={}", root_dir.join("target/release/WebView2Loader.dll").display());

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") && rc_path.exists() {
        let obj_path = out_dir.join("app_res.o");
        if let Ok(st) = Command::new("windres")
            .arg(&rc_path)
            .arg("-O")
            .arg("coff")
            .arg("-o")
            .arg(&obj_path)
            .current_dir(&assets_dir)
            .status()
        {
            if st.success() {
                println!("cargo:rustc-link-arg={}", obj_path.display());
            }
        }
    }
}
