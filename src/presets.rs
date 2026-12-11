use crate::recommend::LlamaTune;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

fn default_llama_engine() -> Engine {
    Engine::Llama
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomPreset {
    pub id: String,
    pub name: String,
    pub ctx: String,
    pub port: u16,
    #[serde(default = "default_llama_engine")]
    pub engine: Engine,
    pub opencode_model: String,
    pub note: String,
    pub repo_id: String,
    pub dir_name: String,
    pub entry_file: String,
    #[serde(default)]
    pub custom_path: Option<String>,
    pub model_alias: String,
    #[serde(default)]
    pub llama_tune: Option<LlamaTune>,
}

impl CustomPreset {
    pub fn resolved_model_path(&self, root: &Path) -> PathBuf {
        if let Some(ref p) = self.custom_path {
            if !p.trim().is_empty() {
                return PathBuf::from(p);
            }
        }
        root.join("models")
            .join(&self.dir_name)
            .join(self.entry_file.replace('/', "\\"))
    }
}

pub fn custom_presets_path(root: &Path) -> PathBuf {
    root.join("custom-presets.json")
}

pub fn load_custom_presets(root: &Path) -> Vec<CustomPreset> {
    fs::read_to_string(custom_presets_path(root))
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<CustomPreset>>(&s).ok())
        .unwrap_or_default()
}

pub fn find_custom_preset(root: &Path, id: &str) -> Option<CustomPreset> {
    load_custom_presets(root).into_iter().find(|p| p.id == id)
}

pub fn upsert_custom_preset(root: &Path, preset: CustomPreset) -> Result<(), String> {
    let mut list = load_custom_presets(root);
    if let Some(existing) = list.iter_mut().find(|p| p.id == preset.id) {
        *existing = preset;
    } else {
        list.push(preset);
    }
    let json = serde_json::to_string_pretty(&list).map_err(|e| format!("serialize custom presets: {e}"))?;
    fs::write(custom_presets_path(root), json).map_err(|e| format!("write custom-presets.json: {e}"))
}

pub fn remove_custom_preset(root: &Path, id: &str) -> Result<bool, String> {
    let mut list = load_custom_presets(root);
    let before = list.len();
    list.retain(|p| p.id != id);
    if list.len() == before {
        return Ok(false);
    }
    let json = serde_json::to_string_pretty(&list).map_err(|e| format!("serialize custom presets: {e}"))?;
    fs::write(custom_presets_path(root), json).map_err(|e| format!("write custom-presets.json: {e}"))?;
    Ok(true)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Engine {
    Basalt,
    Llama,
}

#[derive(Debug, Clone, Serialize)]
pub struct Preset {
    pub id: &'static str,
    pub name: &'static str,
    pub ctx: &'static str,
    pub port: u16,
    pub engine: Engine,
    pub supports_lan: bool,
    pub opencode_model: &'static str,
    pub script: &'static str,
    pub args: &'static [&'static str],
    pub note: &'static str,
}

pub const PRESETS: &[Preset] = &[
    Preset {
        id: "basalt",
        name: "Qwen4-35B-A3B NVFP4",
        ctx: "256k",
        port: 8085,
        engine: Engine::Basalt,
        supports_lan: true,
        opencode_model: "basalt-qwen4/qwen4-35b-a3b",
        script: "start-basalt.ps1",
        args: &[],
        note: "Basalt v0.7.3, int8 KV + DFlash 2 + Vision, ~296 t/s gen, ~13k t/s prefill",
    },
    Preset {
        id: "basalt-512k",
        name: "Qwen4-35B-A3B NVFP4",
        ctx: "512k",
        port: 8085,
        engine: Engine::Basalt,
        supports_lan: true,
        opencode_model: "basalt-qwen4/qwen4-35b-a3b",
        script: "start-basalt.ps1",
        args: &["-Ctx", "524288"],
        note: "Basalt v0.7.3, 512k context, int8 KV + DFlash 2 + Vision",
    },
    Preset {
        id: "basalt-mxfp8",
        name: "Qwen4-35B-A3B MXFP8",
        ctx: "256k",
        port: 8085,
        engine: Engine::Basalt,
        supports_lan: true,
        opencode_model: "basalt-qwen4/qwen4-35b-a3b-mxfp8",
        script: "start-basalt.ps1",
        args: &["-Mxfp8"],
        note: "Basalt v0.7.3, 8-bit MXFP8 + int8 KV + DFlash 2 + Vision (57.6 GiB)",
    },
    Preset {
        id: "basalt-ada-q5",
        name: "Qwen4-35B-A3B UD-Q5_K_XL (Ada)",
        ctx: "256k",
        port: 8085,
        engine: Engine::Basalt,
        supports_lan: true,
        opencode_model: "basalt-qwen4/qwen4-35b-a3b-ada",
        script: "",
        args: &[],
        note: "Basalt-Ada v0.7.2-ada.6 (RTX 40xx), UD-Q5_K_XL + int8 KV + DFlash 2 + Vision",
    },
    Preset {
        id: "qwen4",
        name: "Qwen4-35B-A3B UD-IQ4_XS",
        ctx: "2x96k",
        port: 8083,
        engine: Engine::Llama,
        supports_lan: true,
        opencode_model: "llamacpp-qwen4/qwen4-35b-a3b",
        script: "",
        args: &[],
        note: "llama.cpp MoE + engram (SSD), 2x96k slots, 64-68 t/s (DDR5)",
    },
    Preset {
        id: "27b",
        name: "Qwen3.8-27B IQ3_S",
        ctx: "64k",
        port: 8081,
        engine: Engine::Llama,
        supports_lan: true,
        opencode_model: "llamacpp-27b/qwen3.8-27b",
        script: "",
        args: &[],
        note: "Dense 27B (11.2 GB), fits 100% in 16 GB VRAM, 52-58 t/s",
    },
    Preset {
        id: "gemma4-26b",
        name: "Gemma 4 26B-A4B UD-IQ4_XS",
        ctx: "64k",
        port: 8086,
        engine: Engine::Llama,
        supports_lan: true,
        opencode_model: "llamacpp-gemma4-26b/gemma-4-26b-a4b",
        script: "",
        args: &[],
        note: "Fast 26B MoE (4B active), 12.7 GB, fits 100% in 16 GB VRAM",
    },
    Preset {
        id: "gemma4-12b",
        name: "Gemma 4 12B-it Q4_K_M",
        ctx: "64k",
        port: 8087,
        engine: Engine::Llama,
        supports_lan: true,
        opencode_model: "llamacpp-gemma4-12b/gemma-4-12b-it",
        script: "",
        args: &[],
        note: "Dense 12B (6.6 GB), fits 10-12 GB VRAM with long context",
    },
    Preset {
        id: "qwen35-9b",
        name: "Qwen3.5-9B Q4_K_M",
        ctx: "32k",
        port: 8088,
        engine: Engine::Llama,
        supports_lan: true,
        opencode_model: "llamacpp-qwen35-9b/qwen3.5-9b",
        script: "",
        args: &[],
        note: "Top 8-9B coding & reasoning model (5.3 GB), fits 8 GB VRAM",
    },
    Preset {
        id: "qwen35-4b",
        name: "Qwen3.5-4B Q4_K_M",
        ctx: "32k",
        port: 8089,
        engine: Engine::Llama,
        supports_lan: true,
        opencode_model: "llamacpp-qwen35-4b/qwen3.5-4b",
        script: "",
        args: &[],
        note: "Compact 4B model (2.6 GB), fits 4-6 GB VRAM & 8 GB RAM laptops",
    },
];

pub fn find_preset(id: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn preset_ids_are_unique_and_lookup_works() {
        let mut seen = HashSet::new();
        for p in PRESETS {
            assert!(seen.insert(p.id), "duplicate preset id: {}", p.id);
            assert_eq!(find_preset(p.id).unwrap().port, p.port);
        }
        assert!(find_preset("does-not-exist").is_none());
    }

    #[test]
    fn basalt_and_coder_capabilities() {
        let b = find_preset("basalt").unwrap();
        assert_eq!(b.engine, Engine::Basalt);
        assert_eq!(b.port, 8085);
        assert!(b.supports_lan);

        let mxfp8 = find_preset("basalt-mxfp8").unwrap();
        assert_eq!(mxfp8.engine, Engine::Basalt);
        assert_eq!(mxfp8.port, 8085);
        assert!(mxfp8.supports_lan);

        let g12 = find_preset("gemma4-12b").unwrap();
        assert_eq!(g12.port, 8087);
        assert!(g12.supports_lan);
    }
}
