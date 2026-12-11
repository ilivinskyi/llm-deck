use crate::hardware::HardwareProfile;
use crate::presets::{CustomPreset, Engine};
use crate::recommend::LlamaTune;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Debug, Clone, Default)]
pub struct GgufMeta {
    pub name: Option<String>,
    pub architecture: Option<String>,
    pub context_length: Option<u32>,
    pub expert_count: Option<u32>,
    pub block_count: Option<u32>,
}

/// Read key metadata fields from a GGUF v2/v3 file header without loading tensors.
pub fn read_gguf_metadata(path: &Path) -> Result<GgufMeta, String> {
    let f = File::open(path).map_err(|e| format!("open gguf: {e}"))?;
    let mut r = BufReader::new(f);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
    if &magic != b"GGUF" {
        return Err("Not a valid GGUF file (missing GGUF magic header).".to_string());
    }

    let version = read_u32(&mut r)?;
    if !(2..=3).contains(&version) {
        return Err(format!("Unsupported GGUF version {version}."));
    }
    let _tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?.min(4096);

    let mut meta = GgufMeta::default();
    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r)?;
        let vtype = read_u32(&mut r)?;
        match key.as_str() {
            "general.name" if vtype == 8 => {
                meta.name = Some(read_gguf_string(&mut r)?);
            }
            "general.architecture" if vtype == 8 => {
                meta.architecture = Some(read_gguf_string(&mut r)?);
            }
            k if k.ends_with(".context_length") => {
                if let Some(n) = read_int_value(&mut r, vtype)? {
                    meta.context_length = Some(n as u32);
                }
            }
            k if k.ends_with(".expert_count") => {
                if let Some(n) = read_int_value(&mut r, vtype)? {
                    meta.expert_count = Some(n as u32);
                }
            }
            k if k.ends_with(".block_count") => {
                if let Some(n) = read_int_value(&mut r, vtype)? {
                    meta.block_count = Some(n as u32);
                }
            }
            _ => {
                skip_gguf_value(&mut r, vtype)?;
            }
        }
    }
    Ok(meta)
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("gguf eof: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("gguf eof: {e}"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    if len > 1024 * 1024 {
        return Err("GGUF string too large".to_string());
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| format!("gguf str eof: {e}"))?;
    Ok(String::from_utf8_lossy(&buf).to_string())
}

fn read_int_value<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<Option<u64>, String> {
    match vtype {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Some(b[0] as u64))
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Some(b[0] as i8 as u64))
        }
        2 | 3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Some(u16::from_le_bytes(b) as u64))
        }
        4 | 5 => Ok(Some(read_u32(r)? as u64)),
        10 | 11 => Ok(Some(read_u64(r)?)),
        _ => {
            skip_gguf_value(r, vtype)?;
            Ok(None)
        }
    }
}

fn scalar_size(vtype: u32) -> Option<i64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<(), String> {
    if let Some(sz) = scalar_size(vtype) {
        r.seek(SeekFrom::Current(sz)).map_err(|e| e.to_string())?;
        return Ok(());
    }
    match vtype {
        8 => {
            let len = read_u64(r)? as i64;
            r.seek(SeekFrom::Current(len)).map_err(|e| e.to_string())?;
            Ok(())
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if let Some(sz) = scalar_size(elem_type) {
                r.seek(SeekFrom::Current(sz * count as i64))
                    .map_err(|e| e.to_string())?;
            } else {
                for _ in 0..count {
                    skip_gguf_value(r, elem_type)?;
                }
            }
            Ok(())
        }
        other => Err(format!("Unknown GGUF value type {other}")),
    }
}

/// Compute total model size in GiB, summing sibling shards if the file is a split GGUF (-00001-of-0000N).
pub fn total_model_size_gb(entry_path: &Path) -> f64 {
    let fname = entry_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let mut total_bytes: u64 = fs::metadata(entry_path).map(|m| m.len()).unwrap_or(0);
    if let Some(idx) = fname.find("-00001-of-") {
        let prefix = &fname[..idx];
        if let Some(parent) = entry_path.parent() {
            if let Ok(rd) = fs::read_dir(parent) {
                let mut sum = 0u64;
                for e in rd.flatten() {
                    let n = e.file_name().to_string_lossy().to_string();
                    if n.starts_with(prefix) && n.ends_with(".gguf") {
                        sum += e.metadata().map(|m| m.len()).unwrap_or(0);
                    }
                }
                if sum > 0 {
                    total_bytes = sum;
                }
            }
        }
    }
    ((total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 10.0).round() / 10.0
}

/// Inspect a local .gguf or .basalt file and synthesize a hardware-tuned CustomPreset.
pub fn build_imported_preset(
    file_path: &Path,
    hw: &HardwareProfile,
) -> Result<(CustomPreset, String), String> {
    if !file_path.is_file() {
        return Err(format!("File not found: {}", file_path.display()));
    }
    let ext = file_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let stem = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("imported-model");
    let clean_stem = stem
        .find("-00001-of-")
        .map(|i| &stem[..i])
        .unwrap_or(stem);
    let slug: String = clean_stem
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    let size_gb = total_model_size_gb(file_path);

    if ext == "basalt" {
        let preset_id = format!("local-{slug}");
        let preset = CustomPreset {
            id: preset_id.clone(),
            name: clean_stem.to_string(),
            ctx: "256k".to_string(),
            port: 8085,
            engine: Engine::Basalt,
            opencode_model: format!("basalt-qwen4/{slug}"),
            note: format!("Imported local .basalt pack ({size_gb:.1} GB)"),
            repo_id: "local-import".to_string(),
            dir_name: String::new(),
            entry_file: String::new(),
            custom_path: Some(file_path.display().to_string()),
            model_alias: slug,
            llama_tune: None,
        };
        return Ok((
            preset,
            format!("Imported .basalt pack '{clean_stem}' ({size_gb:.1} GB)"),
        ));
    }

    if ext != "gguf" {
        return Err("Only .gguf and .basalt model files can be imported.".to_string());
    }

    let meta = read_gguf_metadata(file_path).unwrap_or_default();
    let arch = meta.architecture.as_deref().unwrap_or("unknown");
    let display_name = meta
        .name
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| clean_stem.to_string());
    let is_moe = meta.expert_count.unwrap_or(0) > 0
        || arch.to_ascii_lowercase().contains("moe")
        || clean_stem.to_ascii_uppercase().contains("-A3B")
        || clean_stem.to_ascii_uppercase().contains("-A4B");

    let fits_vram = hw.gpu_present && (size_gb + 1.8 <= hw.vram_gb);
    let native_ctx = meta.context_length.unwrap_or(65_536);
    let max_safe_ctx: u32 = if fits_vram && hw.vram_gb >= 15.0 {
        65_536
    } else if hw.vram_gb >= 8.0 && hw.ram_total_gb >= 12.0 {
        32_768
    } else {
        16_384
    };
    let ctx = native_ctx.min(max_safe_ctx).max(8_192);
    let cpu_moe: u32 = if fits_vram || !is_moe {
        0
    } else if hw.vram_gb >= 23.0 {
        12
    } else if hw.vram_gb >= 15.0 {
        26
    } else {
        34
    };

    // Architecture-aware sampling defaults
    let arch_l = arch.to_ascii_lowercase();
    let (temp, top_k) = if arch_l.contains("qwen") {
        (0.7, 20)
    } else if arch_l.contains("gemma") {
        (0.7, 64)
    } else if arch_l.contains("mistral") || clean_stem.to_ascii_lowercase().contains("devstral") {
        (0.15, 40)
    } else {
        (0.7, 40)
    };

    let tune = LlamaTune {
        ctx,
        slots: 1,
        cpu_moe,
        ubatch: if hw.vram_gb >= 11.0 { 2048 } else { 1024 },
        kv_type: "q8_0".to_string(),
        flash_attn: !hw.is_pascal,
        temp,
        top_p: 0.95,
        top_k,
        min_p: 0.0,
        presence_penalty: 0.0,
        repeat_penalty: 1.0,
        lazy_mode: false,
        tensor_overrides: vec![],
    };

    let fit_desc = if fits_vram {
        "100% VRAM"
    } else if is_moe {
        "MoE CPU offload"
    } else {
        "partial offload"
    };
    let preset = CustomPreset {
        id: format!("local-{slug}"),
        name: display_name.clone(),
        ctx: format!("{}k", ctx / 1024),
        port: 8090,
        engine: Engine::Llama,
        opencode_model: format!("local-llm/{slug}"),
        note: format!("Imported GGUF ({arch}, {size_gb:.1} GB, {fit_desc})"),
        repo_id: "local-import".to_string(),
        dir_name: String::new(),
        entry_file: String::new(),
        custom_path: Some(file_path.display().to_string()),
        model_alias: slug,
        llama_tune: Some(tune),
    };
    let summary = format!(
        "Imported '{display_name}' (arch={arch}{}, {size_gb:.1} GB, ctx={}k, {fit_desc})",
        if is_moe { ", MoE" } else { "" },
        ctx / 1024
    );
    Ok((preset, summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::apply_nvidia_smi_line;
    use std::io::Write;

    fn write_test_gguf(path: &Path, name: &str, arch: &str, ctx: u32, experts: u32) {
        let mut f = File::create(path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap(); // version 3
        f.write_all(&0u64.to_le_bytes()).unwrap(); // 0 tensors
        f.write_all(&4u64.to_le_bytes()).unwrap(); // 4 kv pairs

        let write_str = |f: &mut File, s: &str| {
            f.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
            f.write_all(s.as_bytes()).unwrap();
        };
        write_str(&mut f, "general.name");
        f.write_all(&8u32.to_le_bytes()).unwrap();
        write_str(&mut f, name);

        write_str(&mut f, "general.architecture");
        f.write_all(&8u32.to_le_bytes()).unwrap();
        write_str(&mut f, arch);

        write_str(&mut f, &format!("{arch}.context_length"));
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&ctx.to_le_bytes()).unwrap();

        write_str(&mut f, &format!("{arch}.expert_count"));
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&experts.to_le_bytes()).unwrap();
    }

    #[test]
    fn reads_gguf_header_and_builds_preset() {
        let tmp = std::env::temp_dir().join("llm_deck_test_import.gguf");
        write_test_gguf(&tmp, "Qwen3.5-9B Test", "qwen3", 131_072, 0);
        let meta = read_gguf_metadata(&tmp).unwrap();
        assert_eq!(meta.name.as_deref(), Some("Qwen3.5-9B Test"));
        assert_eq!(meta.architecture.as_deref(), Some("qwen3"));
        assert_eq!(meta.context_length, Some(131_072));
        assert_eq!(meta.expert_count, Some(0));

        let mut hw = HardwareProfile {
            ram_total_gb: 32.0,
            ..Default::default()
        };
        apply_nvidia_smi_line(&mut hw, "NVIDIA GeForce RTX 4070, 12282, 8.9, 576.02");
        let (preset, summary) = build_imported_preset(&tmp, &hw).unwrap();
        assert_eq!(preset.name, "Qwen3.5-9B Test");
        assert_eq!(preset.engine, Engine::Llama);
        assert_eq!(preset.llama_tune.as_ref().unwrap().ctx, 32_768);
        assert!(summary.contains("qwen3"));
        let _ = fs::remove_file(&tmp);
    }
}
