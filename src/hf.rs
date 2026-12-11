use crate::hardware::HardwareProfile;
use crate::telemetry::CREATE_NO_WINDOW;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::os::windows::process::CommandExt;
use std::process::Command;

#[derive(Debug, Clone, Serialize)]
pub struct ResolvedHfGguf {
    pub repo_id: String,
    pub preset_id: String,
    pub display_name: String,
    pub model_alias: String,
    pub dir_name: String,
    pub quant_label: String,
    pub files: Vec<String>,
    pub entry_file: String,
    pub total_gb: f64,
    pub is_moe: bool,
    pub fits_vram: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfPopularModel {
    pub repo_id: String,
    pub author: String,
    pub downloads: u64,
    pub likes: u64,
    pub params_b: Option<f64>,
    pub is_moe: bool,
    pub est_q4_gb: Option<f64>,
    pub fit: String, // "fits_vram" | "fits_offload" | "too_large" | "unknown"
    pub fit_note: String,
    pub url: String,
}

pub fn fetch_popular_models(
    hw: &HardwareProfile,
    author: &str,
) -> Result<Vec<HfPopularModel>, String> {
    let safe_author = match author {
        "lmstudio-community" => "lmstudio-community",
        _ => "unsloth",
    };
    let url = format!(
        "https://huggingface.co/api/models?author={safe_author}&filter=gguf&sort=downloads&direction=-1&limit=20"
    );
    let out = Command::new("curl.exe")
        .args(["-sS", "-L", "--max-time", "12", &url])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("curl.exe failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "Hugging Face API error: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let body = String::from_utf8_lossy(&out.stdout);
    parse_hf_models_json(&body, hw)
}

pub(crate) fn parse_hf_models_json(
    body: &str,
    hw: &HardwareProfile,
) -> Result<Vec<HfPopularModel>, String> {
    let items: Vec<Value> =
        serde_json::from_str(body).map_err(|e| format!("invalid HF JSON: {e}"))?;
    let mut out = Vec::new();
    for item in items {
        let Some(repo_id) = item.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        if is_non_chat_repo(repo_id) {
            continue;
        }
        let author = repo_id.split('/').next().unwrap_or("").to_string();
        let downloads = item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
        let likes = item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
        let (params_b, is_moe) = parse_param_size(repo_id);
        let est_q4_gb = params_b.map(|b| ((b * 0.62) * 10.0).round() / 10.0);
        let (fit, fit_note) = evaluate_fit(est_q4_gb, is_moe, hw);

        out.push(HfPopularModel {
            url: format!("https://huggingface.co/{repo_id}"),
            repo_id: repo_id.to_string(),
            author,
            downloads,
            likes,
            params_b,
            is_moe,
            est_q4_gb,
            fit: fit.to_string(),
            fit_note,
        });
    }
    Ok(out)
}

fn is_non_chat_repo(id: &str) -> bool {
    let l = id.to_lowercase();
    l.contains("-image") || l.contains("flux") || l.contains("whisper") || l.contains("embed") || l.contains("rerank") || l.contains("-tts")
}

/// Extract approximate total parameter count (in billions) and MoE indicator from a repo name.
/// Examples: "Qwen4-35B-A3B-GGUF" -> (Some(35.0), true), "gemma-4-12b-it-GGUF" -> (Some(12.0), false),
/// "gemma-4-E4B-it-GGUF" -> (Some(4.0), false).
pub(crate) fn parse_param_size(repo_id: &str) -> (Option<f64>, bool) {
    let name = repo_id.split('/').last().unwrap_or(repo_id);
    let upper = name.to_uppercase();
    let is_moe = upper.contains("-A3B")
        || upper.contains("-A4B")
        || upper.contains("-A2B")
        || upper.contains("-A6B")
        || upper.contains("MOE")
        || upper.contains("FLASH-NEXT");

    for token in upper.split(['-', '_', '.']) {
        let t = token.trim_start_matches('E');
        if let Some(num) = t.strip_suffix('B') {
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit() || c == '.') {
                if let Ok(val) = num.parse::<f64>() {
                    if (0.5..=500.0).contains(&val) {
                        return (Some(val), is_moe);
                    }
                }
            }
        }
    }
    (None, is_moe)
}

fn evaluate_fit(est_q4_gb: Option<f64>, is_moe: bool, hw: &HardwareProfile) -> (&'static str, String) {
    let Some(size_gb) = est_q4_gb else {
        return ("unknown", "Check quant sizes on Hugging Face".to_string());
    };
    // Need ~1.8 GB VRAM headroom for KV cache + compute buffers
    if hw.gpu_present && size_gb + 1.8 <= hw.vram_gb {
        return (
            "fits_vram",
            format!("~{size_gb:.1} GB Q4 fits 100% in your {:.0} GB VRAM", hw.vram_gb),
        );
    }
    if is_moe && hw.gpu_present && hw.vram_gb >= 8.0 && hw.ram_total_gb >= size_gb + 6.0 {
        let bw = if hw.ram_type.contains("DDR4") {
            "DDR4 offload (slower)"
        } else {
            "DDR5 offload"
        };
        return (
            "fits_offload",
            format!("~{size_gb:.1} GB MoE fits via CPU expert offload ({bw})"),
        );
    }
    if hw.gpu_present && size_gb <= hw.vram_gb + 2.0 {
        return (
            "fits_offload",
            format!("~{size_gb:.1} GB Q4 is tight - use IQ3_S/IQ4_XS quant to fit VRAM"),
        );
    }
    (
        "too_large",
        format!(
            "~{size_gb:.1} GB Q4 exceeds your {:.0} GB VRAM / {:.0} GB RAM",
            hw.vram_gb, hw.ram_total_gb
        ),
    )
}

pub fn resolve_best_gguf(repo_id: &str, hw: &HardwareProfile) -> Result<ResolvedHfGguf, String> {
    if !repo_id.contains('/') || repo_id.contains("..") || repo_id.contains('\\') {
        return Err(format!("Invalid Hugging Face repo ID: {repo_id}"));
    }
    let url = format!("https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true");
    let out = Command::new("curl.exe")
        .args(["-sS", "-L", "--max-time", "15", &url])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("curl.exe failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "Hugging Face tree API error: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let body = String::from_utf8_lossy(&out.stdout);
    select_best_gguf_from_tree(repo_id, &body, hw)
}

pub(crate) fn select_best_gguf_from_tree(
    repo_id: &str,
    body: &str,
    hw: &HardwareProfile,
) -> Result<ResolvedHfGguf, String> {
    let items: Vec<Value> =
        serde_json::from_str(body).map_err(|e| format!("invalid HF tree JSON: {e}"))?;
    let (_, is_moe) = parse_param_size(repo_id);

    // Group .gguf files by quant group (handles single files and -00001-of-0000N shards).
    let mut groups: BTreeMap<String, (Vec<String>, u64)> = BTreeMap::new();
    for item in items {
        let Some(path) = item.get("path").and_then(|v| v.as_str()) else {
            continue;
        };
        let lower = path.to_ascii_lowercase();
        if !lower.ends_with(".gguf")
            || lower.contains("mmproj")
            || lower.contains("imatrix")
            || lower.contains("draft")
        {
            continue;
        }
        let size = item
            .get("lfs")
            .and_then(|l| l.get("size"))
            .and_then(|v| v.as_u64())
            .or_else(|| item.get("size").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        if size == 0 {
            continue;
        }
        let key = gguf_group_key(path);
        let entry = groups.entry(key).or_insert_with(|| (Vec::new(), 0));
        entry.0.push(path.to_string());
        entry.1 += size;
    }

    if groups.is_empty() {
        return Err(format!("No downloadable .gguf files found in {repo_id}."));
    }

    let mut smallest_gb = f64::MAX;
    let mut best: Option<(i32, String, Vec<String>, f64, bool)> = None;

    for (key, (mut files, total_bytes)) in groups {
        files.sort();
        let total_gb = ((total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 10.0).round() / 10.0;
        if total_gb < smallest_gb {
            smallest_gb = total_gb;
        }
        let fits_vram = hw.gpu_present && (total_gb + 1.8 <= hw.vram_gb);
        let fits_offload = is_moe
            && hw.gpu_present
            && hw.vram_gb >= 8.0
            && hw.ram_total_gb >= 24.0
            && (total_gb <= hw.vram_gb + hw.ram_total_gb - 12.0);
        if !fits_vram && !fits_offload {
            continue;
        }
        let q_rank = quant_priority(&key);
        // Strongly prefer 100%-in-VRAM quants, then highest-priority quant label.
        let score = (if fits_vram { 1000 } else { 0 }) + q_rank;
        if best.as_ref().is_none_or(|b| score > b.0) {
            best = Some((score, key, files, total_gb, fits_vram));
        }
    }

    let Some((_, quant_label, files, total_gb, fits_vram)) = best else {
        return Err(format!(
            "No GGUF quant in {repo_id} fits your {:.0} GB VRAM / {:.0} GB RAM (smallest quant is {:.1} GB).",
            hw.vram_gb, hw.ram_total_gb, smallest_gb
        ));
    };

    let raw_name = repo_id
        .split('/')
        .last()
        .unwrap_or(repo_id)
        .trim_end_matches("-GGUF")
        .trim_end_matches("-gguf");
    let slug: String = raw_name
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let slug = slug.trim_matches('-').to_string();
    let entry_file = files[0].clone();

    Ok(ResolvedHfGguf {
        repo_id: repo_id.to_string(),
        preset_id: format!("hf-{slug}"),
        display_name: format!("{raw_name} {quant_label}"),
        model_alias: slug.clone(),
        dir_name: raw_name.to_string(),
        quant_label,
        files,
        entry_file,
        total_gb,
        is_moe,
        fits_vram,
    })
}

fn gguf_group_key(path: &str) -> String {
    let fname = path.rsplit('/').next().unwrap_or(path);
    let stem = fname.strip_suffix(".gguf").unwrap_or(fname);
    // Strip shard suffix like -00001-of-00002
    let base = if let Some(idx) = stem.find("-000") {
        &stem[..idx]
    } else {
        stem
    };
    let upper = base.to_ascii_uppercase();
    for tag in [
        "UD-Q4_K_XL",
        "UD-IQ4_XS",
        "UD-Q3_K_XL",
        "UD-IQ3_S",
        "UD-Q5_K_XL",
        "UD-Q6_K_XL",
        "Q4_K_M",
        "Q4_K_S",
        "IQ4_XS",
        "IQ4_NL",
        "Q5_K_M",
        "Q5_K_S",
        "Q3_K_XL",
        "Q3_K_M",
        "Q3_K_L",
        "IQ3_S",
        "IQ3_XXS",
        "Q6_K",
        "Q8_0",
        "BF16",
        "F16",
    ] {
        if upper.contains(tag) {
            return tag.to_string();
        }
    }
    base.to_string()
}

fn quant_priority(label: &str) -> i32 {
    match label {
        "UD-Q4_K_XL" => 100,
        "Q4_K_M" => 95,
        "UD-IQ4_XS" => 90,
        "Q4_K_S" => 85,
        "IQ4_NL" => 82,
        "IQ4_XS" => 80,
        "Q5_K_M" => 78,
        "UD-Q5_K_XL" => 76,
        "Q5_K_S" => 74,
        "UD-Q3_K_XL" => 70,
        "Q3_K_XL" => 68,
        "Q3_K_M" => 65,
        "UD-IQ3_S" => 62,
        "IQ3_S" => 60,
        "Q6_K" => 55,
        "Q8_0" => 50,
        "IQ3_XXS" => 40,
        "BF16" | "F16" => 10,
        _ => 30,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::apply_nvidia_smi_line;

    #[test]
    fn parses_param_sizes_and_filters_image_models() {
        assert_eq!(parse_param_size("unsloth/Qwen4-35B-A3B-GGUF"), (Some(35.0), true));
        assert_eq!(parse_param_size("unsloth/gemma-4-12b-it-GGUF"), (Some(12.0), false));
        assert_eq!(parse_param_size("lmstudio-community/gemma-4-E4B-it-GGUF"), (Some(4.0), false));
        assert!(is_non_chat_repo("unsloth/Qwen-Image-2.1-Turbo-GGUF"));
    }

    #[test]
    fn classifies_fit_for_8gb_vram_16gb_ram() {
        let mut hw = HardwareProfile {
            ram_total_gb: 16.0,
            ram_type: "DDR4".to_string(),
            ..Default::default()
        };
        apply_nvidia_smi_line(&mut hw, "NVIDIA GeForce RTX 4060, 8188, 8.9, 576.02");
        let sample = r#"[
            {"id":"unsloth/Qwen3.5-9B-GGUF","downloads":2774266,"likes":1159},
            {"id":"unsloth/Qwen4-35B-A3B-GGUF","downloads":14430809,"likes":2308},
            {"id":"unsloth/Qwen-Image-2.1-GGUF","downloads":1331593,"likes":487}
        ]"#;
        let list = parse_hf_models_json(sample, &hw).unwrap();
        assert_eq!(list.len(), 2); // image model filtered out
        assert_eq!(list[0].fit, "fits_vram");
        assert_eq!(list[1].fit, "too_large");
    }

    #[test]
    fn selects_best_fitting_quant_and_blocks_oversized_repo() {
        let mut hw = HardwareProfile {
            ram_total_gb: 16.0,
            ram_type: "DDR4".to_string(),
            ..Default::default()
        };
        apply_nvidia_smi_line(&mut hw, "NVIDIA GeForce RTX 4060, 8188, 8.9, 576.02");
        let tree = r#"[
            {"path":"Qwen3.5-9B-Q8_0.gguf","size":10200000000},
            {"path":"Qwen3.5-9B-Q4_K_M.gguf","size":5690000000},
            {"path":"Qwen3.5-9B-IQ3_S.gguf","size":4300000000},
            {"path":"mmproj-BF16.gguf","size":800000000}
        ]"#;
        let picked = select_best_gguf_from_tree("unsloth/Qwen3.5-9B-GGUF", tree, &hw).unwrap();
        assert_eq!(picked.quant_label, "Q4_K_M");
        assert!(picked.fits_vram);

        let too_big = r#"[{"path":"Huge-70B-Q4_K_M.gguf","size":45000000000}]"#;
        assert!(select_best_gguf_from_tree("unsloth/Huge-70B-GGUF", too_big, &hw).is_err());
    }
}
