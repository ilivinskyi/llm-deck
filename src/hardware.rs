use crate::telemetry::{CREATE_NO_WINDOW, query_memory};
use serde::Serialize;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Default, Serialize)]
pub struct InstalledBackends {
    pub basalt_installed: bool,
    pub basalt_venv_ready: bool,
    pub llama_installed: bool,
    pub lmstudio_installed: bool,
    pub lmstudio_cli: Option<String>,
    pub has_python: bool,
    pub has_uv: bool,
    pub has_hf: bool,
    pub has_opencode: bool,
    pub has_curl: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HardwareProfile {
    pub gpu_present: bool,
    pub is_geforce: bool,
    pub is_laptop: bool,
    pub gpu_name: String,
    pub vram_total_mib: u64,
    pub vram_gb: f64,
    pub compute_cap: String,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub is_blackwell: bool,
    pub is_ada: bool,
    pub is_pascal: bool,
    pub recommended_cuda: String, // "13.5" for Turing+ (sm_7.5+), "12.4" for Pascal (sm_6.x)
    pub arch_label: String,
    pub driver_version: String,
    pub cpu_logical_cores: usize,
    pub cpu_recommended_threads: usize,
    pub has_avx2: bool,
    pub ram_total_gb: f64,
    pub ram_type: String,      // "DDR5", "DDR4", "LPDDR5", "LPDDR4", "Unknown"
    pub ram_speed_mts: u32,    // e.g. 6000, 3200
    pub ram_dimms: usize,
    pub commit_limit_gb: f64,
    pub pagefile_ok: bool,
    pub backends: InstalledBackends,
}

pub fn detect_hardware(root: &Path) -> HardwareProfile {
    let mem = query_memory();
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    let rec_threads = if logical >= 8 {
        (logical / 2).clamp(4, 16)
    } else {
        logical.max(2)
    };

    let has_avx2 = {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    };

    let (ram_type, ram_speed_mts, ram_dimms, is_sodimm) = query_ram_smbios();

    let mut profile = HardwareProfile {
        cpu_logical_cores: logical,
        cpu_recommended_threads: rec_threads,
        has_avx2,
        ram_total_gb: mem.ram_total_gb,
        ram_type,
        ram_speed_mts,
        ram_dimms,
        is_laptop: is_sodimm,
        commit_limit_gb: mem.commit_limit_gb,
        pagefile_ok: mem.commit_limit_gb >= mem.ram_total_gb + 12.0,
        recommended_cuda: "13.5".to_string(),
        backends: detect_backends(root),
        ..Default::default()
    };

    if let Some(line) = run_nvidia_smi_profile() {
        apply_nvidia_smi_line(&mut profile, &line);
    }

    profile
}

fn query_ram_smbios() -> (String, u32, usize, bool) {
    // Query Win32_PhysicalMemory once at startup/rescan for DDR4/DDR5, MT/s, and SODIMM (laptop) hint.
    let script = "Get-CimInstance Win32_PhysicalMemory | ForEach-Object { \"$($_.SMBIOSMemoryType),$($_.Speed),$($_.FormFactor)\" }";
    let out = Command::new("powershell.exe")
        .args(["-NoProfile", "-Command", script])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let Ok(out) = out else {
        return ("Unknown".to_string(), 0, 0, false);
    };
    if !out.status.success() {
        return ("Unknown".to_string(), 0, 0, false);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_ram_smbios_lines(&text)
}

pub(crate) fn parse_ram_smbios_lines(text: &str) -> (String, u32, usize, bool) {
    let mut mem_type_code: u32 = 0;
    let mut speed: u32 = 0;
    let mut dimms: usize = 0;
    let mut sodimm = false;
    for line in text.lines() {
        let parts: Vec<&str> = line.trim().split(',').collect();
        if parts.len() < 3 {
            continue;
        }
        let t: u32 = parts[0].trim().parse().unwrap_or(0);
        let s: u32 = parts[1].trim().parse().unwrap_or(0);
        let ff: u32 = parts[2].trim().parse().unwrap_or(0);
        if t > 0 {
            mem_type_code = t;
        }
        if s > 0 {
            speed = speed.max(s);
        }
        // FormFactor 12 = SODIMM (laptop)
        if ff == 12 {
            sodimm = true;
        }
        dimms += 1;
    }
    let label = match mem_type_code {
        34 => "DDR5",
        35 => "LPDDR5",
        26 => "DDR4",
        30 => "LPDDR4",
        24 => "DDR3",
        _ => {
            if speed >= 4400 {
                "DDR5"
            } else if speed >= 2133 {
                "DDR4"
            } else {
                "Unknown"
            }
        }
    };
    (label.to_string(), speed, dimms, sodimm)
}

fn run_nvidia_smi_profile() -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines().next().map(|s| s.trim().to_string())
}

pub(crate) fn apply_nvidia_smi_line(profile: &mut HardwareProfile, line: &str) {
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 4 {
        return;
    }
    let name = parts[0].to_string();
    let vram_mib: u64 = parts[1].parse().unwrap_or(0);
    let cc = parts[2].to_string();
    let driver = parts[3].to_string();

    let (major, minor) = parse_compute_cap(&cc);
    let lower = name.to_lowercase();
    let is_geforce = lower.contains("geforce") || lower.contains("rtx") || lower.contains("gtx");
    let is_laptop_name = lower.contains("laptop")
        || lower.contains("max-q")
        || lower.contains("mobile")
        || lower.contains("notebook");
    let is_blackwell = major >= 12;
    let is_ada = major == 8 && minor == 9;
    let is_pascal = major == 6;

    // CUDA 13 dropped Maxwell (5.x), Pascal (6.x), and Volta (7.0); Turing (7.5+) supports CUDA 13.5.
    let needs_cuda_12 = major < 7 || (major == 7 && minor < 5);

    profile.gpu_present = vram_mib > 0;
    profile.is_geforce = is_geforce;
    profile.is_laptop = profile.is_laptop || is_laptop_name;
    profile.gpu_name = name;
    profile.vram_total_mib = vram_mib;
    profile.vram_gb = ((vram_mib as f64 / 1024.0) * 10.0).round() / 10.0;
    profile.compute_cap = cc;
    profile.compute_major = major;
    profile.compute_minor = minor;
    profile.is_blackwell = is_blackwell;
    profile.is_ada = is_ada;
    profile.is_pascal = is_pascal;
    profile.recommended_cuda = if needs_cuda_12 {
        "12.4".to_string()
    } else {
        "13.5".to_string()
    };
    profile.arch_label = arch_name(major, minor).to_string();
    profile.driver_version = driver;
}

pub(crate) fn parse_compute_cap(cc: &str) -> (u32, u32) {
    let mut it = cc.trim().split('.');
    let major = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let minor = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    (major, minor)
}

fn arch_name(major: u32, minor: u32) -> &'static str {
    match (major, minor) {
        (12, _) => "Blackwell (RTX 50xx)",
        (8, 9) => "Ada Lovelace (RTX 40xx)",
        (8, 6) | (8, 7) | (8, 0) => "Ampere (RTX 30xx)",
        (7, 5) => "Turing (RTX 20xx / GTX 16xx)",
        (6, _) => "Pascal (GTX 10xx)",
        (m, _) if m > 12 => "Blackwell+",
        _ => "Older / Unknown NVIDIA Architecture",
    }
}

pub fn detect_backends(root: &Path) -> InstalledBackends {
    let basalt_exe = root.join("basalt").join("bin").join("basalt.exe");
    let basalt_venv = root
        .join("basalt")
        .join(".venv")
        .join("Scripts")
        .join("python.exe");
    let llama_exe = root.join("llama.cpp").join("llama-server.exe");
    let lmstudio_cli = find_lmstudio_cli();

    InstalledBackends {
        basalt_installed: basalt_exe.exists(),
        basalt_venv_ready: basalt_venv.exists(),
        llama_installed: llama_exe.exists(),
        lmstudio_installed: lmstudio_cli.is_some() || lmstudio_app_exists(),
        lmstudio_cli: lmstudio_cli.map(|p| p.display().to_string()),
        has_python: command_exists("python"),
        has_uv: command_exists("uv"),
        has_hf: command_exists("hf"),
        has_opencode: command_exists("opencode"),
        has_curl: command_exists("curl.exe"),
    }
}

fn lmstudio_app_exists() -> bool {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let p = PathBuf::from(local).join("LM-Studio").join("LM Studio.exe");
        if p.exists() {
            return true;
        }
    }
    false
}

fn find_lmstudio_cli() -> Option<PathBuf> {
    if command_exists("lms") {
        return Some(PathBuf::from("lms"));
    }
    if let Ok(home) = std::env::var("USERPROFILE") {
        let p = PathBuf::from(home)
            .join(".lmstudio")
            .join("bin")
            .join("lms.exe");
        if p.exists() {
            return Some(p);
        }
    }
    None
}

pub fn command_exists(cmd: &str) -> bool {
    Command::new("where.exe")
        .arg(cmd)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_blackwell_rtx_5070_ti() {
        let mut p = HardwareProfile::default();
        apply_nvidia_smi_line(&mut p, "NVIDIA GeForce RTX 5070 Ti, 16303, 12.0, 621.47");
        assert!(p.gpu_present);
        assert!(p.is_geforce);
        assert!(p.is_blackwell);
        assert!(!p.is_pascal);
        assert!(!p.is_laptop);
        assert_eq!(p.recommended_cuda, "13.5");
        assert_eq!(p.vram_gb, 15.9);
    }

    #[test]
    fn parses_pascal_gtx_1080_ti_requires_cuda_12() {
        let mut p = HardwareProfile::default();
        apply_nvidia_smi_line(&mut p, "NVIDIA GeForce GTX 1080 Ti, 11264, 6.1, 566.36");
        assert!(p.is_geforce);
        assert!(p.is_pascal);
        assert!(!p.is_blackwell);
        assert_eq!(p.recommended_cuda, "12.4");
        assert!(p.arch_label.contains("Pascal"));
    }

    #[test]
    fn parses_laptop_rtx_4070_and_ddr5_smbios() {
        let mut p = HardwareProfile::default();
        apply_nvidia_smi_line(&mut p, "NVIDIA GeForce RTX 4070 Laptop GPU, 8188, 8.9, 576.02");
        assert!(p.is_laptop);
        assert_eq!(p.recommended_cuda, "13.5");

        let (t, speed, dimms, sodimm) = parse_ram_smbios_lines("34,6000,8\n34,6000,8\n");
        assert_eq!(t, "DDR5");
        assert_eq!(speed, 6000);
        assert_eq!(dimms, 2);
        assert!(!sodimm);

        let (t4, speed4, dimms4, sodimm4) = parse_ram_smbios_lines("26,3200,12\n26,3200,12\n");
        assert_eq!(t4, "DDR4");
        assert_eq!(speed4, 3200);
        assert_eq!(dimms4, 2);
        assert!(sodimm4);
    }
}
