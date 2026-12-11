use crate::hardware::HardwareProfile;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const LLAMA_BUILD: &str = "b12991";
pub const BASALT_VERSION: &str = "v0.7.3";
pub const BASALT_ADA_VERSION: &str = "v0.7.2-ada.6";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaTune {
    pub ctx: u32,
    pub slots: u32,
    pub cpu_moe: u32,
    pub ubatch: u32,
    pub kv_type: String,
    pub flash_attn: bool,
    pub temp: f64,
    pub top_p: f64,
    pub top_k: u32,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub repeat_penalty: f64,
    pub lazy_mode: bool,
    pub tensor_overrides: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendRecommendation {
    pub id: &'static str,
    pub name: String,
    pub status: &'static str, // "recommended" | "supported" | "unsupported"
    pub installed: bool,
    pub reason: String,
    pub install_mode: &'static str, // "builtin" | "manual"
    pub install_commands: Vec<String>,
    pub docs_url: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelRecommendation {
    pub id: String,
    pub name: String,
    pub backend: String, // "basalt" | "llama"
    pub tier_badge: String,
    pub hf_repo: String,
    pub files: Vec<String>,
    pub dir_name: String,
    pub entry_file: String,
    pub size_gb: f64,
    pub ctx_label: String,
    pub port: u16,
    pub expected_speed: String,
    pub why: String,
    pub installed: bool,
    pub tuned_summary: String,
    pub model_alias: String,
    pub supports_lan: bool,
    pub is_reasoning: bool,
    pub llama_tune: Option<LlamaTune>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HardwareAdvice {
    pub tier_summary: String,
    pub warnings: Vec<String>,
    pub pagefile_cmd: String,
    pub lan_firewall_cmd: String,
    pub backends: Vec<BackendRecommendation>,
    pub models: Vec<ModelRecommendation>,
    pub basalt_config_json: String,
}

pub fn build_advice(hw: &HardwareProfile, root: &Path) -> HardwareAdvice {
    let vram = hw.vram_gb;
    let ram = hw.ram_total_gb;
    let threads = hw.cpu_recommended_threads;
    let is_ddr4 = hw.ram_type.contains("DDR4");
    let is_laptop = hw.is_laptop;
    let cuda_ver = if hw.recommended_cuda.is_empty() {
        "13.5"
    } else {
        hw.recommended_cuda.as_str()
    };

    let mut warnings = Vec::new();
    if !hw.gpu_present {
        warnings.push("No NVIDIA GPU detected via nvidia-smi. Install a GeForce Game Ready / Studio driver first.".to_string());
    } else if !hw.is_geforce {
        warnings.push(format!(
            "Detected '{}' (non-GeForce). Presets are tuned for GeForce GTX 10xx / RTX 20xx-50xx GPUs.",
            hw.gpu_name
        ));
    }
    if hw.is_pascal {
        warnings.push(format!(
            "Pascal GPU ({}, sm_{}) detected: CUDA 13 dropped Pascal support. LLM Deck will automatically install llama.cpp CUDA 12.4 and disable Flash Attention for stability.",
            hw.gpu_name, hw.compute_cap
        ));
    }
    if !hw.pagefile_ok {
        warnings.push(format!(
            "Windows commit limit is {:.1} GB (RAM {:.1} GB). On Windows, CUDA allocations count against commit limit - set a fixed 32 GB pagefile and reboot to avoid false out-of-memory errors.",
            hw.commit_limit_gb, hw.ram_total_gb
        ));
    }
    if ram < 12.0 {
        warnings.push(format!(
            "System RAM is {:.1} GB (8 GB class). CPU MoE offloading is disabled to prevent OS swap thrashing - only models that fit 100% in VRAM with 8k-16k context are recommended.",
            ram
        ));
    } else if ram < 24.0 {
        warnings.push(format!(
            "System RAM is {:.1} GB (16 GB class). 35B MoE models need ~20 GB RAM working set and will thrash on 16 GB RAM - stick to 100%-in-VRAM models (4B-27B depending on VRAM).",
            ram
        ));
    } else if is_ddr4 {
        warnings.push(format!(
            "{} ({} MT/s) detected: dual-channel DDR4 has ~45-50 GB/s bandwidth vs ~85-95 GB/s on DDR5-6000, so CPU-offloaded MoE layers run ~35-40% slower. Prefer models that fit mostly or fully in VRAM.",
            hw.ram_type, hw.ram_speed_mts
        ));
    }
    if is_laptop && hw.gpu_present {
        warnings.push("Laptop form factor detected: sustained inference speed is ~15-20% lower than desktop equivalents due to TGP/thermal limits; use balanced context sizes.".to_string());
    }
    if (hw.is_blackwell || hw.is_ada) && !hw.backends.has_python && !hw.backends.has_uv {
        warnings.push("Basalt needs Python 3.12 or uv for its frontend. Install uv via: winget install -e --id astral-sh.uv".to_string());
    }

    let basalt_supported = hw.gpu_present && hw.is_blackwell && vram >= 11.5 && ram >= 24.0;
    let basalt_ada_supported = hw.gpu_present && hw.is_ada && vram >= 11.5 && ram >= 24.0;
    let any_basalt_supported = basalt_supported || basalt_ada_supported;
    let ram_desc = if hw.ram_speed_mts > 0 {
        format!("{:.0} GB {} {}", ram, hw.ram_type, hw.ram_speed_mts)
    } else {
        format!("{:.0} GB {}", ram, hw.ram_type)
    };
    let form_tag = if is_laptop { " Laptop" } else { "" };

    let tier_summary = if !hw.gpu_present {
        format!("No GeForce GPU detected ({ram_desc}) - install NVIDIA driver first")
    } else if basalt_supported {
        format!(
            "{}{} ({:.0} GB VRAM / {}) - Blackwell Tier: Basalt NVFP4 + llama.cpp CUDA {}",
            hw.gpu_name, form_tag, vram, ram_desc, cuda_ver
        )
    } else if basalt_ada_supported {
        format!(
            "{}{} ({:.0} GB VRAM / {}) - Ada Lovelace Tier: Basalt-Ada + llama.cpp CUDA {}",
            hw.gpu_name, form_tag, vram, ram_desc, cuda_ver
        )
    } else if hw.is_pascal {
        format!(
            "{}{} ({:.0} GB VRAM / {}) - Pascal Legacy Tier: llama.cpp CUDA 12.4",
            hw.gpu_name, form_tag, vram, ram_desc
        )
    } else if vram >= 23.0 {
        format!(
            "{}{} ({:.0} GB VRAM / {}) - 24 GB+ Enthusiast Tier: Full-GPU 27B-35B",
            hw.gpu_name, form_tag, vram, ram_desc
        )
    } else if vram >= 15.0 {
        format!(
            "{}{} ({:.0} GB VRAM / {}) - 16 GB Tier: {}",
            hw.gpu_name,
            form_tag,
            vram,
            ram_desc,
            if ram >= 24.0 { "35B MoE + 27B Dense" } else { "26B-27B 100% in VRAM" }
        )
    } else if vram >= 11.0 {
        format!(
            "{}{} ({:.0} GB VRAM / {}) - 12 GB Tier: 12B-26B Models",
            hw.gpu_name, form_tag, vram, ram_desc
        )
    } else if vram >= 7.5 {
        format!(
            "{}{} ({:.0} GB VRAM / {}) - 8 GB Tier: 9B-12B in VRAM",
            hw.gpu_name, form_tag, vram, ram_desc
        )
    } else {
        format!(
            "{}{} ({:.1} GB VRAM / {}) - 4-6 GB Entry Tier: Compact 4B Models",
            hw.gpu_name, form_tag, vram, ram_desc
        )
    };

    // 1. Backends
    let backends = vec![
        BackendRecommendation {
            id: "basalt",
            name: if basalt_ada_supported {
                "Basalt-Ada (RTX 40xx + DFlash 2)".to_string()
            } else {
                "Basalt (NVFP4 + DFlash 2)".to_string()
            },
            status: if any_basalt_supported { "recommended" } else { "unsupported" },
            installed: hw.backends.basalt_installed && hw.backends.basalt_venv_ready,
            reason: if basalt_supported {
                format!(
                    "Your {} is Blackwell (sm_{}). Basalt runs Qwen4-35B-A3B NVFP4 at ~{} t/s decode and ~13k t/s prefill with 256k context.",
                    hw.gpu_name,
                    hw.compute_cap,
                    if is_laptop { "190-240" } else { "250-296" }
                )
            } else if basalt_ada_supported {
                format!(
                    "Your {} is Ada Lovelace (sm_{}). Basalt-Ada runs Qwen4-35B-A3B UD-Q5_K_XL with DFlash 2 + Vision + RAM/NVMe tiering at ~{} t/s decode.",
                    hw.gpu_name,
                    hw.compute_cap,
                    if is_laptop { "60-85" } else { "75-115" }
                )
            } else if !hw.is_blackwell && !hw.is_ada && hw.gpu_present {
                format!(
                    "Requires RTX 40xx (Ada, sm_8.9) or RTX 50xx (Blackwell, sm_12.0+). Your {} is {} (sm_{}).",
                    hw.gpu_name, hw.arch_label, hw.compute_cap
                )
            } else {
                "Requires an RTX 40xx/50xx (>= 12 GB VRAM) and >= 24 GB RAM.".to_string()
            },
            install_mode: "builtin",
            install_commands: vec![if basalt_ada_supported {
                format!(
                    "Built-in install: Basalt-Ada {BASALT_ADA_VERSION} + CUDA 13.5 DLLs + Python 3.12 venv -> <root>\\basalt"
                )
            } else {
                format!(
                    "Built-in install: Basalt {BASALT_VERSION} + CUDA 13.5 DLLs + Python 3.12 venv -> <root>\\basalt"
                )
            }],
            docs_url: if basalt_ada_supported {
                "https://github.com/KurrynDev13/Basalt-Ada"
            } else {
                "https://github.com/jesdga95/basalt"
            },
        },
        BackendRecommendation {
            id: "llama",
            name: format!("llama.cpp (CUDA {cuda_ver})"),
            status: if any_basalt_supported { "supported" } else { "recommended" },
            installed: hw.backends.llama_installed,
            reason: if hw.is_pascal {
                "Auto-selected CUDA 12.4 build for Pascal (GTX 10xx), since CUDA 13 dropped sm_6.1 support. Supports all GGUF models from Hugging Face & LM Studio.".to_string()
            } else if any_basalt_supported {
                "Best GGUF runtime & fallback for Qwen4, Gemma 4, Qwen3.8, and Qwen3.5. Also supplies the CUDA 13.5 runtime DLLs reused by Basalt.".to_string()
            } else {
                format!(
                    "Best open-source CUDA {cuda_ver} runtime for {}: fine-grained MoE offload (--n-cpu-moe), q8_0 KV cache, Flash Attention, and OpenAI-compatible API.",
                    if hw.gpu_present { hw.gpu_name.as_str() } else { "GeForce GPUs" }
                )
            },
            install_mode: "builtin",
            install_commands: vec![format!(
                "Built-in install: llama.cpp {LLAMA_BUILD} (CUDA {cuda_ver}) + cudart DLLs -> <root>\\llama.cpp"
            )],
            docs_url: "https://github.com/ggml-org/llama.cpp",
        },
        BackendRecommendation {
            id: "lmstudio",
            name: "LM Studio (GUI Alternative)".to_string(),
            status: "supported",
            installed: hw.backends.lmstudio_installed,
            reason: "Desktop GUI with built-in GGUF browser and local OpenAI server (:1234). Great if you prefer visual model discovery over llama.cpp directly.".to_string(),
            install_mode: "manual",
            install_commands: vec![
                "winget install -e --id ElementLabs.LMStudio".to_string(),
                "lms server start --port 1234".to_string(),
            ],
            docs_url: "https://lmstudio.ai/",
        },
    ];

    // 2. Curated + HF-verified models matched to VRAM + RAM + DDR4/DDR5 + Pascal/Blackwell
    let mut models = Vec::new();
    let models_dir = root.join("models");
    let use_fa = !hw.is_pascal;

    // Tier A: Blackwell NVFP4 (RTX 50xx, >= 12 GB VRAM, >= 24 GB RAM)
    if basalt_supported {
        let dir = "Qwen4-35B-A3B-Basalt";
        let entry = "Qwen4-35B-A3B-NVFP4.basalt";
        let speed = if is_laptop {
            "~190-240 t/s gen | ~10k t/s prefill"
        } else {
            "~250-296 t/s gen | ~13k t/s prefill"
        };
        models.push(ModelRecommendation {
            id: "basalt".to_string(),
            name: "Qwen4-35B-A3B NVFP4 (Basalt)".to_string(),
            backend: "basalt".to_string(),
            tier_badge: "Best Overall (Blackwell)".to_string(),
            hf_repo: "jesdga/Qwen4-35B-A3B-Basalt".to_string(),
            files: vec![entry.to_string()],
            dir_name: dir.to_string(),
            entry_file: entry.to_string(),
            size_gb: 32.0,
            ctx_label: if vram >= 23.0 { "512k" } else { "256k" }.to_string(),
            port: 8085,
            expected_speed: speed.to_string(),
            why: "GPTQ-calibrated NVFP4 + DFlash 2 drafter + int8 KV + vision. Fastest agentic coding engine on RTX 50xx.".to_string(),
            installed: models_dir.join(dir).join(entry).exists(),
            tuned_summary: format!("ctx={}, kv=int8, resident-budget={}GiB, ple-io=direct", if vram >= 23.0 { 524288 } else { 262144 }, if ram >= 48.0 { 12 } else { 5 }),
            model_alias: "qwen4-35b-a3b".to_string(),
            supports_lan: true,
            is_reasoning: true,
            llama_tune: None,
        });

        let entry_mx = "Qwen4-35B-A3B-MXFP8.basalt";
        models.push(ModelRecommendation {
            id: "basalt-mxfp8".to_string(),
            name: "Qwen4-35B-A3B MXFP8 (Basalt)".to_string(),
            backend: "basalt".to_string(),
            tier_badge: "8-bit Quality (Blackwell)".to_string(),
            hf_repo: "jesdga/Qwen4-35B-A3B-Basalt".to_string(),
            files: vec![entry_mx.to_string()],
            dir_name: dir.to_string(),
            entry_file: entry_mx.to_string(),
            size_gb: 57.6,
            ctx_label: "256k".to_string(),
            port: 8085,
            expected_speed: if ram >= 60.0 {
                "~180-240 t/s gen | ~10k+ t/s prefill"
            } else {
                "~45-85 t/s gen (NVMe spill on 32 GB RAM) | ~2-4.5k t/s prefill"
            }
            .to_string(),
            why: "8-bit MXFP8 experts + Q8_0 dense/engram + DFlash 2. Higher chat/multilingual fidelity than NVFP4; needs Basalt v0.7.2+.".to_string(),
            installed: models_dir.join(dir).join(entry_mx).exists(),
            tuned_summary: format!("ctx=262144, kv=int8, resident-budget={}GiB, ple-io=direct", if ram >= 48.0 { 12 } else { 5 }),
            model_alias: "qwen4-35b-a3b-mxfp8".to_string(),
            supports_lan: true,
            is_reasoning: true,
            llama_tune: None,
        });
    } else if basalt_ada_supported {
        let dir = "Qwen4-35B-A3B-Basalt";
        let entry = "Qwen4-35B-A3B-UD-Q5_K_XL.basalt";
        let speed = if is_laptop {
            "~60-85 t/s gen | ~2.5-3.5k t/s prefill"
        } else {
            "~75-115 t/s gen | ~3-5k t/s prefill"
        };
        models.push(ModelRecommendation {
            id: "basalt-ada-q5".to_string(),
            name: "Qwen4-35B-A3B UD-Q5_K_XL (Basalt-Ada)".to_string(),
            backend: "basalt".to_string(),
            tier_badge: "Best Overall (RTX 40xx)".to_string(),
            hf_repo: "D1MOOON/Qwen4-35B-A3B-UD-Q5_K_XL-Basalt-Ada".to_string(),
            files: vec![entry.to_string()],
            dir_name: dir.to_string(),
            entry_file: entry.to_string(),
            size_gb: 42.1,
            ctx_label: "256k".to_string(),
            port: 8085,
            expected_speed: speed.to_string(),
            why: "Native sm_8.9 Basalt-Ada pack with Unsloth UD-Q5_K_XL weights, DFlash 2 drafter, int8 KV, and Vision.".to_string(),
            installed: models_dir.join(dir).join(entry).exists(),
            tuned_summary: format!("ctx=262144, kv=int8, resident-budget={}GiB, ple-io=direct", if ram >= 48.0 { 12 } else { 5 }),
            model_alias: "qwen4-35b-a3b-ada".to_string(),
            supports_lan: true,
            is_reasoning: true,
            llama_tune: None,
        });
    }

    // Tier B: 35B MoE GGUF (requires >= 12 GB VRAM AND >= 24 GB RAM; OR >= 32 GB VRAM)
    if (vram >= 11.5 && ram >= 24.0) || vram >= 30.0 {
        let cpu_moe = if vram >= 30.0 {
            0
        } else if vram >= 23.0 {
            12
        } else if vram >= 15.0 {
            26
        } else {
            34 // 12 GB VRAM + 32 GB RAM
        };
        let (ctx, slots, ctx_label) = if vram >= 15.0 {
            (196_608, 2, "2x96k")
        } else {
            (65_536, 1, "64k")
        };
        let speed = if cpu_moe == 0 {
            "~120+ t/s gen (100% GPU)"
        } else if is_ddr4 {
            "~35-45 t/s gen (DDR4 offload) | ~2,500 t/s prefill"
        } else if is_laptop {
            "~50-58 t/s gen (Laptop) | ~2,800 t/s prefill"
        } else {
            "~64-68 t/s gen (DDR5) | ~3,400 t/s prefill"
        };
        let dir = "Qwen4-35B-A3B";
        let f1 = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        let f2 = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";
        models.push(ModelRecommendation {
            id: "qwen4".to_string(),
            name: "Qwen4-35B-A3B UD-IQ4_XS (GGUF)".to_string(),
            backend: "llama".to_string(),
            tier_badge: if basalt_supported { "HF #1 GGUF (14.4M dl)" } else { "Best Overall (HF #1)" }.to_string(),
            hf_repo: "unsloth/Qwen4-35B-A3B-GGUF".to_string(),
            files: vec![f1.to_string(), f2.to_string()],
            dir_name: dir.to_string(),
            entry_file: f1.to_string(),
            size_gb: 29.8,
            ctx_label: ctx_label.to_string(),
            port: 8083,
            expected_speed: speed.to_string(),
            why: "#1 most downloaded GGUF on Hugging Face. Keeps attention + KV in VRAM and offloads excess MoE experts to RAM.".to_string(),
            installed: models_dir.join(dir).join(f1).exists(),
            tuned_summary: format!("-c {ctx} -np {slots} --n-cpu-moe {cpu_moe} -ub 4096 -ctk q8_0 -t {threads}"),
            model_alias: "qwen4-35b-a3b".to_string(),
            supports_lan: true,
            is_reasoning: true,
            llama_tune: Some(LlamaTune {
                ctx,
                slots,
                cpu_moe,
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
            }),
        });
    }

    // Tier C: 16 GB+ VRAM 100%-in-VRAM models (works great even on 16 GB RAM or DDR4!)
    if vram >= 15.0 {
        let dir27 = "Qwen3.8-27B";
        let f27 = "Qwen3.8-27B-UD-IQ3_S.gguf";
        let ctx27 = if vram >= 23.0 { 131_072 } else { 65_536 };
        models.push(ModelRecommendation {
            id: "27b".to_string(),
            name: "Qwen3.8-27B UD-IQ3_S (Dense)".to_string(),
            backend: "llama".to_string(),
            tier_badge: "100% in VRAM (HF #2 / LMS #1)".to_string(),
            hf_repo: "unsloth/Qwen3.8-27B-GGUF".to_string(),
            files: vec![f27.to_string()],
            dir_name: dir27.to_string(),
            entry_file: f27.to_string(),
            size_gb: 11.2,
            ctx_label: if ctx27 >= 131_072 { "128k" } else { "64k" }.to_string(),
            port: 8081,
            expected_speed: if is_laptop { "~40-48 t/s gen" } else { "~52-58 t/s gen | ~1,500 t/s prefill" }.to_string(),
            why: "#1 on LM Studio & #2 on Unsloth (9.0M dl). Dense 27B fits 100% in 16 GB VRAM - unaffected by DDR4 or 16 GB RAM.".to_string(),
            installed: models_dir.join(dir27).join(f27).exists(),
            tuned_summary: format!("-c {ctx27} -ngl 99 -ub 1024 -ctk q8_0 --presence-penalty 0.5"),
            model_alias: "qwen3.8-27b".to_string(),
            supports_lan: true,
            is_reasoning: true,
            llama_tune: Some(LlamaTune {
                ctx: ctx27,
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
            }),
        });

        let dir_g26 = "gemma-4-26B-A4B";
        let f_g26 = "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf";
        models.push(ModelRecommendation {
            id: "gemma4-26b".to_string(),
            name: "Gemma 4 26B-A4B UD-IQ4_XS".to_string(),
            backend: "llama".to_string(),
            tier_badge: "Fast 100% VRAM MoE (5.5M dl)".to_string(),
            hf_repo: "unsloth/gemma-4-26B-A4B-it-GGUF".to_string(),
            files: vec![f_g26.to_string()],
            dir_name: dir_g26.to_string(),
            entry_file: f_g26.to_string(),
            size_gb: 12.7,
            ctx_label: "64k".to_string(),
            port: 8086,
            expected_speed: if is_laptop { "~70-95 t/s gen" } else { "~95-130 t/s gen" }.to_string(),
            why: "Only 4B active params per token and 12.7 GB total - fits completely in 16 GB VRAM for blazing decode even on 16 GB DDR4.".to_string(),
            installed: models_dir.join(dir_g26).join(f_g26).exists(),
            tuned_summary: format!("-c 65536 -ngl 99 -ub 2048 -ctk q8_0 -t {threads}"),
            model_alias: "gemma-4-26b-a4b".to_string(),
            supports_lan: true,
            is_reasoning: true,
            llama_tune: Some(LlamaTune {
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
            }),
        });
    }

    // Tier D: 10-12 GB VRAM (GTX 1080 Ti 11G, RTX 2080 Ti 11G, RTX 3060 12G, RTX 3080 10-12G, RTX 4070/4070S 12G, RTX 5070 12G, RTX 4080 Laptop 12G)
    if (9.5..15.0).contains(&vram) || (vram >= 15.0 && ram < 12.0) {
        let dir12 = "gemma-4-12b";
        let f12 = "gemma-4-12b-it-Q4_K_M.gguf";
        let ctx12 = if ram < 12.0 { 16_384 } else { 65_536 };
        models.push(ModelRecommendation {
            id: "gemma4-12b".to_string(),
            name: "Gemma 4 12B-it Q4_K_M".to_string(),
            backend: "llama".to_string(),
            tier_badge: "Best for 10-12 GB VRAM (2.1M dl)".to_string(),
            hf_repo: "unsloth/gemma-4-12b-it-GGUF".to_string(),
            files: vec![f12.to_string()],
            dir_name: dir12.to_string(),
            entry_file: f12.to_string(),
            size_gb: 6.6,
            ctx_label: if ctx12 >= 65_536 { "64k" } else { "16k" }.to_string(),
            port: 8087,
            expected_speed: if hw.is_pascal { "~25-38 t/s (Pascal)" } else if is_laptop { "~50-65 t/s" } else { "~65-85 t/s gen" }.to_string(),
            why: "6.6 GB Q4_K_M leaves plenty of VRAM headroom on 10-12 GB GPUs for long q8_0 KV cache without spilling.".to_string(),
            installed: models_dir.join(dir12).join(f12).exists(),
            tuned_summary: format!("-c {ctx12} -ngl 99 -ub 2048 -ctk q8_0 -t {threads}"),
            model_alias: "gemma-4-12b-it".to_string(),
            supports_lan: true,
            is_reasoning: true,
            llama_tune: Some(LlamaTune {
                ctx: ctx12,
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
            }),
        });
    }

    // Tier E: 8 GB VRAM (GTX 1070/1080 8G, RTX 2060S/2070/2080 8G, RTX 3060 Ti/3070 8G, RTX 4060/4070 Laptop 8G, RTX 5060 8G)
    if (7.5..15.0).contains(&vram) {
        let dir9 = "Qwen3.5-9B";
        let f9 = "Qwen3.5-9B-Q4_K_M.gguf";
        let ctx9 = if ram < 12.0 { 16_384 } else { 32_768 };
        models.push(ModelRecommendation {
            id: "qwen35-9b".to_string(),
            name: "Qwen3.5-9B Q4_K_M".to_string(),
            backend: "llama".to_string(),
            tier_badge: "Best for 8 GB VRAM (2.8M dl)".to_string(),
            hf_repo: "unsloth/Qwen3.5-9B-GGUF".to_string(),
            files: vec![f9.to_string()],
            dir_name: dir9.to_string(),
            entry_file: f9.to_string(),
            size_gb: 5.3,
            ctx_label: if ctx9 >= 32_768 { "32k" } else { "16k" }.to_string(),
            port: 8088,
            expected_speed: if hw.is_pascal { "~30-45 t/s (Pascal)" } else if is_laptop { "~55-75 t/s" } else { "~75-100 t/s gen" }.to_string(),
            why: "Top-ranked 8-9B coding & reasoning model on both Unsloth (2.8M dl) and LM Studio (690k dl). 5.3 GB fits cleanly inside 8 GB VRAM.".to_string(),
            installed: models_dir.join(dir9).join(f9).exists(),
            tuned_summary: format!("-c {ctx9} -ngl 99 -ub 2048 -ctk q8_0 -t {threads}"),
            model_alias: "qwen3.5-9b".to_string(),
            supports_lan: true,
            is_reasoning: true,
            llama_tune: Some(LlamaTune {
                ctx: ctx9,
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
            }),
        });
    }

    // Tier F: 4-6 GB VRAM (GTX 1050 Ti 4G, GTX 1060 6G, GTX 1650/1660 4-6G, RTX 2060 6G, RTX 3050 4-6G, RTX 3060 Laptop 6G, RTX 4050 Laptop 6G)
    // Also offered as an ultra-fast lightweight option on 8 GB VRAM + 8 GB RAM laptops.
    if vram < 9.5 {
        let dir4 = "Qwen3.5-4B";
        let f4 = "Qwen3.5-4B-Q4_K_M.gguf";
        let ctx4 = if vram < 5.0 || ram < 12.0 { 8_192 } else { 32_768 };
        models.push(ModelRecommendation {
            id: "qwen35-4b".to_string(),
            name: "Qwen3.5-4B Q4_K_M".to_string(),
            backend: "llama".to_string(),
            tier_badge: "Best for 4-6 GB VRAM (1.6M dl)".to_string(),
            hf_repo: "unsloth/Qwen3.5-4B-GGUF".to_string(),
            files: vec![f4.to_string()],
            dir_name: dir4.to_string(),
            entry_file: f4.to_string(),
            size_gb: 2.6,
            ctx_label: if ctx4 >= 32_768 { "32k" } else { "8k" }.to_string(),
            port: 8089,
            expected_speed: if hw.is_pascal { "~45-70 t/s (Pascal)" } else { "~90-140 t/s gen" }.to_string(),
            why: "Only 2.55 GB Q4_K_M - fits 100% in 4-6 GB GeForce cards (GTX 1060, RTX 3050/4050 Laptop) and 8 GB RAM systems.".to_string(),
            installed: models_dir.join(dir4).join(f4).exists(),
            tuned_summary: format!("-c {ctx4} -ngl 99 -ub 1024 -ctk q8_0 -t {threads}"),
            model_alias: "qwen3.5-4b".to_string(),
            supports_lan: true,
            is_reasoning: true,
            llama_tune: Some(LlamaTune {
                ctx: ctx4,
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
            }),
        });
    }

    let basalt_config_json = generate_basalt_config(vram, ram);

    HardwareAdvice {
        tier_summary,
        warnings,
        pagefile_cmd: "New-CimInstance -ClassName Win32_PageFileSetting -Property @{ Name = 'C:\\pagefile.sys'; InitialSize = [uint32]32768; MaximumSize = [uint32]32768 }".to_string(),
        lan_firewall_cmd: "Set-NetConnectionProfile -InterfaceAlias Ethernet -NetworkCategory Private; New-NetFirewallRule -DisplayName 'local LLM servers LAN' -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8080-8089 -Profile Private -RemoteAddress LocalSubnet".to_string(),
        backends,
        models,
        basalt_config_json,
    }
}

pub fn generate_basalt_config(vram_gb: f64, ram_gb: f64) -> String {
    generate_basalt_pack_config(
        "../models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt",
        "qwen4-35b-a3b",
        if vram_gb >= 23.0 { 524_288 } else { 262_144 },
        2,
        ram_gb,
    )
}

pub fn generate_basalt_mxfp8_config(_vram_gb: f64, ram_gb: f64) -> String {
    generate_basalt_pack_config(
        "../models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-MXFP8.basalt",
        "qwen4-35b-a3b-mxfp8",
        262_144,
        1,
        ram_gb,
    )
}

pub fn generate_basalt_ada_config(_vram_gb: f64, ram_gb: f64) -> String {
    generate_basalt_pack_config(
        "../models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt",
        "qwen4-35b-a3b-ada",
        262_144,
        1,
        ram_gb,
    )
}

fn generate_basalt_pack_config(
    model_path: &str,
    alias: &str,
    max_ctx: u32,
    max_running: u32,
    ram_gb: f64,
) -> String {
    let resident_budget = if ram_gb >= 60.0 {
        16
    } else if ram_gb >= 44.0 {
        10
    } else {
        5
    };
    let cfg = serde_json::json!({
        "version": 2,
        "models": [
            {
                "model": model_path,
                "alias": alias,
                "gpu": "0",
                "max-context": max_ctx,
                "kv": "int8",
                "vision": "dynamic",
                "max-running": max_running,
                "fit-max-tokens": true,
                "thinking-loop-tokens": 256
            }
        ],
        "engine": {
            "resident-experts": true,
            "resident-budget-gib": resident_budget,
            "expert-cache": "auto",
            "vram-reserve-mib": 1024,
            "ram-reserve-mib": 2048,
            "checkpoint-pool-mib": 1024,
            "conversation-cache-mib": 1024,
            "conversation-cache-slots": 4,
            "ple-io": "direct",
            "stall-seconds": 120
        },
        "server": {
            "host": "127.0.0.1",
            "port": 8085
        }
    });
    serde_json::to_string_pretty(&cfg).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{InstalledBackends, apply_nvidia_smi_line};
    use std::path::PathBuf;

    fn make_hw(smi: &str, ram_gb: f64, ram_type: &str, commit_gb: f64) -> HardwareProfile {
        let mut hw = HardwareProfile {
            cpu_logical_cores: 16,
            cpu_recommended_threads: 8,
            has_avx2: true,
            ram_total_gb: ram_gb,
            ram_type: ram_type.to_string(),
            ram_speed_mts: if ram_type == "DDR5" { 6000 } else { 3200 },
            commit_limit_gb: commit_gb,
            pagefile_ok: commit_gb >= ram_gb + 12.0,
            recommended_cuda: "13.5".to_string(),
            backends: InstalledBackends {
                has_uv: true,
                has_python: true,
                ..Default::default()
            },
            ..Default::default()
        };
        if !smi.is_empty() {
            apply_nvidia_smi_line(&mut hw, smi);
        }
        hw
    }

    #[test]
    fn blackwell_16gb_ddr5_recommends_basalt_first() {
        let hw = make_hw("NVIDIA GeForce RTX 5070 Ti, 16303, 12.0, 621.47", 32.0, "DDR5", 64.0);
        let adv = build_advice(&hw, &PathBuf::from(r"Z:\nonexistent"));
        assert_eq!(adv.backends[0].id, "basalt");
        assert_eq!(adv.backends[0].status, "recommended");
        assert_eq!(adv.models[0].id, "basalt");
        assert!(adv.warnings.is_empty());
    }

    #[test]
    fn pascal_gtx_1060_6gb_selects_cuda_12_and_4b_model() {
        let hw = make_hw("NVIDIA GeForce GTX 1060 6GB, 6144, 6.1, 566.36", 16.0, "DDR4", 48.0);
        let adv = build_advice(&hw, &PathBuf::from(r"Z:\nonexistent"));
        let llama = adv.backends.iter().find(|b| b.id == "llama").unwrap();
        assert!(llama.name.contains("CUDA 12.4"));
        assert_eq!(adv.models[0].id, "qwen35-4b");
        assert!(!adv.models[0].llama_tune.as_ref().unwrap().flash_attn);
        assert!(adv.warnings.iter().any(|w| w.contains("CUDA 12.4")));
    }

    #[test]
    fn rtx_4070_12gb_ddr4_16gb_skips_35b_moe_and_picks_gemma_12b() {
        let hw = make_hw("NVIDIA GeForce RTX 4070, 12282, 8.9, 576.02", 16.0, "DDR4", 48.0);
        let adv = build_advice(&hw, &PathBuf::from(r"Z:\nonexistent"));
        assert!(!adv.models.iter().any(|m| m.id == "qwen4"));
        assert_eq!(adv.models[0].id, "gemma4-12b");
    }

    #[test]
    fn rtx_4060_laptop_8gb_8gb_ram_uses_conservative_ctx() {
        let hw = make_hw("NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 8.9, 576.02", 8.0, "DDR5", 40.0);
        let adv = build_advice(&hw, &PathBuf::from(r"Z:\nonexistent"));
        assert!(adv.warnings.iter().any(|w| w.contains("8 GB class")));
        assert!(adv.warnings.iter().any(|w| w.contains("Laptop")));
        assert_eq!(adv.models[0].id, "qwen35-9b");
        assert_eq!(adv.models[0].llama_tune.as_ref().unwrap().ctx, 16_384);
    }

    #[test]
    fn rtx_4080_16gb_ddr4_32gb_warns_ddr4_bandwidth() {
        let hw = make_hw("NVIDIA GeForce RTX 4080, 16376, 8.9, 576.02", 32.0, "DDR4", 64.0);
        let adv = build_advice(&hw, &PathBuf::from(r"Z:\nonexistent"));
        assert!(adv.warnings.iter().any(|w| w.contains("DDR4")));
        assert_eq!(adv.backends[0].id, "basalt");
        assert_eq!(adv.backends[0].status, "recommended");
        assert!(adv.backends[0].name.contains("Basalt-Ada"));
        assert_eq!(adv.models[0].id, "basalt-ada-q5");
        let q4 = adv.models.iter().find(|m| m.id == "qwen4").unwrap();
        assert!(q4.expected_speed.contains("DDR4"));
    }
}
