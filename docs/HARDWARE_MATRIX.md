# GeForce Hardware & Memory Matrix (GTX 10xx - RTX 50xx)

This reference documents how LLM Deck (`src/hardware.rs` + `src/recommend.rs`) selects CUDA toolkits, inference engines, models, and runtime flags across NVIDIA GeForce desktop and laptop GPUs and 8 / 16 / 32 / 64 GB DDR4 / DDR5 configurations.

All curated GGUF model picks were verified against live Hugging Face download rankings (`unsloth` and `lmstudio-community`) in December 2026, and you can also query live Hugging Face rankings directly inside the **Setup Wizard** tab (`Fetch Live`).

## 1. GeForce Architecture & Backend Support

| Generation | Compute Cap | Example Desktop & Laptop GPUs | CUDA Build | Flash Attention | Basalt (NVFP4) |
|---|---|---|---|---|---|
| **Pascal (GTX 10xx)** | `sm_6.1` | GTX 1050 Ti 4G, GTX 1060 6G, GTX 1070/1080 8G, GTX 1080 Ti 11G (Desktop & Mobile) | **CUDA 12.4** (CUDA 13 dropped Pascal) | Off (`-fa off`, no Tensor Cores) | Unsupported |
| **Turing (GTX 16xx / RTX 20xx)** | `sm_7.5` | GTX 1650/1660 4-6G, RTX 2060 6G, RTX 2060S/2070/2080 8G, RTX 2080 Ti 11G (Desktop & Mobile) | **CUDA 13.5** | On (`-fa on`) | Unsupported |
| **Ampere (RTX 30xx)** | `sm_8.6` | RTX 3050 4/6/8G, RTX 3060 6G Laptop / 12G Desktop, RTX 3060 Ti / 3070 8G, RTX 3080 10-16G, RTX 3090 24G | **CUDA 13.5** | On (`-fa on`) | Unsupported |
| **Ada Lovelace (RTX 40xx)** | `sm_8.9` | RTX 4050 6G Laptop, RTX 4060 8G, RTX 4070 8G Laptop / 12G Desktop, RTX 4070 Ti S / 4080 12G Laptop / 16G Desktop, RTX 4090 16G Laptop / 24G Desktop | **CUDA 13.5** | On (`-fa on`) | Unsupported |
| **Blackwell (RTX 50xx)** | `sm_12.0` | RTX 5060 8G, RTX 5070 8G Laptop / 12G Desktop, RTX 5070 Ti 12G Laptop / 16G Desktop, RTX 5080 16G, RTX 5090 24G Laptop / 32G Desktop | **CUDA 13.5** | On (`-fa on`) | **Recommended** (>= 12 GB VRAM & >= 24 GB RAM) |

### Why Pascal (GTX 10xx) uses CUDA 12.4
NVIDIA dropped Maxwell (`sm_5.x`), Pascal (`sm_6.x`), and Volta (`sm_7.0`) from the CUDA 13 toolkit.
Running a CUDA 13 `llama.cpp` binary on a GTX 1060 / 1070 / 1080 / 1080 Ti fails with `CUDA error: no kernel image is available for execution on the device`.
LLM Deck detects `sm_6.x` automatically and installs `llama-b12991-bin-win-cuda-12.4-x64.zip` + `cudart-llama-bin-win-cuda-12.4-x64.zip` instead.

### Laptop GPU notes
Laptop GPUs (`Laptop GPU`, `Max-Q`, or SODIMM `FormFactor == 12`) typically have lower VRAM than their desktop namesakes (for example RTX 4070 Laptop = 8 GB vs Desktop = 12 GB, RTX 4090 Laptop = 16 GB vs Desktop = 24 GB) and tighter power/thermal envelopes.
LLM Deck always keys off **actual detected VRAM** rather than card model names, and adjusts speed estimates ~15-20% lower for sustained laptop runs.

---

## 2. System RAM & DDR4 vs DDR5 Impact

| System RAM | Typical Bandwidth | MoE CPU Offload (`--n-cpu-moe`) | Recommended Strategy |
|---|---|---|---|
| **8 GB (DDR4 / DDR5)** | ~25-65 GB/s | **Disabled** (Windows uses ~4-5 GB) | Fit 100% in VRAM only (`Qwen3.5-4B` or `Qwen3.5-9B`), trim context to `8k-16k` to avoid OS swap thrashing. |
| **16 GB (DDR4 / DDR5)** | ~45-90 GB/s | **Avoid 35B MoE** (~20 GB working set) | Fit 100% in VRAM: `Qwen3.5-4B` (4-6 GB VRAM), `Qwen3.5-9B` / `Gemma 4 12B` (8-12 GB VRAM), `Qwen3.8-27B` or `Gemma 4 26B-A4B` (16 GB VRAM). |
| **32 GB DDR4 (3200 MT/s)** | ~45-50 GB/s | Supported, ~35-40% slower than DDR5 | `Qwen4-35B-A3B` MoE works (~35-45 t/s decode on 16 GB VRAM); 100%-in-VRAM models (`Gemma 4 26B-A4B`, `Qwen3.8-27B`) stay at full GPU speed. |
| **32 GB DDR5 (5600-6400 MT/s)** | ~85-95 GB/s | Fast MoE offload (~64-68 t/s on 35B-A3B) | Full 35B MoE (`Qwen4-35B-A3B` on llama.cpp) and **Basalt NVFP4** (~296 t/s on Blackwell). Requires a fixed 32 GB Windows pagefile (commit limit ~64 GB). |
| **64 GB+ DDR5** | ~85-95+ GB/s | Headroom for larger `resident-budget-gib` (16 GiB in Basalt) | Zero RAM pressure; supports concurrent apps + Basalt `512k` context comfortably. |

---

## 3. Verified Popular Models by Hardware Tier (Dec 2026)

| VRAM Tier | Recommended Models | Verified HF Size | HF Downloads (Dec 2026) | Default Context & Key Flags |
|---|---|---|---|---|
| **4-6 GB VRAM** | `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`) | 2.55 GB | 1.60M (Unsloth) / 253k (LMS) | `8k-32k`, `-ngl 99`, `q8_0` KV |
| **8 GB VRAM** | `unsloth/Qwen3.5-9B-GGUF` (`Q4_K_M`) | 5.29 GB | 2.77M (Unsloth) / 690k (LMS) | `16k-32k`, `-ngl 99`, `q8_0` KV |
| **10-12 GB VRAM** | `unsloth/gemma-4-12b-it-GGUF` (`Q4_K_M`) | 6.63 GB | 2.07M (Unsloth) / 313k (LMS) | `16k-64k`, `-ngl 99`, `q8_0` KV |
| **12 GB + 32 GB RAM** | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`) | 29.84 GB | 14.43M (Unsloth, #1) | `64k`, `--n-cpu-moe 34`, `-ub 4096` |
| **16 GB VRAM (16 GB RAM)** | `unsloth/Qwen3.8-27B-GGUF` (`UD-IQ3_S`) & `unsloth/gemma-4-26B-A4B-it-GGUF` (`UD-IQ4_XS`) | 11.21 GB / 12.66 GB | 9.02M / 5.52M | `64k`, `-ngl 99` (100% in VRAM) |
| **16 GB VRAM + 32 GB RAM** | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`) | 29.84 GB | 14.43M | `2x96k`, `--n-cpu-moe 26`, `-ub 4096`, MTP off |
| **16 GB+ Blackwell + 32 GB RAM** | `jesdga/Qwen4-35B-A3B-Basalt` (`NVFP4`) | 32.02 GB | Basalt flagship | `256k-512k`, `kv=int8`, DFlash 2, `ple-io=direct` |
| **24-32 GB VRAM** | `Qwen4-35B-A3B` (`--n-cpu-moe 12` on 24G, `0` on 32G+) / Basalt `512k` | 29.84-32.02 GB | 14.43M | `2x96k` / `512k` |
