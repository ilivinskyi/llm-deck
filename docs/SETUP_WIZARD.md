# Setup Wizard & Hardware Auto-Tuning

LLM Deck `v0.3.0` is self-contained and runs on any clean Windows 11 PC with an NVIDIA GeForce GPU without requiring pre-installed PowerShell launcher scripts.

When you launch LLM Deck on a fresh machine (where neither Basalt nor `llama.cpp` is installed in the configured root), the app opens directly on the **Setup Wizard** tab.

## Step 1: GeForce Hardware Scan

`src/hardware.rs` inspects your machine locally:

- **GPU (`nvidia-smi`):** model name, total VRAM, compute capability (`sm_XX`), architecture generation (`Blackwell`, `Ada Lovelace`, `Ampere`, `Turing`), and driver version.
- **CPU:** logical thread count, recommended inference threads (`-t`, physical-core heuristic clamped to `4..=16`), and AVX2 support.
- **RAM & Windows Commit Limit (`GlobalMemoryStatusEx`):** physical RAM and total commit limit (`RAM + pagefile`).
  If the commit limit is less than `RAM + 12 GB`, the wizard flags a red warning and provides a one-click copyable Admin PowerShell command to create a fixed 32 GB pagefile (preventing Windows CUDA `out of memory` failures).
- **Installed runtimes & tools:** checks for Basalt (+ `.venv`), `llama-server.exe`, LM Studio (`lms.exe`), `python`, `uv`, `hf`, `opencode`, and `curl.exe`.

## Step 2: Backend Recommendations

| Backend | Eligibility | How LLM Deck installs it |
|---|---|---|
| **Basalt (NVFP4 + DFlash 2)** | **Recommended** on Blackwell (RTX 50xx, `sm_12.0+`), >= 12 GB VRAM, >= 24 GB RAM | One-click built-in install: downloads Basalt `v0.7.0` + CUDA `13.5` runtime DLLs, creates Python 3.12 `.venv` via `uv`/`python`, and writes a hardware-tuned `basalt_config.json`. |
| **llama.cpp (CUDA 13.5)** | **Recommended** on all non-Blackwell GeForce GPUs; **Supported** fallback on Blackwell | One-click built-in install: downloads `llama.cpp b12991` (CUDA 13.5) + `cudart` DLLs and unpacks to `<root>\llama.cpp`. |
| **LM Studio** | **Supported** GUI alternative on all GeForce GPUs | Displays copyable `winget install -e --id ElementLabs.LMStudio` and `lms server start` commands plus docs link. |

## Step 3: Model & Parameter Recommendations by Tier

`src/recommend.rs` selects models and computes tuned runtime flags for your exact GPU and RAM:

- **Blackwell 16 GB+ VRAM & 24 GB+ RAM (RTX 5070 Ti / 5080 / 5090):**
  - `Qwen4-35B-A3B NVFP4` on Basalt (`256k` ctx on 16 GB, `512k` on 24 GB+, `resident-budget-gib` scaled by RAM).
  - `Qwen4-35B-A3B UD-IQ4_XS` on `llama.cpp` (`--n-cpu-moe` set to `26` on 16 GB, `12` on 24 GB, `0` on 32 GB+; `-ub 4096`; `q8_0` KV; MTP off to avoid VRAM spill).
  - `Qwen3.6-35B-A3B UD-Q4_K_XL`, `Qwen3.8-27B UD-IQ3_S`, and `Devstral Small 2 24B IQ4_XS`.
- **Non-Blackwell 16 GB+ VRAM (RTX 4080 / 4070 Ti Super / 4090 / 3090):**
  - `Qwen4-35B-A3B UD-IQ4_XS` (when RAM >= 24 GB), `Qwen3.6-35B-A3B`, `Qwen3.8-27B`, and `Devstral Small 2 24B` on `llama.cpp`.
- **12 GB VRAM (RTX 4070 / 4070 Super / 3060 12G / 5070):**
  - `Qwen2.5-Coder-14B Q4_K_M` (`32k` ctx, 100% in VRAM).
- **8 GB VRAM (RTX 4060 / 3070 / 5060):**
  - `Qwen2.5-Coder-7B Q4_K_M` (`32k` ctx, 100% in VRAM).

All downloads use Windows' built-in `curl.exe -L -C -` with live MB and percentage progress bars and a **Cancel** button.
Cancelled or interrupted downloads leave `.part` files intact so clicking **Download** again resumes from where it stopped.

## Step 4: Client Integration & Direct Execution

- Clicking **Apply to opencode.json** merges the hardware-recommended providers into `%USERPROFILE%\.config\opencode\opencode.json` (creating a timestamped `.bak-*` backup first), including the `reasoningEffort: "high"` fix for `llama.cpp` Qwen4 and `{file:<root>/api-keys.txt}` authentication.
- Starting any model in **Overview** or the **Setup Wizard** spawns `basalt.exe` or `llama-server.exe` directly from Rust with the hardware-tuned arguments - no external PowerShell scripts are required.
