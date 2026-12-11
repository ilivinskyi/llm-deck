# LLM Deck

Lightweight native Windows desktop app in Rust (`tao` + `wry` WebView2 + `tray-icon`) for onboarding and running local LLM servers on any NVIDIA GeForce GPU without juggling terminals, flags, or browser tabs.

![LLM Deck](assets/screenshot.png)

## Why LLM Deck?

Running local LLMs on Windows usually means hunting for the right CUDA build, tuning offload flags, configuring pagefiles, and wiring up every AI coding client by hand.
LLM Deck scans your hardware, installs the best local inference engine for your GPU, downloads top-ranked models with resumable transfers, and gives you copy-paste setup snippets for popular AI coding harnesses.

## Supported GPUs & Backends

| GPU Generation | Recommended Engine | Included Setup |
|---|---|---|
| **RTX 50xx (Blackwell, `sm_12.0+`)** | **Basalt v0.7.3** (`NVFP4` / `MXFP8` + DFlash 2) | One-click built-in install + `llama.cpp` CUDA 13.5 + LM Studio guide |
| **RTX 40xx (Ada Lovelace, `sm_8.9`)** | **Basalt-Ada v0.7.2-ada.6** (`UD-Q5_K_XL` + DFlash 2) | One-click built-in install + `llama.cpp` CUDA 13.5 + LM Studio guide |
| **RTX 20xx / 30xx & GTX 16xx (`sm_7.5` - `sm_8.6`)** | **`llama.cpp` CUDA 13.5** | One-click built-in install + LM Studio guide |
| **GTX 10xx (Pascal, `sm_6.1`)** | **`llama.cpp` CUDA 12.4** | One-click built-in install (Flash Attention auto-disabled) + LM Studio guide |

## Key Features

- **Hardware-Aware Setup Wizard:**
  - Scans your GeForce GPU (`nvidia-smi` model, VRAM, compute capability, desktop vs laptop), CPU threads, RAM capacity and DDR4/DDR5 speed, and Windows pagefile/commit headroom.
  - Installs **Basalt**, **Basalt-Ada**, or **`llama.cpp`** with CUDA runtime DLLs in one click, and includes **LM Studio** quick-install instructions as a GUI alternative.
  - Recommends curated models matched to your VRAM + RAM tier, plus a live **Popular on Hugging Face** (`unsloth` / `lmstudio-community`) browser with automatic hardware-fit badges.
- **Popular AI Harness Setup (Step 4):**
  - Ready-to-paste snippets auto-filled with your port, model ID, and API key path for **OpenCode**, **Claude Code** (native Anthropic API on Basalt), **Cline / Roo Code / Kilo Code**, and **Aider / Continue / OpenAI-compatible** clients.
  - Includes a **Universal Auto-Setup Prompt** you can paste into any AI coding agent to configure itself automatically.
- **Overview & Telemetry:**
  - Live GPU VRAM, utilization, temperature, power draw, system RAM, and Windows commit limit.
  - Active server card with Local & LAN URLs, one-click API key copy, **Test Inference** latency/speed ping, and `opencode` launcher.
  - Clean preset grid showing installed models by default with a **Show all** toggle.
- **Embedded Basalt UI, Logs, Stats & Settings:**
  - Native child WebView2 for Basalt's live stats dashboard (`http://127.0.0.1:8085/`).
  - Live log tail with substring filter and warning/error highlighting.
  - Rolling SVG sparklines (VRAM, free RAM, decode `t/s`) and persistent session history.
  - Built-in `basalt_config.json` editor with JSON validation and automatic backups, plus system tray and single-instance support.

## Keyboard Shortcuts

- `Ctrl+1` .. `Ctrl+6` - switch between Overview, Setup Wizard, Basalt UI, Logs, Stats, and Settings.
- `Ctrl+R` - reload the embedded Basalt WebView when on the Basalt UI tab.

## Hardware & Liability Disclaimer

> [!WARNING]
> **Use at your own risk.**
> LLM Deck is solely an unofficial desktop launcher and control-panel wrapper around third-party inference engines (`Basalt`, `Basalt-Ada`, `llama.cpp`) and third-party model weights.
> It does not overclock, undervolt, or modify GPU BIOS/fan settings, and is provided **"as is"** without warranty of any kind.
> The author is not responsible for any hardware damage, thermal wear, data loss, or system instability.

Running local LLMs places sustained, continuous load on your GPU, VRAM, power delivery, and storage (unlike bursty gaming workloads).
Before running long sessions, keep these practical checks in mind:
- **Power connectors (especially 12VHPWR / 12V-2x6 on 350W-600W GPUs):** Make sure the power cable is fully seated with no sharp bends, as loose high-current connectors have been known to overheat or melt under sustained compute loads.
- **Thermals & power limits:** Monitor GPU core and VRAM temperatures (e.g. with HWiNFO64) and consider a mild power limit (15-20% lower TDP) on high-wattage cards for cooler, quieter operation with minimal speed loss.
- **SSD wear:** Avoid running models that heavily thrash your Windows swap/pagefile; keep models on a cooled NVMe SSD with plenty of free headroom.

## Download & Install

Grab the latest build from [GitHub Releases](https://github.com/ilivinskyi/llm-deck/releases):

- **`LLM-Deck-Setup-0.5.2.exe`** - standard per-user Windows installer (no admin required, adds Start Menu / Desktop shortcuts and optional autostart).
- **`LLM-Deck-v0.5.2-portable.exe`** - standalone single-file portable executable (no external DLLs needed; copy anywhere and run).
- **`LLM-Deck-v0.5.2-win64.zip`** - portable zip bundle with `install.ps1` / `uninstall.ps1`.

### Install from source or zip

```powershell
powershell -ExecutionPolicy Bypass -File .\installer\install.ps1 -Launch
```

Pass `-AutoStart` to launch at Windows login, or `-NoDesktop` to skip the Desktop shortcut.
Uninstall anytime from Windows Settings -> Apps -> Installed Apps -> **LLM Deck**.

## Build from Source

Requires Rust (`x86_64-pc-windows-gnu` or `msvc`), `windres` (for embedding the icon/version info on GNU toolchains), and Windows WebView2 Runtime (preinstalled on Windows 11).

```powershell
cargo test
cargo build --release
.\target\release\llm-deck.exe
```

To package all release artifacts (zip, portable `.exe`, and Inno Setup installer if `iscc` is installed):

```powershell
powershell -ExecutionPolicy Bypass -File .\installer\build-release.ps1
```

## Documentation

- [docs/HARDWARE_MATRIX.md](docs/HARDWARE_MATRIX.md) - GeForce GTX 10xx - RTX 50xx (Desktop & Laptop) and 8/16/32/64 GB DDR4/DDR5 tuning research.
- [docs/SETUP_WIZARD.md](docs/SETUP_WIZARD.md) - hardware detection, backend/model recommendations, and in-app downloader.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - dual-WebView2 layout, loopback HTTP API, telemetry, and persistence design.
- [CHANGELOG.md](CHANGELOG.md) - release history.
