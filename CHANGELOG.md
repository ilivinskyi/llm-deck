# Changelog

## 0.6.0 - 2026-12-11

- **Import pre-downloaded models (`.gguf` & `.basalt`):** Click **Import Model...** in Overview to pick any local `.gguf` or `.basalt` file; LLM Deck reads the GGUF binary header (`general.name`, `general.architecture`, `context_length`, `expert_count`), sums split shards, and auto-generates a hardware-tuned preset in `custom-presets.json` without copying the file.
- **Model manager:** Installed preset cards now show actual disk size, a **Delete** button (with confirmation, blocked while running), one-click **Install** when the model is present but its backend isn't, and an **Open Models Folder** shortcut.
- **Port-in-use guard & inline crash diagnostics:** Checks if the target port is already occupied before launching, surfaces the last 3 log lines in the Overview error banner on startup failure, and adds a redacted **Copy Diagnostics** button.
- **Basalt config selector in Settings:** Switch between `basalt_config.json`, `basalt_config.mxfp8.json`, and `basalt_config.ada.json` in the built-in JSON editor.
- **On-demand Check for Updates:** Checks GitHub latest releases for `LLM Deck`, `Basalt`/`Basalt-Ada`, and `llama.cpp` from Settings.

## 0.5.2 - 2026-12-11

- **Auto-stop on quit:** Exiting LLM Deck (closing the window when minimize-to-tray is off, or clicking Quit in tray/Settings) now cleanly stops running `basalt.exe` / `llama-server.exe` processes and frees VRAM.
- **Pre-download disk space guard:** Checks free space on the target drive before starting curated or Live HF model downloads (requires model size + 2 GB headroom).
- **Hardware & liability disclaimer:** Added a concise non-intrusive footer disclaimer in the app and a dedicated Hardware & Liability Warning section in `README.md`.

## 0.5.1 - 2026-12-11

- Added a first-install **Choose Install Folder** prompt modal (with native Windows folder picker and live free disk space readout) that asks new users where to store engines and models before their first install or download, then saves it for the project.
- Added **Change Folder...** in Setup Wizard Step 2 and **Browse...** next to the Install Root field in Settings.

## 0.5.0 - 2026-12-11

- Added first-class **RTX 40-series (`sm_89`) `Basalt-Ada`** (`v0.7.2-ada.6`) detection, one-click installer routing, `basalt_config.ada.json` generation, and `Qwen4-35B-A3B UD-Q5_K_XL` (`basalt-ada-q5`) recommendation/preset.
- Upgraded upstream Blackwell Basalt support to **v0.7.3** and added the **`basalt-mxfp8`** (`Qwen4-35B-A3B MXFP8`, 57.6 GiB) preset and auto-config (`basalt_config.mxfp8.json`).
- Kept full **`llama.cpp`** (CUDA 13.5 / 12.4) built-in setup and **LM Studio** onboarding for RTX 20xx/30xx and GTX 10xx/16xx GPUs.
- Added an interactive **Popular Harnesses** quick-setup switcher (OpenCode, Claude Code, Cline / Roo / Kilo, Aider / Continue / OpenAI) with live URL/model snippets in Step 4 of the Setup Wizard alongside the Universal Setup Prompt.
- Added an Overview **"Show all (N hidden)"** filter toggle so only installed (or active) presets appear by default.
- Removed hardcoded personal/host defaults (`%LOCALAPPDATA%\LLMDeck\runtime` is now always the clean default root unless overridden by `LLM_ROOT` or Settings).

## 0.4.0 - 2026-12-07

- Replaced OpenCode-only Step 4 in the Setup Wizard with a **harness-agnostic Universal Setup Prompt** that configures any AI coding harness/client (OpenCode, Claude Code, Cline, Roo Code, Continue, Cursor, Aider, Zed, etc.) for the local or LAN server.
- Upgraded hardware detection (`src/hardware.rs`) to read SMBIOS RAM type (`DDR4` / `DDR5` / `LPDDR4` / `LPDDR5`), memory speed (MT/s), Laptop vs Desktop form factor, and Pascal (`sm_6.1`) CUDA 12.4 requirement (since CUDA 13 dropped GTX 10xx).
- Built-in `llama.cpp` installer now automatically downloads CUDA 12.4 on Pascal GTX 10xx and CUDA 13.5 on Turing through Blackwell.
- Replaced placeholder 8/12 GB models with Hugging Face Dec 2026 top-downloaded GGUFs (`Qwen3.5-4B`, `Qwen3.5-9B`, `Gemma 4 12B`, `Gemma 4 26B-A4B`) across 4-6 GB, 8 GB, 10-12 GB, 16 GB, and 24-32 GB VRAM tiers and 8/16/32/64 GB DDR4/DDR5 RAM configs.
- Added live Hugging Face Hub discovery (`src/hf.rs`, `GET /api/wizard/hf-popular`) to query `unsloth` and `lmstudio-community` popular GGUFs with automatic VRAM/RAM fit badges.
- Added standalone single-file portable executable (`dist\LLM-Deck-v0.4.0-portable.exe`) with zero external DLL dependencies.
- Added `docs/HARDWARE_MATRIX.md` documenting GTX 10xx-RTX 50xx desktop/laptop and DDR4/DDR5 tuning research.

## 0.3.0 - 2026-12-07

- Decoupled LLM Deck from external PowerShell launcher scripts: servers now launch `basalt.exe` and `llama-server.exe` directly from Rust with hardware-tuned flags (`--n-cpu-moe`, `-c`, `-ub`, `-ctk`, `-t`, LAN auth).
- Defaults install root to `%LOCALAPPDATA%\LLMDeck\runtime` on clean PCs (configurable via `LLM_ROOT` or Settings).
- Added GeForce hardware scanner (`src/hardware.rs`) detecting GPU model, VRAM, compute capability (`sm_XX`), architecture (Blackwell / Ada / Ampere / Turing), CPU threads, RAM, Windows pagefile/commit health, and installed backends (Basalt, `llama.cpp`, LM Studio).
- Added hardware recommendation engine (`src/recommend.rs`) suggesting the best backend and models across 8 GB, 12 GB, 16 GB, 24 GB+, and Blackwell tiers.
- Added **Setup Wizard** tab with built-in resumable backend installer (`llama.cpp` + CUDA 13.5, Basalt + `.venv` + tuned `basalt_config.json`), Hugging Face model downloader with live progress & cancel, LM Studio instructions, and one-click `opencode.json` generator/merger.
- Added `coder-14b` (12 GB VRAM) and `coder-7b` (8 GB VRAM) presets and expanded the test suite to 17 unit tests.
- Fixed single-instance activation to focus and restore the existing window when launching a second time.

## 0.2.0 - 2026-12-07

- Added custom multi-resolution app icon (`assets/icon.ico`, `assets/icon-32.rgba`) embedded in the executable PE resources, window title bar/taskbar, and system tray.
- Added system tray icon with right-click menu (Show/Hide, Start Basalt LAN, Stop Server, Quit) and configurable close-to-tray behavior.
- Added single-instance Windows mutex guard (`Local\LLMDeckSingleInstance`).
- Added **Settings** tab for LLM root path, default LAN mode, close-to-tray, Windows startup registration, stats reset, and a validating `basalt_config.json` editor with automatic backups.
- Added one-click **Test Inference** ping button on the Active Server card showing latency, reply, and decode speed.
- Added live Decode `t/s` sparkline to the Stats tab and `Ctrl+1..5` / `Ctrl+R` keyboard shortcuts.
- Added 9 unit tests covering presets, Basalt/llama.cpp metrics parsing, memory telemetry, log traversal safety, config backup/validation, and URL decoding.
- Added per-user Windows installer (`installer/install.ps1`, `installer/uninstall.ps1`), Inno Setup script (`installer/llm-deck.iss`), release packager (`installer/build-release.ps1`), and `docs/ARCHITECTURE.md`.

## 0.1.0 - 2026-12-07

- Initial Rust desktop app (`tao` + `wry` WebView2) with Overview, Basalt UI (embedded child WebView2), Logs, and Stats tabs.
- Added `build.rs` to copy `WebView2Loader.dll` next to `llm-deck.exe` on `x86_64-pc-windows-gnu`.
