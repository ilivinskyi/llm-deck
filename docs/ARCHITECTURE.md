# LLM Deck Architecture

## Overview

LLM Deck is a single native Windows executable (`llm-deck.exe`, ~1.5 MB) built with `tao` (windowing), `wry` (WebView2), and `tray-icon`, with zero Node.js or frontend build toolchain.

```text
+-----------------------------------------------------------------------+
|  tao::window::Window ("LLM Deck", resizable, DPI-aware, tray icon)    |
|  +-----------------------------------------------------------------+  |
|  | Main WebView2 (http://127.0.0.1:<ephemeral>/)                   |  |
|  |   Top bar (52px) + Overview / Logs / Stats / Settings tabs      |  |
|  |   +-----------------------------------------------------------+ |  |
|  |   | Basalt Child WebView2 (http://127.0.0.1:8085/)            | |  |
|  |   | Shown only when Basalt tab is active AND Basalt is loaded | |  |
|  |   +-----------------------------------------------------------+ |  |
|  +-----------------------------------------------------------------+  |
+-----------------------------------------------------------------------+
          |  fetch('/api/...')                   ^  UserEvent (proxy)
          v                                      |
+-----------------------------------------------------------------------+
|  tiny_http loopback server (127.0.0.1:0) + background 2s poller       |
|  - presets.rs:   built-in preset catalog (Basalt, Basalt-Ada, llama.cpp) |
|  - telemetry.rs: nvidia-smi, GlobalMemoryStatusEx, /health, /metrics  |
|  - manager.rs:   windowless pwsh launch, taskkill, logs, stats JSON   |
|  - settings.rs:  %APPDATA%\LLMDeck\settings.json + HKCU Run key       |
+-----------------------------------------------------------------------+
```

## Why dual child WebViews instead of an iframe

Basalt's built-in dashboard uses Server-Sent Events (`/api/state/stream`, `/api/logs/stream`), relative asset URLs, and same-origin API calls.
Embedding it in a dedicated native child WebView2 (`WebViewBuilder::new_as_child(&window)`) avoids iframe/CORS restrictions and behaves identically to a browser tab.
When the user switches tabs or resizes the window, `EventLoopProxy<UserEvent>` updates visibility and logical DPI bounds smoothly.

## Backend modules

- `src/hardware.rs` - GeForce GPU detection (`nvidia-smi` name, VRAM, compute capability, architecture), CPU thread recommendation, pagefile/commit health check, and installed backend discovery (Basalt, `llama.cpp`, LM Studio).
- `src/recommend.rs` - maps detected hardware to ranked backend recommendations, VRAM/RAM-matched model catalogs, tuned `llama.cpp` flags, and auto-generated `basalt_config.json`.
- `src/installer.rs` - background resumable downloader (`curl.exe -C -`) with live byte-level progress and cancellation, zip extraction, Basalt `.venv` bootstrap, API key generation, and `opencode.json` generator/merger.
- `src/presets.rs` - preset catalog (`basalt`, `basalt-512k`, `qwen4`, `qwen4-192k`, `35b`, `27b`, `27b-q3`, `devstral`, `coder-14b`, `coder-7b`) with ports and `opencode` model IDs.
- `src/telemetry.rs` - non-blocking hardware and server probes:
  - GPU telemetry via `nvidia-smi` with `CREATE_NO_WINDOW`.
  - RAM and commit limit via `GlobalMemoryStatusEx` (no subprocess overhead).
  - LAN IP detection via UDP socket route lookup (no packets sent).
  - Server readiness via `/health` (works identically in local and LAN API-key modes).
  - Metrics parsers for both Basalt JSON `/metrics` and `llama.cpp` Prometheus `/metrics`.
  - `ping_inference` for the one-click Test Inference check.
- `src/manager.rs` - direct engine execution (`basalt.exe` and `llama-server.exe` spawned directly with `CREATE_NO_WINDOW` and hardware-tuned args, no PowerShell wrapper required), safe log reader, `basalt_config.json` validator/backup writer, and persistent session stats (`<root>\logs\llm-deck-stats.json`).
- `src/settings.rs` - persists preferences in `%APPDATA%\LLMDeck\settings.json` and manages the `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\LLMDeck` startup entry.
- `src/api.rs` - loopback-only HTTP/JSON API serving the embedded `ui/index.html` and `/api/*` endpoints.
- `build.rs` - compiles `assets/app.rc` via `windres` (embedding `icon.ico` and Windows version info) and copies `x64\WebView2Loader.dll` next to the built `.exe`.

## Data locations

- App preferences: `%APPDATA%\LLMDeck\settings.json`.
- Session history & per-model totals: `<root>\logs\llm-deck-stats.json`.
- Server logs: `<root>\logs\*.log` and `<root>\logs\*.log.out`.
- Installed binaries (when using `installer\install.ps1`): `%LOCALAPPDATA%\LLM Deck\`.
