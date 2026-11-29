<div align="center">

# Chat Brain

**An interactive 3D semantic map of your ChatGPT history — built in native Rust as a desktop explorer and live Windows wallpaper.**

[![Release](https://img.shields.io/github/v/release/yuri-araujo/chat-brain?label=Download&color=2ea043)](https://github.com/yuri-araujo/chat-brain/releases/latest)
[![Rust](https://img.shields.io/badge/Rust-2024%20(1.92%2B)-orange?logo=rust)](https://www.rust-lang.org/)
[![Platform](https://img.shields.io/badge/Windows-10%20%2F%2011-0078D6?logo=windows)](https://github.com/yuri-araujo/chat-brain/releases/latest)
[![Rendering](https://img.shields.io/badge/GPU-wgpu%20%2B%20egui-6e56cf)](https://wgpu.rs/)
[![Privacy](https://img.shields.io/badge/100%25%20Local-SQLite%20%2B%20ONNX-2ea043)](#privacy)

<br />

![Chat Brain 3D semantic map orbiting animation](docs/media/demo.gif)

*Rendered using the generic 20-conversation sample dataset included in [`conversations.json`](conversations.json).*

</div>

---

## Overview

**Chat Brain** embeds your ChatGPT conversations locally on your machine, connects semantically related threads, clusters them into topics, and renders them as a GPU-accelerated 3D constellation using **wgpu** and **egui**.

- **Every node** is a conversation.
- **Every filament** links semantically related chats by cosine similarity, filterable in real time.
- **Run it two ways:** as a standalone desktop window or attached behind your desktop icons as a **live Windows wallpaper** with a system tray icon and global hotkey (`Ctrl+Alt+B`).
- **No Electron, no cloud APIs, no telemetry:** one native executable, one local SQLite file, and local ONNX embeddings that only run during imports or syncs.

---

## Gallery

| **Obsidian · 3D Spectrum · Nebula** | **Topic Islands · Prismatic · Jelly Pools** |
| :---: | :---: |
| ![Obsidian dark theme overview](docs/media/overview.png) | ![Topic Islands and Jelly Pools](docs/media/jelly-pools.png) |
| **Rosé Pine · Semantic Globe · Orbital Halos** | **Paper Light · Botanical · Glass Orbs** |
| ![Rosé Pine Semantic Globe with Orbital Halos](docs/media/globe-rosepine.png) | ![Paper light theme with Glass Orbs](docs/media/light-theme.png) |

---

## Features

- **Local Semantic Pipeline:** Splits long chats into token-aware segments, generates 384-dim vectors locally with `intfloat/multilingual-e5-small` (quantized ONNX), links top-K nearest neighbors, and precomputes 3D layouts (`ForceAtlas2`, `Neural Web` LinLog, or `Embedding PCA`).
- **7 Live-Morphable 3D Structures (`G`):** Smoothly morph between *Nebula*, *Anatomical Cortex*, *Semantic Globe*, *Spiral Galaxy*, *Time Helix*, *Topic Islands (Archipelago)*, and *Neural Torus*.
- **Semantic Topics & Jelly Pools (`J`):** Automatically detects topic clusters, lets you merge/split concepts hierarchically (`1..=max`), and optionally wraps clusters in translucent GPU metaball "jelly pools".
- **Full-Text Search & Conversation Inspector (`/` or `Ctrl+F`):** Powered by SQLite FTS5. Click any node to read its transcript, copy messages or code blocks, traverse nearest neighbors, or jump straight to `chatgpt.com/c/<id>`.
- **Timeline & Insights:** Filter by `All / 30d / 90d / 1y`, watch a chronological **Replay** of your knowledge graph growing over time, highlight conversations from today (`D`), and view customizable stats in the Insights card.
- **Deep Customization:** 27 curated dark & light themes, 9 accents, 7 color palettes, 5 color modes (*3D Spectrum*, *Semantic Topics*, *Conversation Age*, *Activity & Hubs*, *Time of Day*), 8 GPU node shapes, 4 backdrops, and 15 bundled/system fonts.
- **Live Windows Wallpaper & Zero-Idle Mode (`P`):** Attaches behind desktop icons (`WorkerW`), supports multi-monitor setups (*Primary*, *Each*, *Span*, or specific monitor), **suspends completely during fullscreen & borderless-fullscreen games** (destroys the wallpaper window and releases the entire DX12 GPU device, parks telemetry, and defers background sync), pauses animations on battery, and includes one-key **Still / Performance Mode (`P`)**.
- **Live Browser Auto-Sync (Optional):** Companion WebExtension in [`extension/`](extension/) passively captures new/edited chats from `chatgpt.com` into your local map over `127.0.0.1:47832`.

---

## Quick Start

### Option 1: Portable Windows Release (Recommended — Zero Setup)

Download the all-in-one portable zip from **[GitHub Releases](https://github.com/yuri-araujo/chat-brain/releases/latest)** (`chat-brain-vX.Y.Z-windows-x86_64.zip`). It already bundles `chat-brain.exe`, `DirectML.dll`, all 15 fonts, the local `multilingual-e5-small` ONNX embedding model, the companion browser extension, and the 20-chat sample dataset — **no Rust, no terminal, and no extra downloads required**.

1. **Unzip** the archive anywhere (e.g. `C:\Apps\chat-brain\`).
2. **Launch:**
   - Double-click **`chat-brain.exe`** to open the standalone 3D explorer, **or**
   - Double-click **`Start Wallpaper.cmd`** to run directly as your live Windows desktop wallpaper.
   - On first launch, Chat Brain automatically loads the bundled 20-conversation sample map so you can explore right away.
3. **Load your own ChatGPT history:**
   - In ChatGPT, go to **Settings → Data controls → Export data**, download the `.zip` from your email, and extract it.
   - **Drag and drop** `conversations.json` (or the whole extracted export folder) directly onto the Chat Brain window.
   - Your real conversations automatically replace the 20 sample chats while keeping any visual settings you already customized. Future drops or browser syncs are incremental (unchanged chats are skipped via BLAKE3 hashes).

---

### Option 2: Build from Source

<details>
<summary>Expand build-from-source instructions (Rust 1.92+)</summary>

#### Prerequisites

- **Windows 10 / 11** with a DirectX 12 / Vulkan-capable GPU (standalone window mode also builds on other platforms; live wallpaper and system tray are Windows-only)
- **Rust 1.92+** ([install via rustup](https://rustup.rs/))

#### 1. Clone and download the local embedding model

Model weights are not checked into git. Download the quantized `multilingual-e5-small` ONNX model and tokenizer into `assets/models/multilingual-e5-small/`:

**PowerShell (Windows):**
```powershell
git clone https://github.com/yuri-araujo/chat-brain.git
cd chat-brain

New-Item -ItemType Directory -Force -Path assets\models\multilingual-e5-small | Out-Null
Invoke-WebRequest -Uri "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx" -OutFile "assets\models\multilingual-e5-small\model.onnx"
Invoke-WebRequest -Uri "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/tokenizer.json" -OutFile "assets\models\multilingual-e5-small\tokenizer.json"
```

**curl:**
```bash
mkdir -p assets/models/multilingual-e5-small
curl -L "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx" -o assets/models/multilingual-e5-small/model.onnx
curl -L "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/tokenizer.json" -o assets/models/multilingual-e5-small/tokenizer.json
```

#### 2. Build and run

```powershell
cargo build --release

# Opens right away with the bundled 20-conversation sample map on first run:
.\target\release\chat-brain.exe

# Or import your own ChatGPT export via CLI:
.\target\release\chat-brain.exe import path\to\chatgpt-export
```

#### 3. Package a local portable zip or cut a GitHub Release

```powershell
# Build a local all-in-one zip in dist/:
.\scripts\package-release.ps1

# Cut an automated GitHub Release via GitHub Actions:
git tag v0.1.0
git push origin v0.1.0
```

</details>

---

## Live Desktop Wallpaper Mode (Windows)

Launch Chat Brain directly behind your desktop icons:

```powershell
.\target\release\chat-brain.exe wallpaper
```

- **Toggle interactive mode:** Press **`Ctrl+Alt+B`** (falls back to `Ctrl+Alt+Shift+B` if taken) or left-click the **Chat Brain system tray icon** to open search, panels, and settings.
- **Close vs. Quit:** Closing the Explorer window (`×`) returns cleanly to your desktop wallpaper without exiting. To exit completely, right-click the tray icon and choose **Quit Chat Brain**.
- **Game-safe fullscreen suspend:** Enabled by default (**Settings → Wallpaper → Suspend during fullscreen games**). Detects both exclusive Direct3D and borderless/windowed-fullscreen games or apps, detaches and destroys the wallpaper window, releases the entire DirectX 12 GPU device/context and VRAM, parks telemetry, and defers browser-sync ONNX embedding until you exit or Alt-Tab back to desktop.
- **Auto-start with Windows:** Right-click the tray icon → **Start Wallpaper with Windows** (or toggle it under **Settings → Wallpaper**). This registers `chat-brain.exe wallpaper` under `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` — release builds use the Windows GUI subsystem so boot launches have zero console flash.
- **Switch from window mode:** If you opened a standalone window, right-click the tray icon → **Run as Desktop Wallpaper**.

---

## Companion Browser Extension (Live Auto-Sync)

> [!WARNING]
> **Unofficial & Terms of Use notice:** This companion extension is completely optional and is **not affiliated with or endorsed by OpenAI**. It intercepts and fetches your own conversation data from the `chatgpt.com` web interface using undocumented internal endpoints, which **may violate OpenAI's Terms of Use** (specifically restrictions against automated or programmatic extraction of data from the web interface) and could break when ChatGPT changes or trigger rate limits / account restrictions. **Use at your own risk.**
>
> For the officially supported, ToS-compliant workflow, skip the extension and use ChatGPT's built-in **Settings → Data controls → Export data**, then drag and drop `conversations.json` into Chat Brain.

Instead of manually re-exporting from ChatGPT, you can install the zero-build companion extension in [`extension/`](extension/) (supports **Firefox Nightly / 128+** and **Brave / Chrome / Edge**):

1. Open Chat Brain → **Settings → Browser Sync**, verify the local sync server (`127.0.0.1:47832`) is enabled, and click **Copy token**.
2. Load the [`extension/`](extension/) folder in your browser (see [`extension/README.md`](extension/README.md) for exact Firefox Nightly and Chromium steps).
3. Click the **Chat Brain Sync** toolbar icon, paste your token, and click **Save & test**.

New and edited conversations on `chatgpt.com` sync automatically in the background (with an offline queue when Chat Brain isn't running), or on demand via **Refresh chats**.

---

## CLI Reference

```text
chat-brain [--db <file>] [--model <dir>] [wallpaper | relayout | import <conversations.json | export-dir>]
```

| Command / Flag | Description |
| :--- | :--- |
| *(no command)* | Open the standalone 3D explorer window |
| `wallpaper` | Run as a live Windows desktop wallpaper with system tray icon |
| `import <path>` | Parse a `conversations.json` file or export directory, embed new/changed segments, and update the 3D graph |
| `relayout` | Recompute the base 3D coordinates from stored embeddings (no model required) |
| `--db <file>` | Use a custom SQLite database path (default: `data/conversations.db`) |
| `--model <dir>` | Use a custom ONNX model directory (default: `assets/models/multilingual-e5-small`) |

For local development with automatic rebuild & restart on `.rs` edits (WGSL shaders hot-reload live without restarting), run `.\watch` (wallpaper mode) or `.\watch window`.

---

## Keyboard & Mouse Controls

| Input | Action |
| :--- | :--- |
| **Left drag** | Orbit camera (pivots around the selected node if one is focused) |
| **Right / Middle / Shift + drag** | Pan across 3D space |
| **Scroll wheel** or **`+` / `-`** | Zoom in / out |
| **`Q` / `E`** or **Arrow keys** | Orbit camera via keyboard |
| **`/`** or **`Ctrl+F`** | Focus full-text search |
| **`F`** or **`Home`** | Center and fit entire graph |
| **`R`** | Reset camera angle |
| **`1` – `5`** | Color mode: *3D Spectrum · Semantic Topics · Age · Activity & Hubs · Time of Day* |
| **`C`** | Cycle color palette |
| **`G`** | Morph to next 3D brain structure |
| **`S`** / **`B`** / **`T`** | Cycle node shape · backdrop · toggle light/dark theme |
| **`J`** | Toggle Cluster Jelly Pools |
| **`D`** | Toggle Highlight Today |
| **`P`** | Toggle Still / Performance Mode (zero idle GPU usage) |
| **`Esc`** | Close help popover, clear search/selection, or hide panel |
| **`Ctrl+Alt+B`** *(global)* | Toggle interactive Explorer in Windows wallpaper mode |

---

## Architecture

```text
ChatGPT Export / Browser Extension (127.0.0.1:47832)
        │
        ▼
  src/importer/   ── Parse JSON · Token-aware chunking · ONNX Runtime (multilingual-e5-small)
        │
        ▼
  src/graph/      ── Top-K cosine similarity · 3D layout · Topic clustering · Ward hierarchy
        │
        ▼
  src/database/   ── Single local SQLite DB (conversations, messages, FTS5, segments, edges)
        │
        ▼
  src/renderer/   ── Batched wgpu 29 WGSL pipelines (backdrop, jelly pools, edges, sparks, halos)
  src/ui/         ── Smoked-glass egui 0.35 interface (27 themes, 15 fonts, Insights & System HUD)
  src/wallpaper/  ── Win32 WorkerW desktop host, system tray icon, global hotkey, Startup registry
```

---

## Privacy

- All conversations, message text, FTS5 indexes, and embeddings stay in a single local SQLite file (`data/conversations.db`, gitignored by default).
- Embedding inference runs **100% locally** via ONNX Runtime — no API keys and no network requests (aside from manually downloading the open-source model weights during setup).
- The optional browser sync listener binds strictly to loopback (`127.0.0.1`), validates browser-extension origins, and requires a randomly generated per-install bearer token checked in constant time.
