## **1. The Idea — Chat Brain**

An interactive, living neural-network-like visualization of your entire ChatGPT conversation history, displayed as a **native Windows desktop wallpaper**.

- Each conversation is a node.
- Semantically related conversations are connected by edges.
- Stronger similarities produce stronger connections.
- Related conversations naturally form clusters.
- Nodes can be clicked to explore conversations and open them in ChatGPT.
- Optional subtle animations make the graph feel alive.
- Everything runs locally, prioritizing minimal CPU, GPU, and RAM usage.

## **2. What's Needed**

- **ChatGPT Export:** Import `conversations.json` from OpenAI's data export.
- **Parsing:** Extract conversation IDs, titles, timestamps, and message content. Handle message branches and non-text content.
- **Embeddings:** Use a local multilingual embedding model to represent conversation meaning numerically.
- **Similarity:** Calculate cosine similarity between conversations and connect their closest semantic neighbors.
- **Adjustable similarity threshold:** Users can control the minimum cosine similarity required to display connections between conversations, dynamically changing the graph's density and visible clusters without regenerating embeddings.
- **Graph layout:** Position related nodes near each other using a force-directed algorithm, precomputed during import.
- **Incremental updates:** Detect changed conversations on subsequent exports and update their embeddings and connections.
- **Exploration:** Zoom, pan, hover, search, select nodes, and open original conversations.

**No JeV or other LLM is required.** Semantic similarity comes directly from embeddings.

## **3. The Stack — Native Rust**


| Component           | Technology                                  |
| ------------------- | ------------------------------------------- |
| Language            | **Rust**                                    |
| Rendering           | **wgpu**                                    |
| Window management   | `winit`                                     |
| Windows integration | `windows` crate (Win32 API)                 |
| Database            | SQLite + `rusqlite`                         |
| Embedding inference | ONNX Runtime (`ort`)                        |
| Embedding model     | `BAAI/bge-m3` or smaller multilingual model |
| Similarity          | Cosine similarity in Rust                   |
| Graph layout        | Force-directed algorithm in Rust            |
| Interface           | `egui`                                      |
| Concurrency         | Rust threads / Rayon                        |
| Distribution        | Native `.exe`                               |


No Electron, Node.js, browser engine, remote database, or always-running AI service.

## **4. Architecture**

```
ChatGPT Data Export
        │
        ▼
   Rust Importer
   ├── Parse conversations
   ├── Generate embeddings (ONNX)
   ├── Calculate similarity
   ├── Generate graph edges
   └── Precompute node positions
        │
        ▼
     SQLite
        │
        ▼
  Native Rust App
   ├── wgpu renderer
   ├── egui interface
   ├── Win32 wallpaper integration
   └── Interactive graph
        │
        ▼
 Windows 11 Desktop
```

The embedding model runs **only during imports**, never continuously in the background.

## **5. Caveats Requiring Special Handling**


| Challenge                         | Solution                                                                                         |
| --------------------------------- | ------------------------------------------------------------------------------------------------ |
| Windows wallpaper integration     | Attach a native window behind desktop icons using the `WorkerW`/`Progman` technique              |
| Undocumented Windows behavior     | Isolate Win32 integration in a module; handle Explorer restarts and Windows updates              |
| Desktop mouse interaction         | Use a keyboard shortcut to toggle between passive wallpaper and interactive exploration          |
| GPU consumption                   | Render only when necessary; limit FPS during animations and pause during fullscreen applications |
| Thousands of graph nodes          | GPU batching using `wgpu`; avoid individual draw calls                                           |
| Excessive graph connections       | Keep only the strongest semantic neighbors per conversation                                      |
| Long or multi-topic conversations | Embed smaller conversation segments instead of blindly embedding entire chats                    |
| Graph layout instability          | Precompute positions and preserve existing positions during incremental updates                  |
| ChatGPT export limitations        | Exports must currently be requested manually; no official continuous history sync                |
| Privacy                           | Store conversations and embeddings locally; no external AI API required                          |
| Multiple monitors and DPI         | Handle screen resolution, scaling, monitor changes, and window recreation                        |


## **6. Performance Priorities**

- **Idle:** Near-zero CPU usage, minimal GPU activity.
- **Animation:** Low-FPS, lightweight GPU rendering.
- **Import:** Temporary CPU/GPU usage for embedding and graph processing.
- **Database:** Single local SQLite file.
- **Memory:** Load only necessary graph data and cache conversation text on demand.
- **Gaming:** Automatically pause rendering when fullscreen applications are active.

## **7. Suggested Project Structure**

```
chat-brain/
├── Cargo.toml
├── assets/
│   └── models/
├── src/
│   ├── main.rs
│   ├── importer/
│   │   ├── parser.rs
│   │   └── embeddings.rs
│   ├── graph/
│   │   ├── similarity.rs
│   │   └── layout.rs
│   ├── database/
│   │   └── sqlite.rs
│   ├── renderer/
│   │   ├── gpu.rs
│   │   └── shaders.wgsl
│   ├── wallpaper/
│   │   └── windows.rs
│   └── ui/
│       └── explorer.rs
└── data/
    └── conversations.db
```

## **8. Development Order**

1. **Importer:** Parse ChatGPT exports into SQLite.
2. **Embeddings:** Generate semantic vectors locally.
3. **Graph:** Calculate similarities, edges, and spatial layout.
4. **Renderer:** Build the interactive visualization with `wgpu`.
5. **Wallpaper:** Integrate the native renderer into Windows using Win32.
6. **Optimization:** Add idle suspension, animation controls, fullscreen detection, and incremental imports.

### Running on Windows

- `cargo run -- import conversations.json` imports the export and builds the graph.
- `cargo run` opens the standalone explorer.
- `cargo run -- wallpaper` displays the map on the desktop.
  - **Desktop icons hidden** (right-click desktop → View → Show desktop icons off): the map itself is interactive. Each display's copy moves independently. **Ctrl+Alt+B**, `/` or Ctrl+F shows the search and settings panel on the desktop; the small "Chat Brain" button in the corner does the same. A right-click without dragging opens Explorer's desktop menu.
  - **Desktop icons shown**: the map stays behind the icons and ignores the mouse. **Ctrl+Alt+B** opens the explorer as a window; press it again, or close the window, to return.
  - **Settings → Quit Chat Brain** ends the session.

The map is a 3D structure: the force-directed layout runs in three dimensions, and the view is a perspective camera orbiting it, with farther nodes smaller and fading into the background. A database from an earlier 2D version is upgraded and laid out again in 3D the first time the viewer starts; no re-import is needed.

Controls: drag to turn the structure, right-drag (or Shift-drag) to move it, scroll to zoom towards the pointer, click a node to read it. F fits the map, R resets the viewing angle, arrow keys (or Q and E) turn it, Esc clears search and selection (and hides the desktop panel). The wallpaper's slow spin turns the structure around its vertical axis.

**Settings** (saved in the database): node size, link brightness, color by map region or conversation age, titles, which displays show the wallpaper (primary, one chosen display, a copy on every display, or stretched across all), an optional slow spin, and whether the map takes the mouse on the desktop while icons are hidden. The viewing angle is shared by the explorer and the wallpaper.

Wallpaper mode does not change your saved Windows background; displays not chosen keep it. It needs Explorer's desktop shell and retries the attachment if Explorer or the display layout changes. Run it as the same user as Explorer, without elevation.

**End goal:** A completely native, lightweight Rust application that turns your ChatGPT history into an organically connected, interactive knowledge graph living directly on your Windows desktop.