#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod database;
mod graph;
mod importer;
mod renderer;
mod settings;
mod sync;
mod telemetry;
mod ui;
mod wallpaper;

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

const DB_REL: &str = "data/conversations.db";
const MODEL_REL: &str = "assets/models/multilingual-e5-small";
const SAMPLE_REL: &str = "conversations.json";

/// Resolves a project-relative path from CWD first, then near the executable (so shortcuts
/// and Windows Startup launch with the right database and model even when CWD is System32).
fn resolve_asset(rel: &str, check: impl Fn(&Path) -> bool) -> PathBuf {
    let direct = PathBuf::from(rel);
    if check(&direct) {
        return direct;
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let candidate = ancestor.join(rel);
            if check(&candidate) {
                return candidate;
            }
        }
    }
    // Avoid creating `data/` inside System32 when launched from Windows Startup before a DB exists.
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        return exe_dir.join(rel);
    }
    direct
}

fn usage() -> &'static str {
    if cfg!(windows) {
        "usage: chat-brain [--db <file>] [--model <dir>] [wallpaper | relayout | import <conversations.json | export-dir>]"
    } else {
        "usage: chat-brain [--db <file>] [--model <dir>] [relayout | import <conversations.json | export-dir>]"
    }
}

fn main() -> Result<()> {
    #[cfg(all(windows, not(debug_assertions)))]
    let attached_console = {
        // Release builds use the Windows GUI subsystem so boot-time wallpaper launches have zero
        // console window flash; attach to a parent terminal only when invoked with CLI commands.
        let wants_console = std::env::args()
            .skip(1)
            .any(|a| matches!(a.as_str(), "-h" | "--help" | "import" | "relayout"));
        if wants_console {
            unsafe {
                windows::Win32::System::Console::AttachConsole(
                    windows::Win32::System::Console::ATTACH_PARENT_PROCESS,
                )
                .is_ok()
            }
        } else {
            false
        }
    };

    let res = run();

    #[cfg(all(windows, not(debug_assertions)))]
    if let Err(ref err) = res
        && !attached_console
    {
        show_windows_error(&format!("{err:#}"));
    }

    res
}

#[cfg(all(windows, not(debug_assertions)))]
fn show_windows_error(message: &str) {
    use windows::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MessageBoxW};
    use windows::core::PCWSTR;

    let text: Vec<u16> = message.encode_utf16().chain(std::iter::once(0)).collect();
    let title: Vec<u16> = "Chat Brain".encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        let _ = MessageBoxW(None, PCWSTR(text.as_ptr()), PCWSTR(title.as_ptr()), MB_OK | MB_ICONERROR);
    }
}

fn run() -> Result<()> {

    let mut raw = std::env::args().skip(1);
    let mut db_override: Option<PathBuf> = None;
    let mut model_override: Option<PathBuf> = None;
    let mut positional = Vec::new();
    while let Some(arg) = raw.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            "--db" => db_override = Some(PathBuf::from(raw.next().ok_or_else(|| anyhow::anyhow!("--db needs a path"))?)),
            "--model" => {
                model_override = Some(PathBuf::from(raw.next().ok_or_else(|| anyhow::anyhow!("--model needs a path"))?))
            }
            a if a.starts_with("--db=") => db_override = Some(PathBuf::from(&a["--db=".len()..])),
            a if a.starts_with("--model=") => model_override = Some(PathBuf::from(&a["--model=".len()..])),
            a if a.starts_with('-') => bail!("unknown flag `{a}`\n{}", usage()),
            _ => positional.push(arg),
        }
    }

    // Validate command before opening/creating the SQLite database file.
    enum Action {
        Import(String),
        Relayout,
        Run { wallpaper: bool },
    }
    let action = match positional.as_slice() {
        [command, export] if command == "import" => Action::Import(export.clone()),
        [command] if command == "relayout" => Action::Relayout,
        [] => Action::Run { wallpaper: false },
        [mode] if cfg!(windows) && mode == "wallpaper" => Action::Run { wallpaper: true },
        _ => bail!("{}", usage()),
    };

    let db_path = db_override.unwrap_or_else(|| resolve_asset(DB_REL, Path::exists));
    let model_dir = model_override.unwrap_or_else(|| {
        resolve_asset(MODEL_REL, |dir| dir.join("model.onnx").is_file() && dir.join("tokenizer.json").is_file())
    });
    let mut db = database::sqlite::open(&db_path)?;

    match action {
        Action::Import(export) => {
            let stats = importer::import_with_progress(&mut db, Path::new(&export), |done, total, name| {
                if total > 1 {
                    print!("\rparsing exports: {done}/{total} ({name})   ");
                    let _ = std::io::stdout().flush();
                }
            })?;
            if stats.files > 1 {
                println!();
            }
            println!(
                "imported {export} ({} {}): {} new, {} updated, {} unchanged, {} without text, {} without id",
                stats.files,
                if stats.files == 1 { "file" } else { "files" },
                stats.inserted,
                stats.updated,
                stats.unchanged,
                stats.empty,
                stats.missing_id
            );
            let stats = importer::embed_pending(&mut db, &model_dir, |done, total| {
                print!("\rembedding segments: {done}/{total}");
                let _ = std::io::stdout().flush();
            })?;
            if stats.embedded_segments > 0 {
                println!();
            }
            if stats.reset {
                println!("embedding model or chunking changed: rebuilt all segments");
            }
            println!(
                "chunked {} conversations, embedded {} segments",
                stats.chunked_conversations, stats.embedded_segments
            );
            if database::sqlite::graph_is_stale(&db)? {
                let graph = graph::rebuild(&mut db)?;
                println!(
                    "graph: {} nodes, {} candidate edges, {} newly placed",
                    graph.nodes, graph.edges, graph.placed
                );
            }
            let count: i64 = db.query_row("SELECT COUNT(*) FROM conversations", [], |row| row.get(0))?;
            println!("{}: {count} conversations", db_path.display());
        }
        Action::Relayout => {
            println!("recomputing 3D layout from scratch…");
            let stats = graph::relayout(&mut db)?;
            println!("graph: {} nodes, {} candidate edges, {} placed", stats.nodes, stats.edges, stats.placed);
        }
        Action::Run { wallpaper } => {
            // First-run portable experience: if the database is empty and the bundled sample
            // `conversations.json` sits alongside the executable, seed it automatically so double-
            // clicking opens a working 3D map right away (replaced automatically on first real import).
            if database::sqlite::conversation_count(&db)? == 0 {
                let sample = resolve_asset(SAMPLE_REL, Path::is_file);
                if sample.is_file() {
                    importer::import_sample_seed(&mut db, &sample)?;
                    importer::embed_pending(&mut db, &model_dir, |_, _| {})?;
                    let _ = graph::rebuild(&mut db)?;
                }
            }
            // A layout from an older version (2D) or an interrupted import is rebuilt
            // from the stored embeddings; this needs no model and takes seconds.
            if database::sqlite::graph_is_stale(&db)? {
                println!("laying out the map in 3D…");
                let graph = graph::rebuild(&mut db)?;
                println!("graph: {} nodes, {} candidate edges", graph.nodes, graph.edges);
            }
            let graph = graph::Graph::load(&db)?;
            if graph.nodes.is_empty() {
                bail!("no graph yet; run `chat-brain import <conversations.json>` first");
            }
            app::run(db, graph, db_path, model_dir, wallpaper)?;
        }
    }
    Ok(())
}
