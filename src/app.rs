//! Window, event loop and per-frame glue between input, egui, background imports,
//! power-aware wallpaper animation, and the 3D GPU renderer.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rusqlite::Connection;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{Window, WindowId};

use crate::database::sqlite;
use crate::graph::{self, Graph};
use crate::importer;
use crate::importer::parser::Conversation;
use crate::renderer::gpu::{DEPTH_FORMAT, Globals, Gpu, GraphRenderer};
use crate::renderer::jelly::{JellyCache, JellyView};
use crate::renderer::{self, Bounds, Camera, Highlight, Scene, SceneCache, ThemeColors, wrap_angle};
use crate::settings::{BackdropStyle, BrainStructure, ColorMode, DEFAULT_PITCH, Settings};
use crate::sync::{SyncServer, SyncState};
use crate::telemetry::TelemetryMonitor;
use crate::ui::explorer::{self, Command, Explorer};
use crate::ui::overlay::Overlay;
use crate::ui::theme::{self, Palette};
use crate::wallpaper::{self, Monitor, Region};
#[cfg(windows)]
use crate::wallpaper::tray::{TrayAction, TrayIcon};
#[cfg(windows)]
use crate::wallpaper::windows::{self as win_wp, Wallpaper};

const DRAG_THRESHOLD_PX: f32 = 4.0;
/// Zoom limits as camera distance relative to the distance that fits the whole map.
const MIN_DISTANCE_OF_FIT: f32 = 1.0 / 60.0;
const MAX_DISTANCE_OF_FIT: f32 = 3.0;
/// Radians the structure turns per pixel of drag.
const ORBIT_PER_PX: f32 = 0.006;
/// Time constant of the glide after a drag or key press, in seconds.
const INERTIA: f32 = 0.38;
/// Time constant of animated zooms and camera moves, in seconds.
const EASE: f32 = 0.11;
/// Time constant of 3D backdrop/accent palette cross-fades, in seconds.
const THEME_EASE: f32 = 0.085;
/// A drag that rested this long before release does not glide.
const REST: Duration = Duration::from_millis(80);
const KEY_TURN: f32 = std::f32::consts::PI / 12.0;
const POWER_CHECK_INTERVAL: Duration = Duration::from_secs(2);
const SYNC_DEBOUNCE: Duration = Duration::from_millis(900);
const SYNC_MAX_COALESCE: usize = 15;

pub fn run(conn: Connection, mut graph: Graph, db_path: PathBuf, model_dir: PathBuf, wallpaper: bool) -> Result<()> {
    let settings = Settings::load(&conn, graph.edges.len())?;
    graph.sync_merge_view(&settings);
    let initial_positions = graph::structure::generate(&graph, settings.structure);
    graph.apply_positions(&initial_positions);
    let initial_bounds = Bounds::of(&initial_positions);
    let builder = EventLoop::builder();
    #[cfg(windows)]
    let (mut builder, wallpaper) = {
        let mut builder = builder;
        let wallpaper = wallpaper.then(|| Wallpaper::register(&mut builder)).transpose()?;
        if let Some(wp) = wallpaper.as_ref() {
            println!("{} opens search and settings.", wp.shortcut);
        }
        (builder, wallpaper)
    };
    #[cfg(not(windows))]
    let mut builder = {
        debug_assert!(!wallpaper);
        builder
    };
    let event_loop = builder.build()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let proxy = event_loop.create_proxy();
    let sync_wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        let _ = proxy.send_event(());
    });
    let sync_state = Arc::new(SyncState::new(
        settings.browser_sync_token.clone(),
        graph.nodes.len(),
        settings.browser_sync_auto_capture,
    ));
    let (sync_tx, sync_rx) = std::sync::mpsc::channel();
    let (sync_server, sync_bind_error) = if settings.browser_sync_enabled {
        match SyncServer::start(
            settings.browser_sync_port,
            db_path.clone(),
            sync_state.clone(),
            sync_tx.clone(),
            sync_wake.clone(),
        ) {
            Ok(srv) => (Some(srv), None),
            Err(err) => {
                eprintln!("browser sync server unavailable: {err:#}");
                (None, Some(err.to_string()))
            }
        }
    } else {
        (None, None)
    };
    let telemetry = TelemetryMonitor::start(db_path.clone(), model_dir.clone(), sync_wake.clone());
    let proto_rx = if !graph.hierarchy.prototypes_ready && !graph.hierarchy.is_empty() {
        let (ptx, prx) = std::sync::mpsc::channel();
        let p_db = db_path.clone();
        let p_model = model_dir.clone();
        let p_wake = sync_wake.clone();
        std::thread::spawn(move || {
            if let Ok(vecs) = graph::hierarchy::embed_and_cache_prototypes(&p_db, &p_model) {
                let _ = ptx.send(vecs);
                p_wake();
            }
        });
        Some(prx)
    } else {
        None
    };
    #[cfg(windows)]
    let (tray_icon, tray_rx) = {
        let (tx, rx) = std::sync::mpsc::channel();
        let icon = match TrayIcon::start(tx, sync_wake.clone(), wallpaper.is_some()) {
            Ok(icon) => Some(icon),
            Err(err) => {
                eprintln!("system tray icon unavailable: {err:#}");
                None
            }
        };
        (icon, rx)
    };
    let mut app = App {
        shared: Shared {
            bounds: initial_bounds,
            positions: initial_positions.clone(),
            morph: StructureMorph::settled(settings.structure, initial_positions),
            conn,
            graph,
            db_path,
            model_dir,
            explorer: Explorer::new(),
            saved: settings.clone(),
            settings,
            #[cfg(windows)]
            wallpaper_shortcut: wallpaper.as_ref().map(|w| w.shortcut),
            #[cfg(not(windows))]
            wallpaper_shortcut: None,
            import_job: None,
            import_error: None,
            sync_state,
            sync_tx,
            sync_rx,
            sync_server,
            sync_bind_error,
            sync_wake,
            telemetry,
            proto_rx,
            pending_sync: Vec::new(),
            last_sync_received: None,
            started_at: Instant::now(),
        },
        view: None,
        error: None,
        #[cfg(windows)]
        wallpaper,
        #[cfg(windows)]
        tray_icon,
        #[cfg(windows)]
        tray_rx,
    };
    if sqlite::has_pending_embeddings(&app.shared.conn).unwrap_or(false) {
        app.shared.start_pending_embed();
    }
    event_loop.run_app(&mut app)?;
    #[cfg(windows)]
    {
        app.tray_icon = None;
    }
    app.shared.sync_server = None;
    app.shared.persist()?;
    app.error.map_or(Ok(()), Err)
}

struct ImportJob {
    status: Arc<Mutex<String>>,
    done: std::sync::mpsc::Receiver<Result<Option<Graph>>>,
    /// Only full imports and relayouts reset the camera framing; incremental browser syncs
    /// keep the user's current view untouched.
    refit_camera: bool,
}

/// Choreographed 3D sculptural morph between brain structures or base layout engines:
/// each node glides along a curved orbital arc with a subtle staggered wave delay and
/// quintic smootherstep easing so particles visibly flow and fold into the new shape.
const MORPH_DURATION_SECS: f32 = 1.25;
const MORPH_STAGGER: f32 = 0.26;
const MORPH_SWIRL_RAD: f32 = 0.58;

struct StructureMorph {
    active: BrainStructure,
    from: Vec<[f32; 3]>,
    target: Vec<[f32; 3]>,
    /// Per-node wave delay in `0..=MORPH_STAGGER` so the reshaping ripples organically across the brain.
    stagger: Vec<f32>,
    /// Shared pivot center for the curved orbital swirl arc.
    pivot: [f32; 3],
    progress: f32,
    last_frame: Option<Instant>,
}

impl StructureMorph {
    fn settled(active: BrainStructure, positions: Vec<[f32; 3]>) -> Self {
        let pivot = Bounds::of(&positions).center;
        Self {
            active,
            from: positions.clone(),
            target: positions,
            stagger: Vec::new(),
            pivot,
            progress: 1.0,
            last_frame: None,
        }
    }

    fn begin(active: BrainStructure, from: Vec<[f32; 3]>, target: Vec<[f32; 3]>, graph: &Graph) -> Self {
        let b_from = Bounds::of(&from);
        let b_to = Bounds::of(&target);
        let pivot = [
            0.5 * (b_from.center[0] + b_to.center[0]),
            0.5 * (b_from.center[1] + b_to.center[1]),
            0.5 * (b_from.center[2] + b_to.center[2]),
        ];
        let max_r = b_to.radius.max(1e-3);
        let stagger = target
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let dx = p[0] - b_to.center[0];
                let dy = p[1] - b_to.center[1];
                let dz = p[2] - b_to.center[2];
                let rad = ((dx * dx + dy * dy + dz * dz).sqrt() / max_r).clamp(0.0, 1.0);
                let cluster_phase = graph
                    .node_cluster
                    .get(i)
                    .and_then(|&cid| graph.clusters.get(cid))
                    .map_or(0.0, |c| c.hue_slot);
                ((0.68 * rad + 0.32 * cluster_phase) * MORPH_STAGGER).clamp(0.0, MORPH_STAGGER)
            })
            .collect();
        Self { active, from, target, stagger, pivot, progress: 0.0, last_frame: Some(Instant::now()) }
    }

    fn is_moving(&self) -> bool {
        self.progress < 1.0
    }
}

/// State that outlives the window, which the wallpaper session may recreate.
struct Shared {
    conn: Connection,
    graph: Graph,
    positions: Vec<[f32; 3]>,
    bounds: Bounds,
    morph: StructureMorph,
    db_path: PathBuf,
    model_dir: PathBuf,
    explorer: Explorer,
    settings: Settings,
    /// Last value written to the database.
    saved: Settings,
    wallpaper_shortcut: Option<&'static str>,
    import_job: Option<ImportJob>,
    import_error: Option<(String, Instant)>,
    sync_state: Arc<SyncState>,
    sync_tx: std::sync::mpsc::Sender<Vec<Conversation>>,
    sync_rx: std::sync::mpsc::Receiver<Vec<Conversation>>,
    sync_server: Option<SyncServer>,
    sync_bind_error: Option<String>,
    sync_wake: Arc<dyn Fn() + Send + Sync>,
    telemetry: TelemetryMonitor,
    /// Optional one-shot receiver for asynchronously embedded umbrella concept prototypes.
    proto_rx: Option<std::sync::mpsc::Receiver<Vec<Vec<f32>>>>,
    pending_sync: Vec<Conversation>,
    last_sync_received: Option<Instant>,
    started_at: Instant,
}

impl Shared {
    fn persist(&mut self) -> Result<()> {
        if self.settings != self.saved {
            self.settings.save(&self.conn)?;
            self.saved = self.settings.clone();
        }
        Ok(())
    }

    fn reload_graph(&mut self, mut graph: Graph, morph_from_previous: bool) {
        self.sync_state.set_conversation_count(graph.nodes.len());
        let target = graph::structure::generate(&graph, self.settings.structure);
        let can_morph = morph_from_previous
            && !self.settings.performance_mode
            && !self.positions.is_empty()
            && !target.is_empty();
        if can_morph {
            // Map each conversation in the reloaded graph back to its previous 3D position so
            // switching Base Layout Engines (ForceAtlas2 / LinLogWeb / Embedding PCA) morphs smoothly!
            let prev_center = self.bounds.center;
            let mut matched = 0usize;
            let from: Vec<[f32; 3]> = graph
                .nodes
                .iter()
                .map(|node| {
                    if let Some(old_idx) = self.graph.index_of(&node.id)
                        && let Some(&pos) = self.positions.get(old_idx)
                    {
                        matched += 1;
                        pos
                    } else {
                        prev_center
                    }
                })
                .collect();
            if matched * 2 >= target.len() {
                graph.apply_positions(&from);
                graph.sync_merge_view(&self.settings);
                self.positions = from.clone();
                self.bounds = Bounds::of(&target);
                self.morph = StructureMorph::begin(self.settings.structure, from, target, &graph);
                self.graph = graph;
                self.explorer.reset_after_reload(&self.graph, &self.conn);
                return;
            }
        }
        graph.apply_positions(&target);
        graph.sync_merge_view(&self.settings);
        self.positions = target.clone();
        self.bounds = Bounds::of(&self.positions);
        self.morph = StructureMorph::settled(self.settings.structure, target);
        self.graph = graph;
        self.explorer.reset_after_reload(&self.graph, &self.conn);
    }

    fn set_structure(&mut self, structure: BrainStructure, perf_mode: bool) {
        let target = graph::structure::generate(&self.graph, structure);
        self.bounds = Bounds::of(&target);
        if perf_mode || self.positions.len() != target.len() || target.is_empty() {
            self.graph.apply_positions(&target);
            self.positions = target.clone();
            self.morph = StructureMorph::settled(structure, target);
        } else {
            self.morph = StructureMorph::begin(structure, self.positions.clone(), target, &self.graph);
        }
    }

    fn step_morph(&mut self, perf_mode: bool, now: Instant) -> bool {
        if !self.morph.is_moving() {
            return false;
        }
        if perf_mode || self.morph.from.len() != self.morph.target.len() {
            self.morph.progress = 1.0;
            self.morph.last_frame = None;
            self.positions.clone_from(&self.morph.target);
            self.graph.apply_positions(&self.positions);
            return true;
        }
        let dt = self.morph.last_frame.map_or(1.0 / 60.0, |t| (now - t).as_secs_f32().min(0.05));
        self.morph.progress = (self.morph.progress + dt / MORPH_DURATION_SECS).min(1.0);
        let p = self.morph.progress;
        let span = (1.0 - MORPH_STAGGER).max(0.1);
        let piv = self.morph.pivot;
        self.positions.resize(self.morph.target.len(), [0.0; 3]);
        for (i, ((dst, &a), &b)) in self.positions.iter_mut().zip(&self.morph.from).zip(&self.morph.target).enumerate() {
            let delay = self.morph.stagger.get(i).copied().unwrap_or(0.0);
            let t = ((p - delay) / span).clamp(0.0, 1.0);
            // Quintic smootherstep: zero velocity & acceleration at departure and arrival.
            let s = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
            let lx = a[0] + (b[0] - a[0]) * s;
            let ly = a[1] + (b[1] - a[1]) * s;
            let lz = a[2] + (b[2] - a[2]) * s;
            // Curved 3D orbital swirl + subtle outward breath mid-flight (`sin(PI * s)` = 0 at ends).
            let arc = (s * std::f32::consts::PI).sin();
            if arc > 1e-4 {
                let rx = lx - piv[0];
                let ry = ly - piv[1];
                let rz = lz - piv[2];
                let angle = arc * MORPH_SWIRL_RAD;
                let (sa, ca) = angle.sin_cos();
                let breath = 1.0 + 0.085 * arc;
                *dst = [
                    piv[0] + (rx * ca - rz * sa) * breath,
                    piv[1] + ry * breath,
                    piv[2] + (rx * sa + rz * ca) * breath,
                ];
            } else {
                *dst = [lx, ly, lz];
            }
        }
        self.graph.apply_positions(&self.positions);
        self.morph.last_frame = (self.morph.progress < 1.0).then_some(now);
        true
    }

    fn reconcile_sync_server(&mut self) {
        self.sync_state.set_token(self.settings.browser_sync_token.clone());
        self.sync_state.set_auto_capture(self.settings.browser_sync_auto_capture);
        if self.settings.browser_sync_enabled {
            let needs_restart = self.sync_server.as_ref().is_none_or(|s| s.port() != self.settings.browser_sync_port);
            if needs_restart {
                self.sync_server = None;
                match SyncServer::start(
                    self.settings.browser_sync_port,
                    self.db_path.clone(),
                    self.sync_state.clone(),
                    self.sync_tx.clone(),
                    self.sync_wake.clone(),
                ) {
                    Ok(srv) => {
                        self.sync_server = Some(srv);
                        self.sync_bind_error = None;
                    }
                    Err(err) => {
                        eprintln!("browser sync server unavailable: {err:#}");
                        self.sync_bind_error = Some(err.to_string());
                    }
                }
            }
        } else {
            self.sync_server = None;
            self.sync_bind_error = None;
        }
    }

    fn request_browser_refresh(&mut self, limit: usize) {
        if !self.settings.browser_sync_enabled {
            self.settings.browser_sync_enabled = true;
            self.reconcile_sync_server();
        }
        if self.sync_server.is_some() {
            self.sync_state.request_refresh(limit);
        }
    }

    fn start_import(&mut self, export_path: PathBuf) {
        if self.import_job.is_some() {
            return;
        }
        self.import_error = None;
        self.sync_state.set_busy(true);
        let db_path = self.db_path.clone();
        let model_dir = self.model_dir.clone();
        let layout_engine = self.settings.layout_engine;
        let status = Arc::new(Mutex::new("Parsing export…".to_owned()));
        let status_bg = status.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = (|| -> Result<Option<Graph>> {
                let mut conn = sqlite::open(&db_path)?;
                let stats = importer::import_with_progress(&mut conn, &export_path, |done, total, name| {
                    *status_bg.lock().unwrap_or_else(|e| e.into_inner()) = if total > 1 {
                        format!("Parsing {done}/{total}: {name}…")
                    } else {
                        format!("Parsing {name}…")
                    };
                })?;
                *status_bg.lock().unwrap_or_else(|e| e.into_inner()) = format!(
                    "Imported {} new, {} updated — embedding…",
                    stats.inserted, stats.updated
                );
                importer::embed_pending(&mut conn, &model_dir, |done, total| {
                    *status_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                        format!("Embedding segments: {done}/{total}…");
                })?;
                if sqlite::graph_is_stale(&conn)? {
                    *status_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                        format!("Computing {}…", layout_engine.label());
                    graph::rebuild_with(&mut conn, layout_engine)?;
                }
                Ok(Some(Graph::load(&conn)?))
            })();
            let _ = tx.send(result);
        });
        self.import_job = Some(ImportJob { status, done: rx, refit_camera: true });
    }

    fn start_sync_batch(&mut self, batch: Vec<Conversation>) {
        if self.import_job.is_some() || batch.is_empty() {
            return;
        }
        self.import_error = None;
        self.sync_state.set_busy(true);
        let db_path = self.db_path.clone();
        let model_dir = self.model_dir.clone();
        let sync_state = self.sync_state.clone();
        let count = batch.len();
        let label = if count == 1 {
            "Syncing 1 conversation from browser…".to_owned()
        } else {
            format!("Syncing {count} conversations from browser…")
        };
        let status = Arc::new(Mutex::new(label));
        let status_bg = status.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = (|| -> Result<Option<Graph>> {
                let mut conn = sqlite::open(&db_path)?;
                let (stats, changed_ids) = importer::upsert_conversations(&mut conn, &batch)?;
                let changed = stats.inserted + stats.updated;
                let has_pending = sqlite::has_pending_embeddings(&conn)?;
                if changed == 0 && !has_pending {
                    let total = sqlite::conversation_count(&conn).unwrap_or(0);
                    sync_state.set_conversation_count(total);
                    return Ok(None);
                }
                *status_bg.lock().unwrap_or_else(|e| e.into_inner()) = if changed > 0 {
                    format!(
                        "Browser sync: {} new, {} updated — embedding…",
                        stats.inserted, stats.updated
                    )
                } else {
                    "Finishing pending embeddings…".to_owned()
                };
                importer::embed_pending(&mut conn, &model_dir, |done, total| {
                    *status_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                        format!("Browser sync: embedding {done}/{total}…");
                })?;
                if sqlite::graph_is_stale(&conn)? {
                    *status_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                        "Browser sync: updating 3D map…".to_owned();
                    graph::update_incremental(&mut conn, &changed_ids)?;
                }
                let summary = match (stats.inserted, stats.updated) {
                    (0, 0) => "Resumed pending chats".to_owned(),
                    (i, 0) => format!("+{i} new"),
                    (0, u) => format!("{u} updated"),
                    (i, u) => format!("+{i} new, {u} updated"),
                };
                sync_state.record_sync_result(changed, summary);
                let graph = Graph::load(&conn)?;
                sync_state.set_conversation_count(graph.nodes.len());
                Ok(Some(graph))
            })();
            let _ = tx.send(result);
        });
        self.import_job = Some(ImportJob { status, done: rx, refit_camera: false });
    }

    fn start_pending_embed(&mut self) {
        if self.import_job.is_some() {
            return;
        }
        self.import_error = None;
        self.sync_state.set_busy(true);
        let db_path = self.db_path.clone();
        let model_dir = self.model_dir.clone();
        let sync_state = self.sync_state.clone();
        let status = Arc::new(Mutex::new("Finishing pending embeddings…".to_owned()));
        let status_bg = status.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = (|| -> Result<Option<Graph>> {
                let mut conn = sqlite::open(&db_path)?;
                let embed_stats = importer::embed_pending(&mut conn, &model_dir, |done, total| {
                    *status_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                        format!("Embedding pending segments: {done}/{total}…");
                })?;
                if sqlite::graph_is_stale(&conn)? {
                    *status_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                        "Placing synced chats on 3D map…".to_owned();
                    graph::update_incremental(&mut conn, &[])?;
                }
                let graph = Graph::load(&conn)?;
                sync_state.set_conversation_count(graph.nodes.len());
                if embed_stats.embedded_segments > 0 {
                    sync_state.record_sync_result(0, format!("Placed {} pending segments", embed_stats.embedded_segments));
                }
                Ok(Some(graph))
            })();
            let _ = tx.send(result);
        });
        self.import_job = Some(ImportJob { status, done: rx, refit_camera: false });
    }

    fn start_relayout(&mut self) {
        if self.import_job.is_some() {
            return;
        }
        self.import_error = None;
        self.sync_state.set_busy(true);
        let db_path = self.db_path.clone();
        let layout_engine = self.settings.layout_engine;
        let status = Arc::new(Mutex::new(format!("Computing {}…", layout_engine.label())));
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = (|| -> Result<Option<Graph>> {
                let mut conn = sqlite::open(&db_path)?;
                graph::relayout_with(&mut conn, layout_engine)?;
                Ok(Some(Graph::load(&conn)?))
            })();
            let _ = tx.send(result);
        });
        self.import_job = Some(ImportJob { status, done: rx, refit_camera: true });
    }
}

struct App {
    shared: Shared,
    view: Option<View>,
    error: Option<anyhow::Error>,
    #[cfg(windows)]
    wallpaper: Option<Wallpaper>,
    #[cfg(windows)]
    tray_icon: Option<TrayIcon>,
    #[cfg(windows)]
    tray_rx: std::sync::mpsc::Receiver<TrayAction>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// A normal window: the standalone explorer, or the wallpaper session's explorer
    /// when the desktop cannot take input.
    Window,
    /// Behind the desktop icons; draws only.
    Wallpaper,
    /// On the desktop above the hidden icon layer, taking mouse and keyboard input.
    Live,
}

/// One copy of the map with its own camera: the whole window, or one monitor.
struct Pane {
    region: Region,
    camera: Camera,
    /// Camera distance that shows the whole map; zoom limits are relative to it.
    fit_distance: f32,
    motion: Motion,
}

impl Pane {
    fn contains(&self, p: [f32; 2]) -> bool {
        (0..2).all(|k| p[k] >= self.region.offset[k] && p[k] < self.region.offset[k] + self.region.size[k])
    }

    /// Window pixels to pane pixels.
    fn local(&self, p: [f32; 2]) -> [f32; 2] {
        [p[0] - self.region.offset[0], p[1] - self.region.offset[1]]
    }

    fn middle(&self) -> [f32; 2] {
        self.region.size.map(|v| v / 2.0)
    }
}

struct View {
    /// Drop GPU renderers before `gpu`, and `gpu` before `window`, so full teardown on
    /// fullscreen suspend releases every DX12/DXGI resource cleanly before `DestroyWindow`.
    egui_renderer: egui_wgpu::Renderer,
    graph_renderer: GraphRenderer,
    gpu: Gpu,
    window: Arc<Window>,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    mode: Mode,
    panes: Vec<Pane>,
    /// Pane last interacted with; the panels attach to it.
    active: usize,
    /// Search and settings panel open state (works in both Window and Live modes).
    panel_open: bool,
    /// Cached base scene (colors, radii, visible edges) so hovering doesn't recompute everything.
    scene_cache: Option<SceneCache>,
    /// Cached 3D metaball lobe layout and live cluster jelly pools.
    jelly_cache: JellyCache,
    jelly_dirty: bool,
    /// Smoothly animated visibility (`0.0..=1.0`) for cluster jelly pools.
    jelly_blend: f32,
    last_jelly_blend: Option<Instant>,
    /// Last built instance data; hit testing keeps using it while a rebuild is pending.
    scene: Option<Scene>,
    scene_dirty: bool,
    /// True when the static/filtered base edge buffer must be rebuilt & uploaded to the GPU.
    base_edges_dirty: bool,
    /// Last built base edge count (preserved across hover/focus-only rebuilds).
    base_edge_count: usize,
    cursor: Option<[f32; 2]>,
    modifiers: ModifiersState,
    press: Option<Press>,
    /// Pane and node under the pointer.
    hovered: Option<(usize, usize)>,
    next_repaint: Option<Instant>,
    monitors: Vec<Monitor>,
    last_anim: Option<Instant>,
    theme_colors: ThemeColors,
    last_theme_blend: Option<Instant>,
    focus_anim: FocusAnim,
    /// Frozen shader clock used while Performance Mode is active so the frame is 100% still.
    frozen_time: f32,
    /// True while animations are paused on battery power.
    power_paused: bool,
    last_power_check: Instant,
    /// Local calendar day index tracked so `highlight_today` refreshes cleanly across midnight.
    last_today_day: i64,
}

/// Drives smooth outward (connect) and inward (disconnect) connection highlight trajectory waves
/// whenever a node is hovered, unhovered, selected, or switched.
struct FocusAnim {
    /// Node currently rendered as focused in the GPU scene (kept alive while retracting!).
    active: Option<usize>,
    /// Linear wave progress in `0.0..=1.0`.
    progress: f32,
    /// `true` while traveling outward to neighbor nodes, `false` while retracting back.
    connecting: bool,
    last_frame: Option<Instant>,
}

impl FocusAnim {
    fn new() -> Self {
        Self { active: None, progress: 0.0, connecting: false, last_frame: None }
    }

    /// Advances the trajectory wave toward `desired`; returns `(still_moving, scene_dirty, shader_uniform)`.
    fn step(&mut self, desired: Option<usize>, animate: bool, perf_mode: bool, now: Instant) -> (bool, bool, [f32; 4]) {
        let perf_f = if perf_mode { 1.0 } else { 0.0 };
        if !animate || perf_mode {
            let changed = self.active != desired;
            self.active = desired;
            self.progress = if desired.is_some() { 1.0 } else { 0.0 };
            self.connecting = desired.is_some();
            self.last_frame = None;
            let dim = if desired.is_some() { 1.0 } else { 0.0 };
            return (false, changed, [1.0, 0.0, dim, perf_f]);
        }

        let dt = self.last_frame.map_or(1.0 / 60.0, |t| (now - t).as_secs_f32().min(0.05));
        let mut scene_dirty = false;
        let mut still_moving = false;
        let mut wave_dir = 0.0f32;

        if self.active == desired {
            if self.active.is_some() {
                self.connecting = true;
                if self.progress < 1.0 {
                    // Outward connect sweep (~340ms): radiates smoothly from node -> neighbors.
                    self.progress = (self.progress + dt / 0.34).min(1.0);
                    still_moving = self.progress < 1.0;
                    wave_dir = if still_moving { 1.0 } else { 0.0 };
                }
            } else {
                self.progress = 0.0;
                self.connecting = false;
            }
        } else if self.active.is_none() {
            // Fresh hover/selection from idle: switch scene to new node & launch outward wave from 0.
            self.active = desired;
            self.progress = 0.0;
            self.connecting = true;
            scene_dirty = true;
            still_moving = true;
            wave_dir = 1.0;
        } else {
            // Unhovering or switching to another node: retract current highlight back along the edges!
            self.connecting = false;
            let retract_dur = if desired.is_some() { 0.14 } else { 0.26 };
            self.progress = (self.progress - dt / retract_dur).max(0.0);
            if self.progress <= 0.0 {
                // Retract finished: release focus (or immediately launch connect wave on new node).
                self.active = desired;
                self.progress = 0.0;
                self.connecting = desired.is_some();
                scene_dirty = true;
                still_moving = desired.is_some();
                wave_dir = if desired.is_some() { 1.0 } else { 0.0 };
            } else {
                still_moving = true;
                wave_dir = -1.0;
            }
        }

        self.last_frame = still_moving.then_some(now);

        let p = self.progress.clamp(0.0, 1.0);
        // Smooth cubic ease-out on connect, smooth sine/cubic ease on disconnect.
        let eased = if self.connecting {
            1.0 - (1.0 - p).powi(3)
        } else {
            p * p * (3.0 - 2.0 * p)
        };
        let dim_blend = if self.active.is_some() {
            (eased * 1.35).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (still_moving, scene_dirty, [eased, wave_dir, dim_blend, perf_f])
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gesture {
    /// Turn the structure around its center.
    Orbit,
    /// Move it across the screen.
    Pan,
}

/// A mouse button held down over the map.
struct Press {
    pane: usize,
    gesture: Gesture,
    button: MouseButton,
    /// Window pixels.
    origin: [f32; 2],
    last: [f32; 2],
    last_move: Instant,
    dragging: bool,
}

/// Camera animation: glide after a drag, eased zoom, and eased moves to a goal.
struct Motion {
    /// Screen pixels per second.
    pan: [f32; 2],
    /// Yaw and pitch, radians per second.
    orbit: [f32; 2],
    distance_goal: f32,
    zoom_anchor: [f32; 2],
    target_goal: Option<[f32; 3]>,
    shift_goal: Option<f32>,
    yaw_goal: Option<f32>,
    pitch_goal: Option<f32>,
    last_frame: Option<Instant>,
}

impl Motion {
    fn new(distance: f32) -> Self {
        Self {
            pan: [0.0; 2],
            orbit: [0.0; 2],
            distance_goal: distance,
            zoom_anchor: [0.0; 2],
            target_goal: None,
            shift_goal: None,
            yaw_goal: None,
            pitch_goal: None,
            last_frame: None,
        }
    }

    /// Stops gliding, e.g. when the user grabs the map again.
    fn halt(&mut self) {
        self.pan = [0.0; 2];
        self.orbit = [0.0; 2];
        self.target_goal = None;
        self.shift_goal = None;
        self.yaw_goal = None;
        self.pitch_goal = None;
    }

    /// Advances the camera by `dt` seconds; returns whether anything is still moving.
    fn step(&mut self, camera: &mut Camera, dt: f32, viewport: [f32; 2], held: bool, orbit_pivot: Option<[f32; 3]>) -> bool {
        let friction = (-dt / INERTIA).exp();
        let ease = 1.0 - (-dt / EASE).exp();
        if !held {
            if self.pan[0].hypot(self.pan[1]) > 2.0 {
                camera.pan([self.pan[0] * dt, self.pan[1] * dt], viewport);
                self.pan = self.pan.map(|v| v * friction);
            } else {
                self.pan = [0.0; 2];
            }
            if self.orbit[0].hypot(self.orbit[1]) > 0.004 {
                if let Some(pivot) = orbit_pivot {
                    camera.orbit_around(pivot, self.orbit[0] * dt, self.orbit[1] * dt);
                } else {
                    camera.orbit(self.orbit[0] * dt, self.orbit[1] * dt);
                }
                self.orbit = self.orbit.map(|v| v * friction);
            } else {
                self.orbit = [0.0; 2];
            }
        }
        let zooming = (camera.distance / self.distance_goal - 1.0).abs() > 1e-3;
        if zooming {
            let next_dist = camera.distance + (self.distance_goal - camera.distance) * ease;
            if self.target_goal.is_none() && next_dist > 1e-5 {
                let factor = camera.distance / next_dist;
                camera.zoom_around(self.zoom_anchor, factor, viewport);
            } else {
                camera.distance = next_dist;
            }
        } else if camera.distance != self.distance_goal {
            if self.target_goal.is_none() && self.distance_goal > 1e-5 {
                let factor = camera.distance / self.distance_goal;
                camera.zoom_around(self.zoom_anchor, factor, viewport);
            } else {
                camera.distance = self.distance_goal;
            }
        }
        if let Some(goal) = self.target_goal {
            let gap = [0, 1, 2].map(|k| goal[k] - camera.target[k]);
            let pixels = (gap[0] * gap[0] + gap[1] * gap[1] + gap[2] * gap[2]).sqrt() / camera.world_per_px(viewport);
            if pixels < 0.5 {
                camera.target = goal;
                self.target_goal = None;
            } else {
                camera.target = [0, 1, 2].map(|k| camera.target[k] + gap[k] * ease);
            }
        }
        if let Some(goal) = self.shift_goal {
            if (goal - camera.shift_px).abs() < 0.5 {
                camera.shift_px = goal;
                self.shift_goal = None;
            } else {
                camera.shift_px += (goal - camera.shift_px) * ease;
            }
        }
        if let Some(goal) = self.yaw_goal {
            let diff = wrap_angle(goal - camera.yaw);
            if diff.abs() < 0.002 {
                camera.yaw = wrap_angle(goal);
                self.yaw_goal = None;
            } else {
                camera.yaw = wrap_angle(camera.yaw + diff * ease);
            }
        }
        if let Some(goal) = self.pitch_goal {
            let diff = goal - camera.pitch;
            if diff.abs() < 0.002 {
                camera.pitch = goal;
                self.pitch_goal = None;
            } else {
                camera.pitch += diff * ease;
            }
        }
        self.pan != [0.0; 2]
            || self.orbit != [0.0; 2]
            || zooming
            || self.target_goal.is_some()
            || self.shift_goal.is_some()
            || self.yaw_goal.is_some()
            || self.pitch_goal.is_some()
    }
}

impl App {
    fn fail(&mut self, event_loop: &ActiveEventLoop, error: anyhow::Error) {
        self.error = Some(error);
        event_loop.exit();
    }

    fn is_fullscreen_suspended(&self) -> bool {
        #[cfg(windows)]
        {
            self.wallpaper.as_ref().is_some_and(|wallpaper| wallpaper.suspended)
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    fn poll_import(&mut self) {
        let suspended = self.is_fullscreen_suspended();
        if let Some(rx) = self.shared.proto_rx.as_ref() {
            match rx.try_recv() {
                Ok(vecs) => {
                    self.shared.proto_rx = None;
                    self.shared.graph.hierarchy.apply_prototypes(&vecs);
                    self.shared.graph.sync_merge_view(&self.shared.settings);
                    if let Some(view) = self.view.as_mut() {
                        view.jelly_dirty = true;
                        if !suspended {
                            view.window.request_redraw();
                        }
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.shared.proto_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }

        // Drain any newly synced conversations from the browser extension into a coalesced queue.
        let mut received_any = false;
        while let Ok(batch) = self.shared.sync_rx.try_recv() {
            for conv in batch {
                if let Some(existing) = self.shared.pending_sync.iter_mut().find(|c| c.id == conv.id) {
                    *existing = conv;
                } else {
                    self.shared.pending_sync.push(conv);
                }
                received_any = true;
            }
        }
        if received_any {
            self.shared.last_sync_received = Some(Instant::now());
            self.shared.sync_state.set_pending_count(self.shared.pending_sync.len());
            if !suspended
                && let Some(view) = &self.view
            {
                view.window.request_redraw();
            }
        }

        let finished = if let Some(job) = &self.shared.import_job {
            match job.done.try_recv() {
                Ok(res) => Some((res, job.refit_camera)),
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    if !suspended
                        && let Some(view) = &self.view
                    {
                        view.window.request_redraw();
                    }
                    None
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Some((Err(anyhow::anyhow!("import worker stopped")), false))
                }
            }
        } else {
            None
        };
        if let Some((result, refit_camera)) = finished {
            self.shared.import_job = None;
            self.shared.sync_state.set_busy(false);
            match result {
                Ok(Some(graph)) => {
                    self.shared.reload_graph(graph, refit_camera);
                    if let Some(view) = self.view.as_mut() {
                        view.scene_cache = None;
                        view.jelly_cache.invalidate();
                        view.jelly_dirty = true;
                        view.scene = None;
                        view.scene_dirty = true;
                        view.base_edges_dirty = true;
                        if refit_camera {
                            for i in 0..view.panes.len() {
                                if self.shared.morph.is_moving() {
                                    // Smoothly ease camera fit alongside the layout morph instead of snapping.
                                    let fit = view.fit_camera(i, &self.shared);
                                    let pane = &mut view.panes[i];
                                    pane.fit_distance = fit.distance;
                                    pane.motion.distance_goal = fit.distance;
                                    pane.motion.target_goal = Some(fit.target);
                                    pane.motion.shift_goal = Some(fit.shift_px);
                                    pane.motion.zoom_anchor = pane.middle();
                                } else {
                                    view.refit(i, &self.shared);
                                }
                            }
                        }
                        if !suspended {
                            view.window.request_redraw();
                        }
                    }
                }
                Ok(None) => {
                    if !suspended
                        && let Some(view) = &self.view
                    {
                        view.window.request_redraw();
                    }
                }
                Err(err) => {
                    eprintln!("background graph update failed: {err:#}");
                    self.shared.import_error = Some((format!("Error: {err}"), Instant::now()));
                    if !suspended
                        && let Some(view) = &self.view
                    {
                        view.window.request_redraw();
                    }
                }
            }
        }

        // Launch a coalesced browser sync batch once idle and debounced; defer ONNX embedding
        // while a fullscreen game is active so background sync never causes frame spikes.
        if !suspended && self.shared.import_job.is_none() && !self.shared.pending_sync.is_empty() {
            let ready = self.shared.pending_sync.len() >= SYNC_MAX_COALESCE
                || self.shared.last_sync_received.is_none_or(|at| at.elapsed() >= SYNC_DEBOUNCE);
            if ready {
                let batch = std::mem::take(&mut self.shared.pending_sync);
                self.shared.last_sync_received = None;
                self.shared.sync_state.set_pending_count(0);
                self.shared.start_sync_batch(batch);
                if let Some(view) = &self.view {
                    view.window.request_redraw();
                }
            }
        }
    }

    #[cfg(windows)]
    fn suspend_wallpaper_view(&mut self) {
        let Some(wallpaper) = self.wallpaper.as_mut() else { return };
        if let Some(view) = self.view.take() {
            if view.mode != Mode::Wallpaper
                && !self.shared.settings.spin
                && let Some(pane) = view.panes.get(view.active)
            {
                self.shared.settings.yaw = pane.camera.yaw;
                self.shared.settings.pitch = pane.camera.pitch;
            }
            self.shared.telemetry.set_active(false);
            wallpaper.suspend(Some(&view.window));
            view.gpu.wait_idle();
            // Dropping `view` destroys the HWND (detaching from Progman / Explorer's input queue)
            // and releases the entire DX12 device, queue, swapchain, buffers, and textures.
            drop(view);
        } else {
            self.shared.telemetry.set_active(false);
            wallpaper.suspend(None);
        }
        if let Some(tray) = self.tray_icon.as_ref() {
            tray.set_suspended(true);
        }
    }

    #[cfg(windows)]
    fn maintain_wallpaper(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let Some(wallpaper) = self.wallpaper.as_mut() else { return Ok(()) };
        if wallpaper.take_toggle() {
            if wallpaper.suspended || self.view.is_none() {
                wallpaper.reset_to_window();
                if let Some(tray) = self.tray_icon.as_ref() {
                    tray.set_suspended(false);
                }
                self.view = Some(View::new(event_loop, &self.shared, Mode::Window)?);
                return Ok(());
            }
            if let Some(view) = self.view.as_mut() {
                match view.mode {
                    // On the live desktop the shortcut only shows or hides the panel.
                    Mode::Live => view.set_panel(!view.panel_open, &mut self.shared, Some(wallpaper)),
                    Mode::Wallpaper => {
                        wallpaper.explore(&view.window)?;
                        view.set_mode(Mode::Window);
                        view.panes.clear();
                        view.resize(&self.shared)?;
                    }
                    Mode::Window => {
                        self.shared.persist()?;
                        wallpaper.enter(&view.window)?;
                        view.set_mode(Mode::Wallpaper);
                        view.panes.clear();
                    }
                }
            }
        }
        if wallpaper.passive && wallpaper.check_at <= Instant::now() {
            let should_suspend = self.shared.settings.pause_on_fullscreen && win_wp::is_fullscreen_busy();
            if should_suspend {
                if !wallpaper.suspended || self.view.is_some() {
                    self.suspend_wallpaper_view();
                } else {
                    wallpaper.defer_check();
                }
                return Ok(());
            }
            if wallpaper.suspended {
                wallpaper.suspended = false;
                if let Some(tray) = self.tray_icon.as_ref() {
                    tray.set_suspended(false);
                }
            }
            if self.view.is_none() {
                self.view = Some(View::new(event_loop, &self.shared, Mode::Wallpaper)?);
            }
            let Some(wallpaper) = self.wallpaper.as_mut() else { return Ok(()) };
            if let Some(view) = self.view.as_mut() {
                view.monitors = monitors_of(&view.window);
                if let Some(layout) = wallpaper::layout(&view.monitors, &self.shared.settings.display) {
                    wallpaper.sync(&view.window, layout.bounds, self.shared.settings.desktop_interaction);
                    let mode = if wallpaper.live { Mode::Live } else { Mode::Wallpaper };
                    if view.mode != mode {
                        view.set_mode(mode);
                    }
                    view.resize(&self.shared)?;
                    view.set_regions(&self.shared, layout.regions);
                }
            }
        }
        Ok(())
    }

    #[cfg(windows)]
    fn poll_tray(&mut self, event_loop: &ActiveEventLoop) {
        while let Ok(action) = self.tray_rx.try_recv() {
            match action {
                TrayAction::ToggleExplorer => {
                    if let Some(wallpaper) = self.wallpaper.as_ref() {
                        wallpaper.request_toggle();
                        let _ = self.maintain_wallpaper(event_loop);
                    } else if let Some(view) = self.view.as_ref() {
                        view.window.set_minimized(false);
                        view.window.focus_window();
                        view.window.request_redraw();
                    }
                }
                TrayAction::SwitchToWallpaper => {
                    if self.wallpaper.is_none()
                        && let Ok(exe) = wallpaper::startup::preferred_exe_path()
                    {
                        let _ = self.shared.persist();
                        if let Err(err) = std::process::Command::new(exe).arg("wallpaper").spawn() {
                            self.shared.import_error = Some((format!("Error: {err}"), Instant::now()));
                            if let Some(view) = self.view.as_ref() {
                                view.window.request_redraw();
                            }
                        } else {
                            event_loop.exit();
                            return;
                        }
                    }
                }
                TrayAction::RefreshSync => {
                    self.shared.request_browser_refresh(30);
                    if let Some(view) = self.view.as_ref() {
                        view.window.request_redraw();
                    }
                }
                TrayAction::ToggleAutostart => {
                    let next = !self.shared.settings.launch_at_startup;
                    match wallpaper::startup::set_enabled(next) {
                        Ok(()) => {
                            self.shared.settings.launch_at_startup = next;
                            let _ = self.shared.persist();
                        }
                        Err(err) => {
                            self.shared.import_error = Some((format!("Error: {err}"), Instant::now()));
                        }
                    }
                    if let Some(view) = self.view.as_ref() {
                        view.window.request_redraw();
                    }
                }
                TrayAction::Quit => {
                    event_loop.exit();
                    return;
                }
            }
        }
    }

    /// Leaves the explorer window: back to the wallpaper in a wallpaper session, else quits.
    fn close(&mut self, event_loop: &ActiveEventLoop) {
        #[cfg(windows)]
        if let Some(wallpaper) = self.wallpaper.as_ref().filter(|w| !w.passive) {
            wallpaper.request_toggle();
            return;
        }
        event_loop.exit();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.view.is_some() {
            return;
        }
        #[cfg(windows)]
        if self.wallpaper.is_some() {
            if let Err(error) = self.maintain_wallpaper(event_loop) {
                self.fail(event_loop, error);
            }
            return;
        }
        match View::new(event_loop, &self.shared, Mode::Window) {
            Ok(view) => self.view = Some(view),
            Err(error) => self.fail(event_loop, error),
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(view) = self.view.as_mut().filter(|view| view.window.id() == id) else { return };
        let shared = &mut self.shared;
        #[cfg(windows)]
        let wallpaper = self.wallpaper.as_ref();
        #[cfg(not(windows))]
        let wallpaper: Option<&()> = None;
        match event {
            WindowEvent::Destroyed => {
                self.view = None;
                #[cfg(windows)]
                if let Some(wallpaper) = self.wallpaper.as_mut().filter(|wallpaper| wallpaper.passive) {
                    wallpaper.window_destroyed();
                    return;
                }
                event_loop.exit();
                return;
            }
            WindowEvent::CloseRequested => {
                self.close(event_loop);
                return;
            }
            WindowEvent::DroppedFile(path) => {
                if path.is_dir() || path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
                    shared.start_import(path);
                    view.window.request_redraw();
                }
                return;
            }
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } | WindowEvent::Moved(_) => {
                let _ = view.egui_state.on_window_event(&view.window, &event);
                if view.mode == Mode::Window {
                    view.monitors = monitors_of(&view.window);
                }
                if let Err(error) = view.resize(shared) {
                    self.fail(event_loop, error);
                }
                return;
            }
            WindowEvent::RedrawRequested => {
                match view.redraw(shared) {
                    Ok(Some(Command::Quit)) => event_loop.exit(),
                    Ok(command) => {
                        match command {
                            Some(Command::OpenPanel) => view.set_panel(true, shared, wallpaper),
                            Some(Command::HidePanel) => view.set_panel(false, shared, wallpaper),
                            Some(Command::Relayout) => shared.start_relayout(),
                            Some(Command::RegenerateSyncToken) => {
                                shared.settings.browser_sync_token = crate::settings::generate_sync_token();
                                shared.reconcile_sync_server();
                                view.window.request_redraw();
                            }
                            Some(Command::RefreshBrowserSync) => {
                                shared.request_browser_refresh(30);
                                view.window.request_redraw();
                            }
                            _ => {}
                        }
                        if !view.busy() {
                            if view.mode != Mode::Wallpaper
                                && !shared.settings.spin
                                && let Some(pane) = view.panes.get(view.active)
                            {
                                shared.settings.yaw = pane.camera.yaw;
                                shared.settings.pitch = pane.camera.pitch;
                            }
                            if let Err(error) = shared.persist() {
                                self.fail(event_loop, error);
                            }
                        }
                    }
                    Err(error) => self.fail(event_loop, error),
                }
                return;
            }
            WindowEvent::Focused(false) => {
                view.press = None;
                view.modifiers = ModifiersState::empty();
                let _ = view.egui_state.on_window_event(&view.window, &event);
                if view.mode != Mode::Wallpaper {
                    view.window.request_redraw();
                }
                return;
            }
            _ if view.mode == Mode::Wallpaper => return,
            _ => {}
        }
        let egui_response = view.egui_state.on_window_event(&view.window, &event);
        if egui_response.repaint {
            view.window.request_redraw();
        }
        let pointer_on_ui = view.egui_ctx.egui_wants_pointer_input() && view.press.is_none();

        match event {
            WindowEvent::ModifiersChanged(modifiers) => view.modifiers = modifiers.state(),
            WindowEvent::CursorMoved { position, .. } => {
                let cursor = [position.x as f32, position.y as f32];
                let entered = view.cursor.is_none();
                view.cursor = Some(cursor);
                if view.press.is_some() {
                    let pivot = shared.explorer.selected.and_then(|i| shared.positions.get(i).copied());
                    view.drag(cursor, pivot);
                } else {
                    let hovered = if pointer_on_ui { None } else { view.pick(shared, cursor) };
                    view.set_hovered(hovered, shared.explorer.selected.is_some());
                }
                if entered && view.mode == Mode::Live {
                    // Shows the launcher.
                    view.window.request_redraw();
                }
            }
            WindowEvent::CursorLeft { .. } => {
                view.cursor = None;
                view.set_hovered(None, shared.explorer.selected.is_some());
                view.window.request_redraw();
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button, .. } => {
                #[cfg(windows)]
                if let Some(wallpaper) = wallpaper {
                    wallpaper.focus(&view.window);
                }
                if pointer_on_ui || view.press.is_some() {
                    return;
                }
                let gesture = match button {
                    MouseButton::Left if view.modifiers.shift_key() => Gesture::Pan,
                    MouseButton::Left => Gesture::Orbit,
                    MouseButton::Right | MouseButton::Middle => Gesture::Pan,
                    _ => return,
                };
                let Some(cursor) = view.cursor else { return };
                let Some(pane) = view.pane_at(cursor) else { return };
                view.active = pane;
                view.panes[pane].motion.halt();
                view.press = Some(Press {
                    pane,
                    gesture,
                    button,
                    origin: cursor,
                    last: cursor,
                    last_move: Instant::now(),
                    dragging: false,
                });
            }
            WindowEvent::MouseInput { state: ElementState::Released, button, .. } => {
                let Some(press) = view.press.take_if(|press| press.button == button) else { return };
                let motion = &mut view.panes[press.pane].motion;
                if press.dragging {
                    if press.last_move.elapsed() > REST {
                        motion.pan = [0.0; 2];
                        motion.orbit = [0.0; 2];
                    }
                } else {
                    motion.pan = [0.0; 2];
                    motion.orbit = [0.0; 2];
                    match button {
                        MouseButton::Left => {
                            let picked = view.pick(shared, press.last).map(|(_, node)| node);
                            if shared.explorer.selected != picked {
                                shared.explorer.select(picked);
                                view.scene_dirty = true;
                                let shift = view.hud_shift_px(press.pane, shared);
                                let pane = &mut view.panes[press.pane];
                                pane.motion.shift_goal = Some(shift);
                                if let Some(node) = picked
                                    && let Some(&pos) = shared.positions.get(node)
                                {
                                    // Smoothly pivot the camera target onto the selected node so
                                    // subsequent orbits rotate naturally around it as the center.
                                    pane.motion.target_goal = Some(pos);
                                }
                            }
                        }
                        #[cfg(windows)]
                        MouseButton::Right if view.mode == Mode::Live => {
                            if let Some(wallpaper) = wallpaper {
                                wallpaper.desktop_menu(&view.window, press.last);
                            }
                        }
                        _ => {}
                    }
                }
                view.window.request_redraw();
            }
            WindowEvent::MouseWheel { delta, .. } if !pointer_on_ui => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                };
                if let Some(cursor) = view.cursor
                    && let Some(pane) = view.pane_at(cursor)
                {
                    view.active = pane;
                    let anchor = view.panes[pane].local(cursor);
                    view.zoom_by(pane, 1.25f32.powf(steps), anchor);
                }
            }
            WindowEvent::KeyboardInput {
                event: KeyEvent { logical_key: Key::Named(NamedKey::Escape), state: ElementState::Pressed, .. },
                ..
            } => {
                // Single Esc unfocuses search and clears one layer immediately without getting trapped in TextEdit.
                if let Some(focused_id) = view.egui_ctx.memory(|m| m.focused()) {
                    view.egui_ctx.memory_mut(|m| m.surrender_focus(focused_id));
                }
                if shared.explorer.clear() {
                    view.scene_dirty = true;
                    view.base_edges_dirty = true;
                    view.ease_hud_shift(shared);
                } else if view.mode == Mode::Live {
                    view.set_panel(false, shared, wallpaper);
                }
                view.window.request_redraw();
            }
            WindowEvent::KeyboardInput { event: KeyEvent { logical_key, state: ElementState::Pressed, .. }, .. }
                if !egui_response.consumed && !view.egui_ctx.egui_wants_keyboard_input() =>
            {
                let pane = view.active.min(view.panes.len().saturating_sub(1));
                let Some(middle) = view.panes.get(pane).map(Pane::middle) else { return };
                match logical_key.as_ref() {
                    Key::Character("/") => view.set_panel(true, shared, wallpaper),
                    Key::Character("f" | "F") if view.modifiers.control_key() => view.set_panel(true, shared, wallpaper),
                    Key::Character("f" | "F") | Key::Named(NamedKey::Home) => view.command(pane, Command::Fit, shared),
                    Key::Character("r" | "R") => view.command(pane, Command::ResetRotation, shared),
                    Key::Character("q" | "Q") | Key::Named(NamedKey::ArrowLeft) => {
                        view.panes[pane].motion.orbit[0] += KEY_TURN / INERTIA
                    }
                    Key::Character("e" | "E") | Key::Named(NamedKey::ArrowRight) => {
                        view.panes[pane].motion.orbit[0] -= KEY_TURN / INERTIA
                    }
                    Key::Named(NamedKey::ArrowUp) => view.panes[pane].motion.orbit[1] -= KEY_TURN / INERTIA,
                    Key::Named(NamedKey::ArrowDown) => view.panes[pane].motion.orbit[1] += KEY_TURN / INERTIA,
                    Key::Character("1") => {
                        shared.settings.color_mode = ColorMode::Spectrum;
                        view.scene_dirty = true;
                        view.base_edges_dirty = true;
                    }
                    Key::Character("2") => {
                        shared.settings.color_mode = ColorMode::Cluster;
                        view.scene_dirty = true;
                        view.base_edges_dirty = true;
                    }
                    Key::Character("3") => {
                        shared.settings.color_mode = ColorMode::Age;
                        view.scene_dirty = true;
                        view.base_edges_dirty = true;
                    }
                    Key::Character("4") => {
                        shared.settings.color_mode = ColorMode::HubHeat;
                        view.scene_dirty = true;
                        view.base_edges_dirty = true;
                    }
                    Key::Character("5") => {
                        shared.settings.color_mode = ColorMode::TimeOfDay;
                        view.scene_dirty = true;
                        view.base_edges_dirty = true;
                    }
                    Key::Character("c" | "C") => {
                        shared.settings.color_palette = shared.settings.color_palette.next();
                        view.scene_dirty = true;
                        view.base_edges_dirty = true;
                    }
                    Key::Character("g" | "G") => {
                        shared.settings.structure = shared.settings.structure.next();
                        shared.set_structure(shared.settings.structure, shared.settings.performance_mode);
                        view.scene_dirty = true;
                        view.base_edges_dirty = true;
                        view.jelly_dirty = true;
                    }
                    Key::Character("j" | "J") => {
                        shared.settings.cluster_jelly = !shared.settings.cluster_jelly;
                        view.jelly_dirty = true;
                    }
                    Key::Character("d" | "D") => {
                        shared.settings.highlight_today = !shared.settings.highlight_today;
                        view.scene_dirty = true;
                        view.base_edges_dirty = true;
                    }
                    Key::Character("t" | "T") => {
                        shared.settings.toggle_light_dark();
                        theme::apply_preset(&view.egui_ctx, shared.settings.theme, shared.settings.accent);
                        view.scene_dirty = true;
                        view.base_edges_dirty = true;
                    }
                    Key::Character("s" | "S") => {
                        shared.settings.node_style = shared.settings.node_style.next();
                    }
                    Key::Character("b" | "B") => {
                        shared.settings.backdrop = match shared.settings.backdrop {
                            BackdropStyle::Orbs => BackdropStyle::Ribbons,
                            BackdropStyle::Ribbons => BackdropStyle::Both,
                            BackdropStyle::Both => BackdropStyle::Minimal,
                            BackdropStyle::Minimal => BackdropStyle::Orbs,
                        };
                    }
                    Key::Character("p" | "P") => {
                        shared.settings.performance_mode = !shared.settings.performance_mode;
                        theme::apply_performance_mode(&view.egui_ctx, shared.settings.performance_mode);
                        if shared.settings.performance_mode {
                            view.stop_all_animations();
                            view.jelly_blend = if shared.settings.cluster_jelly { 1.0 } else { 0.0 };
                            if shared.step_morph(true, Instant::now())
                                || view.scene_cache.as_mut().is_some_and(|c| c.step_color_blend(true, Instant::now()))
                            {
                                view.scene_dirty = true;
                                view.base_edges_dirty = true;
                                view.jelly_dirty = true;
                            }
                        }
                    }
                    Key::Character("+" | "=") => view.zoom_by(pane, 1.5, middle),
                    Key::Character("-" | "_") => view.zoom_by(pane, 1.0 / 1.5, middle),
                    _ => return,
                }
                view.window.request_redraw();
            }
            _ => {}
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, _event: ()) {
        self.poll_import();
        #[cfg(windows)]
        self.poll_tray(event_loop);
        if let Some(view) = &self.view
            && !self.shared.settings.performance_mode
        {
            view.window.request_redraw();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.poll_import();
        #[cfg(windows)]
        self.poll_tray(event_loop);
        #[cfg(windows)]
        if let Err(error) = self.maintain_wallpaper(event_loop) {
            self.fail(event_loop, error);
            return;
        }
        let suspended = self.is_fullscreen_suspended();
        let mut deadline = None;
        if !suspended
            && let Some(view) = self.view.as_mut()
        {
            #[cfg(debug_assertions)]
            {
                if view.graph_renderer.check_hot_reload(&view.gpu.device) {
                    view.window.request_redraw();
                }
                let check = view.graph_renderer.next_reload_check();
                deadline = Some(deadline.map_or(check, |at: Instant| at.min(check)));
            }
            if view.power_paused
                && (self.shared.settings.spin
                    || self.shared.settings.pulses
                    || self.shared.settings.cluster_jelly
                    || self.shared.settings.backdrop.animates())
            {
                let now = Instant::now();
                let was_paused = view.power_paused;
                view.refresh_power_pause(&self.shared.settings, now);
                if was_paused && !view.power_paused {
                    view.window.request_redraw();
                } else {
                    let check_at = view.last_power_check + POWER_CHECK_INTERVAL;
                    deadline = Some(deadline.map_or(check_at, |at: Instant| at.min(check_at)));
                }
            }
            if view.next_repaint.is_some_and(|at| at <= Instant::now()) {
                view.next_repaint = None;
                view.window.request_redraw();
            }
            if let Some(at) = view.next_repaint {
                deadline = Some(deadline.map_or(at, |d| d.min(at)));
            }
        }
        if self.shared.import_job.is_some() {
            let poll = Instant::now() + Duration::from_millis(120);
            deadline = Some(deadline.map_or(poll, |at| at.min(poll)));
        } else if !suspended
            && !self.shared.pending_sync.is_empty()
            && let Some(at) = self.shared.last_sync_received
        {
            let ready_at = at + SYNC_DEBOUNCE;
            deadline = Some(deadline.map_or(ready_at, |d| d.min(ready_at)));
        } else if !suspended
            && self
                .shared
                .sync_state
                .snapshot(
                    self.shared.sync_server.is_some(),
                    self.shared.settings.browser_sync_port,
                    self.shared.sync_bind_error.clone(),
                )
                .refreshing
        {
            let poll = Instant::now() + Duration::from_millis(250);
            deadline = Some(deadline.map_or(poll, |at| at.min(poll)));
        }
        #[cfg(windows)]
        if let Some(wallpaper) = self.wallpaper.as_ref().filter(|wallpaper| wallpaper.passive) {
            deadline = Some(deadline.map_or(wallpaper.check_at, |at| at.min(wallpaper.check_at)));
        }
        event_loop.set_control_flow(deadline.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }
}

fn monitors_of(window: &Window) -> Vec<Monitor> {
    let primary = window.primary_monitor();
    window
        .available_monitors()
        .map(|m| {
            let (position, size) = (m.position(), m.size());
            Monitor {
                name: m.name().unwrap_or_default(),
                rect: [position.x, position.y, size.width as i32, size.height as i32],
                scale: m.scale_factor() as f32,
                primary: primary.as_ref() == Some(&m),
            }
        })
        .collect()
}

/// Lets the live-desktop code focus the wallpaper without caring about the platform.
trait Focus {
    fn focus(&self, window: &Window);
}

#[cfg(windows)]
impl Focus for Wallpaper {
    fn focus(&self, window: &Window) {
        Wallpaper::focus(self, window);
    }
}

impl Focus for () {
    fn focus(&self, _: &Window) {}
}

impl View {
    fn new(event_loop: &ActiveEventLoop, shared: &Shared, mode: Mode) -> Result<Self> {
        let attributes = Window::default_attributes()
            .with_title("Chat Brain")
            .with_inner_size(LogicalSize::new(1380.0, 880.0))
            .with_visible(mode == Mode::Window);
        #[cfg(windows)]
        let attributes = if mode == Mode::Window {
            attributes
        } else {
            use winit::platform::windows::WindowAttributesExtWindows;
            attributes.with_class_name("ChatBrain.Wallpaper")
        };
        let window = Arc::new(event_loop.create_window(attributes).context("creating window")?);
        let gpu = Gpu::new(window.clone(), mode == Mode::Window)?;
        shared.telemetry.set_gpu_name(gpu.adapter_name.clone());
        let graph_renderer = GraphRenderer::new(&gpu.device, gpu.config.format);

        let egui_ctx = egui::Context::default();
        theme::install(&egui_ctx, shared.settings.theme, shared.settings.accent, shared.settings.font);
        theme::apply_performance_mode(&egui_ctx, shared.settings.performance_mode);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        // egui draws in the same pass as the depth-tested map, so it must declare the format.
        let egui_options = egui_wgpu::RendererOptions { depth_stencil_format: Some(DEPTH_FORMAT), ..Default::default() };
        let egui_renderer = egui_wgpu::Renderer::new(&gpu.device, gpu.config.format, egui_options);

        let monitors = monitors_of(&window);
        let mut view = Self {
            window,
            gpu,
            graph_renderer,
            egui_ctx,
            egui_state,
            egui_renderer,
            mode,
            panes: Vec::new(),
            active: 0,
            panel_open: mode == Mode::Window,
            scene_cache: None,
            jelly_cache: JellyCache::default(),
            jelly_dirty: true,
            jelly_blend: if shared.settings.cluster_jelly { 1.0 } else { 0.0 },
            last_jelly_blend: None,
            scene: None,
            scene_dirty: true,
            base_edges_dirty: true,
            base_edge_count: 0,
            cursor: None,
            modifiers: ModifiersState::empty(),
            press: None,
            hovered: None,
            next_repaint: None,
            monitors,
            last_anim: None,
            theme_colors: ThemeColors::from_palette(Palette::resolved(shared.settings.theme, shared.settings.accent)),
            last_theme_blend: None,
            focus_anim: FocusAnim::new(),
            frozen_time: 0.0,
            power_paused: false,
            last_power_check: Instant::now() - POWER_CHECK_INTERVAL,
            last_today_day: renderer::current_local_day(shared.graph.local_utc_offset_secs),
        };
        if mode == Mode::Window {
            view.set_regions(shared, vec![view.whole_region()]);
        }
        Ok(view)
    }

    fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
        self.press = None;
        self.hovered = None;
        self.cursor = None;
        self.panel_open = mode == Mode::Window;
        self.next_repaint = None;
        self.last_anim = None;
        self.scene_dirty = true;
        self.base_edges_dirty = true;
        self.jelly_dirty = true;
        self.window.request_redraw();
    }

    /// Shows or hides the left panel, focusing search when it opens.
    fn set_panel(&mut self, open: bool, shared: &mut Shared, focus: Option<&impl Focus>) {
        if self.mode == Mode::Wallpaper || self.panel_open == open {
            return;
        }
        self.panel_open = open;
        if open {
            shared.explorer.focus_search = true;
            if let Some(focus) = focus {
                focus.focus(&self.window);
            }
        }
        self.ease_hud_shift(shared);
        self.window.request_redraw();
    }

    /// Smoothly glides the active pane's horizontal framing shift whenever panels open or close.
    fn ease_hud_shift(&mut self, shared: &Shared) {
        if self.panes.is_empty() {
            return;
        }
        let i = self.active.min(self.panes.len() - 1);
        let shift = self.hud_shift_px(i, shared);
        self.panes[i].motion.shift_goal = Some(shift);
    }

    /// Halts all active camera inertia, focus waves, and theme blends when entering Performance Mode.
    fn stop_all_animations(&mut self) {
        self.last_anim = None;
        self.last_theme_blend = None;
        self.last_jelly_blend = None;
        self.next_repaint = None;
        for pane in &mut self.panes {
            pane.motion.pan = [0.0; 2];
            pane.motion.orbit = [0.0; 2];
            pane.motion.last_frame = None;
        }
    }

    fn whole_region(&self) -> Region {
        Region { offset: [0.0; 2], size: self.viewport(), scale: self.window.scale_factor() as f32 }
    }

    /// Lays out one pane per region. Panes whose count matches keep their cameras, scaling
    /// distance smoothly when a resize changes the fit distance so the graph doesn't clip.
    fn set_regions(&mut self, shared: &Shared, regions: Vec<Region>) {
        if self.panes.len() == regions.len() {
            for (i, region) in regions.into_iter().enumerate() {
                if self.panes[i].region != region {
                    let old_fit = self.panes[i].fit_distance.max(1e-4);
                    self.panes[i].region = region;
                    let fit = self.fit_camera(i, shared);
                    let ratio = fit.distance / old_fit;
                    self.panes[i].fit_distance = fit.distance;
                    self.panes[i].camera.distance *= ratio;
                    self.panes[i].motion.distance_goal *= ratio;
                    self.panes[i].camera.shift_px = fit.shift_px;
                    self.window.request_redraw();
                }
            }
            return;
        }
        // Clear any active drag so shrinking `panes` on monitor disconnect can never index out of bounds.
        self.press = None;
        self.hovered = None;
        let camera = Camera {
            target: shared.bounds.center,
            yaw: shared.settings.yaw,
            pitch: shared.settings.pitch,
            distance: 1.0,
            shift_px: 0.0,
        };
        self.panes = regions
            .into_iter()
            .map(|region| Pane { region, camera, fit_distance: 1.0, motion: Motion::new(1.0) })
            .collect();
        self.active = 0;
        for i in 0..self.panes.len() {
            self.refit(i, shared);
        }
        self.window.request_redraw();
    }

    /// Shows the whole map in pane `i`, beside any open panels.
    fn refit(&mut self, i: usize, shared: &Shared) {
        let fit = self.fit_camera(i, shared);
        let pane = &mut self.panes[i];
        pane.fit_distance = fit.distance;
        pane.motion = Motion::new(fit.distance);
        pane.camera = fit;
    }

    fn panels_visible(&self) -> bool {
        self.mode != Mode::Wallpaper && self.panel_open
    }

    /// Physical-pixel `[left, right]` HUD panel insets for pane `i`, clamped so narrow windows
    /// still reserve enough center canvas for framing.
    fn hud_insets_px(&self, i: usize, shared: &Shared) -> [f32; 2] {
        if !shared.settings.shift_for_panels
            || self.mode == Mode::Wallpaper
            || i != self.active.min(self.panes.len().saturating_sub(1))
        {
            return [0.0, 0.0];
        }
        let pane = &self.panes[i];
        let [l_pt, r_pt] = shared.explorer.hud_insets(self.panels_visible());
        let mut insets = [l_pt * pane.region.scale, r_pt * pane.region.scale];
        let max_total = pane.region.size[0] * 0.68;
        let sum = insets[0] + insets[1];
        if sum > max_total && sum > 0.0 {
            let k = max_total / sum;
            insets[0] *= k;
            insets[1] *= k;
        }
        insets
    }

    fn hud_shift_px(&self, i: usize, shared: &Shared) -> f32 {
        let [l, r] = self.hud_insets_px(i, shared);
        (l - r) / 2.0
    }

    /// Frames the structure cleanly inside the unobstructed canvas beside any open panels.
    fn fit_camera(&self, i: usize, shared: &Shared) -> Camera {
        let pane = &self.panes[i];
        let insets = self.hud_insets_px(i, shared);
        Camera::fit(shared.bounds, pane.region.size, insets, pane.camera.yaw, pane.camera.pitch)
    }

    fn resize(&mut self, shared: &Shared) -> Result<()> {
        let size = self.window.inner_size();
        if self.gpu.resize(size.width, size.height)? {
            self.window.request_redraw();
        }
        if self.mode == Mode::Window {
            self.set_regions(shared, vec![self.whole_region()]);
        }
        Ok(())
    }

    fn viewport(&self) -> [f32; 2] {
        [self.gpu.config.width as f32, self.gpu.config.height as f32]
    }

    fn pane_at(&self, p: [f32; 2]) -> Option<usize> {
        self.panes.iter().position(|pane| pane.contains(p))
    }

    /// A drag or an animation is in progress, so settings should not be saved yet.
    fn busy(&self) -> bool {
        self.press.is_some()
            || self.panes.iter().any(|p| p.motion.last_frame.is_some())
            || self.egui_ctx.input(|i| i.pointer.any_down())
    }

    fn set_hovered(&mut self, hovered: Option<(usize, usize)>, _has_selection: bool) {
        if self.hovered != hovered {
            self.hovered = hovered;
            // FocusAnim::step is the single source of truth for `scene_dirty` when the active
            // focused node actually changes, preventing redundant rebuilds mid-retract.
            self.window.request_redraw();
        }
    }

    /// Zooms pane `i` in by `factor` towards `anchor` (pane pixels), eased.
    fn zoom_by(&mut self, i: usize, factor: f32, anchor: [f32; 2]) {
        let pane = &mut self.panes[i];
        pane.motion.distance_goal = (pane.motion.distance_goal / factor)
            .clamp(pane.fit_distance * MIN_DISTANCE_OF_FIT, pane.fit_distance * MAX_DISTANCE_OF_FIT);
        pane.motion.zoom_anchor = anchor;
        pane.motion.target_goal = None;
        self.window.request_redraw();
    }

    fn drag(&mut self, cursor: [f32; 2], orbit_pivot: Option<[f32; 3]>) {
        let threshold = DRAG_THRESHOLD_PX * self.window.scale_factor() as f32;
        let Some(press) = self.press.as_mut() else { return };
        let moved = [cursor[0] - press.origin[0], cursor[1] - press.origin[1]];
        press.dragging |= moved[0].hypot(moved[1]) > threshold;
        if !press.dragging {
            return;
        }
        let pane = &mut self.panes[press.pane];
        let dt = press.last_move.elapsed().as_secs_f32().max(1.0 / 240.0);
        let delta = [cursor[0] - press.last[0], cursor[1] - press.last[1]];
        match press.gesture {
            Gesture::Pan => {
                pane.camera.pan(delta, pane.region.size);
                pane.motion.pan = [0, 1].map(|k| 0.5 * pane.motion.pan[k] + 0.5 * delta[k] / dt);
            }
            Gesture::Orbit => {
                // Dragging right turns the near side of the structure to the right.
                // When a node is selected, orbit smoothly around that selected node as the center.
                let turn = [-delta[0] * ORBIT_PER_PX, delta[1] * ORBIT_PER_PX];
                if let Some(pivot) = orbit_pivot {
                    pane.camera.orbit_around(pivot, turn[0], turn[1]);
                } else {
                    pane.camera.orbit(turn[0], turn[1]);
                }
                pane.motion.orbit = [0, 1].map(|k| 0.5 * pane.motion.orbit[k] + 0.5 * turn[k] / dt);
            }
        }
        press.last = cursor;
        press.last_move = Instant::now();
        self.window.request_redraw();
    }

    fn command(&mut self, i: usize, command: Command, shared: &Shared) {
        match command {
            Command::Fit => {
                let fit = self.fit_camera(i, shared);
                let pane = &mut self.panes[i];
                pane.fit_distance = fit.distance;
                pane.motion.halt();
                pane.motion.distance_goal = fit.distance;
                pane.motion.zoom_anchor = pane.middle();
                pane.motion.target_goal = Some(fit.target);
                pane.motion.shift_goal = Some(fit.shift_px);
            }
            Command::ResetRotation => {
                let shift = self.hud_shift_px(i, shared);
                let pane = &mut self.panes[i];
                pane.motion.halt();
                pane.motion.yaw_goal = Some(0.0);
                pane.motion.pitch_goal = Some(DEFAULT_PITCH);
                pane.motion.target_goal = Some(shared.bounds.center);
                pane.motion.shift_goal = Some(shift);
            }
            Command::FocusCluster(cid) => {
                if let Some(cluster) = shared.graph.clusters.get(cid) {
                    let shift = self.hud_shift_px(i, shared);
                    let pane = &mut self.panes[i];
                    pane.motion.halt();
                    pane.motion.target_goal = Some(cluster.centroid);
                    pane.motion.shift_goal = Some(shift);
                    pane.motion.distance_goal = pane.motion.distance_goal.min(pane.fit_distance * 0.58);
                    pane.motion.zoom_anchor = pane.middle();
                }
            }
            Command::OpenPanel
            | Command::HidePanel
            | Command::Relayout
            | Command::RegenerateSyncToken
            | Command::RefreshBrowserSync
            | Command::Quit => {}
        }
        self.window.request_redraw();
    }

    /// Pane and node under `cursor`, preferring lit/matching nodes over dimmed ghosts,
    /// and the nearest when several overlap, with a minimum target size so small nodes stay clickable.
    fn pick(&self, shared: &Shared, cursor: [f32; 2]) -> Option<(usize, usize)> {
        let scene = self.scene.as_ref()?;
        let p = self.pane_at(cursor)?;
        let pane = &self.panes[p];
        let local = pane.local(cursor);
        let ratio = pane.region.scale;
        let proj = pane.camera.projector(pane.region.size);
        let node_scale = shared.settings.node_scale;
        let min_reach = 7.5 * ratio;
        let max_reach = (26.0 * ratio * node_scale.max(1.0) * 1.45).max(min_reach);
        let search_mask = shared.explorer.search_mask();
        let active_cluster = shared.explorer.active_cluster;
        let time_window = shared.explorer.time_window(&shared.graph);
        let replay = shared.explorer.replay_state(&shared.graph);
        let highlight_today =
            shared.settings.highlight_today.then(|| renderer::today_local_window(shared.graph.local_utc_offset_secs));
        let selected = shared.explorer.selected;
        let has_filter = search_mask.is_some() || active_cluster.is_some() || time_window.is_some();
        let is_dimmed = |i: usize| -> bool {
            if !has_filter || selected == Some(i) {
                return false;
            }
            let in_search = search_mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
            let in_cluster = active_cluster.is_none_or(|c| shared.graph.node_cluster.get(i) == Some(&c));
            let in_time = time_window.is_none_or(|(lo, hi)| {
                let t = shared.graph.nodes[i].create_time;
                t >= lo && t <= hi
            });
            !(in_search && in_cluster && in_time)
        };
        let mut best: Option<(bool, f32, usize)> = None;
        for (i, &position) in shared.positions.iter().enumerate() {
            if let Some((cutoff, _)) = replay
                && shared.graph.nodes[i].create_time > cutoff
            {
                continue;
            }
            let Some(at) = proj.project(position) else { continue };
            let dx = at.screen[0] - local[0];
            if dx.abs() > max_reach {
                continue;
            }
            let dy = at.screen[1] - local[1];
            if dy.abs() > max_reach {
                continue;
            }
            let is_today = highlight_today.is_some_and(|(lo, hi)| {
                let t = shared.graph.nodes[i].create_time;
                t >= lo && t < hi
            });
            let rad = if is_today {
                scene.radii[i] * 1.60
            } else if selected == Some(i) {
                scene.radii[i] * 1.45
            } else {
                scene.radii[i]
            };
            let reach = renderer::node_radius_px_with_focal(rad, at.depth, proj.focal, ratio, node_scale)
                .max(if is_today { (8.5 * ratio).max(min_reach) } else { min_reach });
            if dx * dx + dy * dy <= reach * reach {
                let cand = (is_dimmed(i), at.depth, i);
                if best.is_none_or(|b| (!cand.0 && b.0) || (cand.0 == b.0 && cand.1 < b.1)) {
                    best = Some(cand);
                }
            }
        }
        best.map(|(_, _, i)| (p, i))
    }

    fn refresh_power_pause(&mut self, settings: &Settings, now: Instant) {
        if self.mode == Mode::Window {
            self.power_paused = false;
            return;
        }
        if now.duration_since(self.last_power_check) < POWER_CHECK_INTERVAL {
            return;
        }
        self.last_power_check = now;
        #[cfg(windows)]
        {
            // Fullscreen games/apps trigger full window + swapchain suspend in `maintain_wallpaper`;
            // battery power keeps the static wallpaper visible while pausing ambient animations.
            self.power_paused = settings.pause_on_battery && win_wp::is_on_battery();
        }
        #[cfg(not(windows))]
        {
            let _ = settings;
            self.power_paused = false;
        }
    }

    /// Draws one frame; returns a command the app must handle (quit, panel changes, relayout).
    fn redraw(&mut self, shared: &mut Shared) -> Result<Option<Command>> {
        if self.mode != Mode::Window && self.window.is_visible() == Some(false) || self.panes.is_empty() {
            return Ok(None);
        }
        let (frame, suboptimal) = match self.gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.gpu.reconfigure();
                self.window.request_redraw();
                return Ok(None);
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.gpu.recreate_surface(self.window.clone())?;
                self.window.request_redraw();
                return Ok(None);
            }
            // Minimized, occluded or a transient timeout: wait for the next event.
            _ => return Ok(None),
        };

        let now = Instant::now();
        self.refresh_power_pause(&shared.settings, now);
        let perf_mode = shared.settings.performance_mode;
        let interactive = self.mode != Mode::Wallpaper;
        shared.telemetry.set_active(
            interactive
                && !perf_mode
                && !self.power_paused
                && shared.settings.show_telemetry
                && shared.explorer.selected.is_none(),
        );
        let held = self.press.as_ref().filter(|p| p.dragging).map(|p| p.pane);

        let orbit_pivot = shared.explorer.selected.and_then(|i| shared.positions.get(i).copied());
        let mut camera_moving = false;
        if interactive {
            for (i, pane) in self.panes.iter_mut().enumerate() {
                if perf_mode {
                    // Performance Mode: apply any camera goals immediately with zero trailing inertia frames.
                    pane.motion.pan = [0.0; 2];
                    pane.motion.orbit = [0.0; 2];
                    if let Some(goal) = pane.motion.target_goal.take() {
                        pane.camera.target = goal;
                    }
                    if let Some(goal) = pane.motion.shift_goal.take() {
                        pane.camera.shift_px = goal;
                    }
                    if let Some(goal) = pane.motion.yaw_goal.take() {
                        pane.camera.yaw = wrap_angle(goal);
                    }
                    if let Some(goal) = pane.motion.pitch_goal.take() {
                        pane.camera.pitch = goal;
                    }
                    if (pane.camera.distance - pane.motion.distance_goal).abs() > 1e-4 {
                        let factor = pane.camera.distance / pane.motion.distance_goal.max(1e-5);
                        pane.camera.zoom_around(pane.motion.zoom_anchor, factor, pane.region.size);
                    }
                    pane.motion.last_frame = None;
                } else {
                    let dt = pane.motion.last_frame.map_or(1.0 / 60.0, |t| (now - t).as_secs_f32().min(0.05));
                    let still_moving = pane.motion.step(&mut pane.camera, dt, pane.region.size, held == Some(i), orbit_pivot);
                    pane.motion.last_frame = still_moving.then_some(now);
                    camera_moving |= still_moving;
                }
            }
            if camera_moving {
                self.window.request_redraw();
            }
        }

        let spin_active = !perf_mode && shared.settings.spin && !self.power_paused;
        let backdrop_active = !perf_mode && shared.settings.backdrop.animates() && !self.power_paused;
        let pulse_active = !perf_mode && shared.settings.pulses && !self.power_paused;
        let jelly_active = !perf_mode && shared.settings.cluster_jelly && !self.power_paused;
        let today_active = !perf_mode && shared.settings.highlight_today && !self.power_paused;
        let timeline_active = !perf_mode && shared.explorer.timeline_playing;
        let ambient_animating =
            spin_active || backdrop_active || pulse_active || jelly_active || today_active || timeline_active;

        let anim_dt = if ambient_animating {
            let dt = self.last_anim.map_or(0.0, |t| (now - t).as_secs_f32().min(0.25));
            self.last_anim = Some(now);
            dt
        } else {
            self.last_anim = None;
            0.0
        };

        if spin_active {
            let angle = shared.settings.spin_speed.to_radians() * anim_dt;
            for (i, pane) in self.panes.iter_mut().enumerate() {
                if held != Some(i) {
                    pane.camera.orbit(angle, 0.0);
                }
            }
        }
        if timeline_active && shared.explorer.step_timeline(anim_dt) {
            self.scene_dirty = true;
            self.base_edges_dirty = true;
        }
        let morph_moving = shared.step_morph(perf_mode, now);
        if morph_moving {
            self.scene_dirty = true;
            self.base_edges_dirty = true;
            self.window.request_redraw();
        }
        let color_blending = self.scene_cache.as_mut().is_some_and(|c| c.step_color_blend(perf_mode, now));
        if color_blending {
            self.scene_dirty = true;
            self.base_edges_dirty = true;
            self.window.request_redraw();
        }

        let desired_focus = if interactive {
            shared.explorer.selected.or(self.hovered.map(|h| h.1))
        } else {
            None
        };
        let (focus_moving, focus_scene_dirty, focus_anim_uniform) = self.focus_anim.step(
            desired_focus,
            shared.settings.hover_highlight_anim,
            perf_mode,
            now,
        );
        self.scene_dirty |= focus_scene_dirty;
        if focus_moving {
            self.window.request_redraw();
        }

        if shared.settings.highlight_today {
            let today_day = renderer::current_local_day(shared.graph.local_utc_offset_secs);
            if today_day != self.last_today_day {
                self.last_today_day = today_day;
                self.scene_dirty = true;
                self.base_edges_dirty = true;
            }
        }

        self.sync_scene(shared, interactive);

        let time_secs = if perf_mode {
            self.frozen_time
        } else {
            let t = now.duration_since(shared.started_at).as_secs_f32();
            self.frozen_time = t;
            t
        };
        let palette = Palette::resolved(shared.settings.theme, shared.settings.accent);
        let theme_blending = if perf_mode {
            self.theme_colors = ThemeColors::from_palette(palette);
            self.last_theme_blend = None;
            false
        } else {
            let theme_dt = self.last_theme_blend.map_or(1.0 / 60.0, |t| (now - t).as_secs_f32().min(0.05));
            let theme_alpha = 1.0 - (-theme_dt / THEME_EASE).exp();
            let blending = self.theme_colors.approach(ThemeColors::from_palette(palette), theme_alpha);
            self.last_theme_blend = blending.then_some(now);
            if blending {
                self.window.request_redraw();
            }
            blending
        };

        let (ui, command) = if interactive {
            let (textures, paint_jobs, screen, command) = self.build_ui(shared, palette, time_secs)?;
            (Some((textures, paint_jobs, screen)), command)
        } else {
            (None, None)
        };

        // If a UI control (e.g. LINKS slider, theme, topic filter) dirtied the scene during this
        // frame, rebuild immediately before GPU draw so sliders have 0-frame lag and never stutter.
        let jelly_goal = if shared.settings.cluster_jelly { 1.0f32 } else { 0.0f32 };
        let jelly_blending = if perf_mode {
            self.jelly_blend = jelly_goal;
            self.last_jelly_blend = None;
            false
        } else if (self.jelly_blend - jelly_goal).abs() > 0.002 {
            let dt = self.last_jelly_blend.map_or(1.0 / 60.0, |t| (now - t).as_secs_f32().min(0.05));
            let step = dt / 0.38;
            if jelly_goal > self.jelly_blend {
                self.jelly_blend = (self.jelly_blend + step).min(1.0);
            } else {
                self.jelly_blend = (self.jelly_blend - step).max(0.0);
            }
            let moving = (self.jelly_blend - jelly_goal).abs() > 0.002;
            if !moving {
                self.jelly_blend = jelly_goal;
            }
            self.last_jelly_blend = moving.then_some(now);
            if moving {
                self.window.request_redraw();
            }
            moving
        } else {
            self.jelly_blend = jelly_goal;
            self.last_jelly_blend = None;
            false
        };
        if self.scene_dirty || self.base_edges_dirty || self.jelly_dirty {
            self.sync_scene(shared, interactive);
        }

        if ambient_animating
            && !camera_moving
            && !theme_blending
            && !focus_moving
            && !morph_moving
            && !color_blending
            && !jelly_blending
        {
            if self.mode == Mode::Window {
                // Interactive window runs at native display refresh (AutoVsync) so rotating
                // labels and twinkling starlight glide smoothly without 30fps stepping.
                self.window.request_redraw();
            } else {
                let fps = shared.settings.wallpaper_fps.clamp(15, 60);
                let interval = Duration::from_secs_f32(1.0 / fps as f32);
                let frame_at = now + interval;
                self.next_repaint = Some(self.next_repaint.map_or(frame_at, |at| at.min(frame_at)));
            }
        }

        if self.jelly_blend > 0.002 && !self.jelly_cache.world.islands.is_empty() {
            let eased_jelly = 1.0 - (1.0 - self.jelly_blend).powi(3);
            let jelly_views: Vec<JellyView<'_>> = self
                .panes
                .iter()
                .map(|p| JellyView {
                    camera: &p.camera,
                    viewport: p.region.size,
                    pixel_ratio: p.region.scale,
                    zoom_ratio: p.camera.distance / p.fit_distance.max(1e-4),
                })
                .collect();
            let (j_clusters, j_lobes, j_ranges) = self.jelly_cache.world.project_views(
                &jelly_views,
                shared.settings.jelly_filter_mode,
                shared.settings.jelly_opacity,
                eased_jelly,
            );
            self.graph_renderer.set_jelly_views(&self.gpu.device, &self.gpu.queue, &j_clusters, &j_lobes, &j_ranges);
        } else {
            self.graph_renderer.clear_jelly();
        }

        let node_scale = shared.settings.node_scale;
        let pulse_strength = if pulse_active { 1.0 } else { 0.0 };
        let backdrop = shared.settings.backdrop;
        let node_style = shared.settings.node_style;
        let theme_colors = self.theme_colors;
        let globals: Vec<Globals> = self
            .panes
            .iter()
            .map(|p| {
                p.camera.globals(
                    p.region.size,
                    p.region.scale,
                    node_scale,
                    shared.bounds,
                    theme_colors,
                    time_secs,
                    pulse_strength,
                    backdrop,
                    node_style,
                    focus_anim_uniform,
                )
            })
            .collect();
        self.graph_renderer.set_views(&self.gpu.queue, &globals);

        let viewport = self.viewport();
        let target = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        let mut egui_commands = Vec::new();
        if let Some((textures, paint_jobs, screen)) = &ui {
            for (id, delta) in &textures.set {
                self.egui_renderer.update_texture(device, queue, *id, delta);
            }
            egui_commands = self.egui_renderer.update_buffers(device, queue, &mut encoder, paint_jobs, screen);
        }
        {
            let [r, g, b] = theme_colors.bg.map(f64::from);
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("frame"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.gpu.depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                })
                .forget_lifetime();
            for (index, pane) in self.panes.iter().enumerate() {
                let [x, y] = pane.region.offset;
                let [w, h] = [pane.region.size[0].min(viewport[0] - x), pane.region.size[1].min(viewport[1] - y)];
                if w < 1.0 || h < 1.0 {
                    continue;
                }
                pass.set_viewport(x, y, w, h, 0.0, 1.0);
                pass.set_scissor_rect(x as u32, y as u32, w as u32, h as u32);
                self.graph_renderer.draw(&mut pass, index, palette.is_light);
            }
            if let Some((_, paint_jobs, screen)) = &ui {
                pass.set_viewport(0.0, 0.0, viewport[0], viewport[1], 0.0, 1.0);
                pass.set_scissor_rect(0, 0, viewport[0] as u32, viewport[1] as u32);
                self.egui_renderer.render(&mut pass, paint_jobs, screen);
            }
        }
        queue.submit(egui_commands.into_iter().chain([encoder.finish()]));
        self.window.pre_present_notify();
        frame.present();
        if suboptimal {
            self.gpu.reconfigure();
            self.window.request_redraw();
        }
        if let Some((textures, _, _)) = ui {
            for id in &textures.free {
                self.egui_renderer.free_texture(id);
            }
        }
        Ok(command)
    }

    /// Rebuilds only the dirty GPU layers: base edges ONLY when links/colors/static filters
    /// changed; nodes + tiny focus-edges overlay when focus/scale changed.
    fn sync_scene(&mut self, shared: &Shared, interactive: bool) {
        let want_jelly = shared.settings.cluster_jelly || self.jelly_blend > 0.002;
        let need_scene = self.scene_dirty || self.base_edges_dirty || self.scene.is_none();
        let need_jelly = want_jelly && (self.jelly_dirty || need_scene);
        if !need_scene && !need_jelly {
            return;
        }
        let rebuild_base = self.base_edges_dirty || self.scene.is_none();
        self.scene_dirty = false;
        self.base_edges_dirty = false;
        let cache = SceneCache::update(&mut self.scene_cache, &shared.graph, &shared.morph.target, &shared.settings);
        if cache.is_color_blending() {
            self.window.request_redraw();
        }
        let highlight_today =
            shared.settings.highlight_today.then(|| renderer::today_local_window(shared.graph.local_utc_offset_secs));
        let highlight = if interactive {
            let explorer = &shared.explorer;
            Highlight {
                focus: self.focus_anim.active,
                search: explorer.search_mask(),
                cluster: explorer.active_cluster,
                time_window: explorer.time_window(&shared.graph),
                replay: explorer.replay_state(&shared.graph),
                highlight_today,
            }
        } else {
            Highlight {
                focus: None,
                search: None,
                cluster: None,
                time_window: None,
                replay: None,
                highlight_today,
            }
        };
        if need_jelly {
            self.jelly_cache.rebuild(
                &shared.graph,
                &shared.morph.target,
                cache,
                &shared.settings,
                &highlight,
                shared.bounds,
            );
            self.jelly_dirty = false;
        }
        if !need_scene {
            return;
        }
        let center = shared.bounds.center;
        if rebuild_base {
            let (base_edges, visible_edges) =
                renderer::build_base_edges(&shared.graph, cache, &shared.settings, &highlight, center);
            self.graph_renderer.set_base_edges(&self.gpu.device, &self.gpu.queue, &base_edges);
            self.base_edge_count = visible_edges;
        }
        let scene = renderer::build_interactive_scene(
            &shared.graph,
            cache,
            &shared.settings,
            &highlight,
            self.base_edge_count,
            center,
        );
        self.graph_renderer.set_interactive(
            &self.gpu.device,
            &self.gpu.queue,
            &scene.nodes,
            scene.solid,
            &scene.focus_edges,
        );
        self.scene = Some(scene);
    }

    #[allow(clippy::type_complexity)]
    fn build_ui(
        &mut self,
        shared: &mut Shared,
        palette: Palette,
        time: f32,
    ) -> Result<(egui::TexturesDelta, Vec<egui::ClippedPrimitive>, egui_wgpu::ScreenDescriptor, Option<Command>)> {
        let scene = self.scene.as_ref().unwrap();
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let active_idx = self.active.min(self.panes.len() - 1);
        let active = &self.panes[active_idx];
        // Use the active pane's monitor scale (with window scale fallback) so mixed-DPI Display::Each scales cleanly.
        let ppp = if active.region.scale.is_finite() && active.region.scale > 0.0 {
            active.region.scale
        } else {
            self.window.scale_factor() as f32
        };
        let area = egui::Rect::from_min_size(
            egui::pos2(active.region.offset[0] / ppp, active.region.offset[1] / ppp),
            egui::vec2(active.region.size[0] / ppp, active.region.size[1] / ppp),
        );
        if shared
            .import_error
            .as_ref()
            .is_some_and(|(_, at)| at.elapsed() > Duration::from_secs(6))
        {
            shared.import_error = None;
        }
        let sync_status = shared.sync_state.snapshot(
            shared.sync_server.is_some(),
            shared.settings.browser_sync_port,
            shared.sync_bind_error.clone(),
        );
        let telemetry = shared.telemetry.snapshot();
        let import_status_str = shared
            .import_job
            .as_ref()
            .map(|j| j.status.lock().unwrap_or_else(|e| e.into_inner()).clone())
            .or_else(|| shared.import_error.as_ref().map(|(msg, _)| msg.clone()))
            .or_else(|| sync_status.client_status.clone());
        let mut ui_response = explorer::Response::default();
        let panels_open = self.panels_visible();
        let top_bar_open = panels_open || self.mode != Mode::Live;
        let bottom_clearance = self.mode != Mode::Window;
        let active_hud_insets = shared.explorer.overlay_insets(panels_open, top_bar_open, bottom_clearance);
        let passive_hud_insets = [0.0, 0.0, 0.0, if bottom_clearance { explorer::BOTTOM_CLEARANCE } else { explorer::MARGIN }];
        let prev_selected = shared.explorer.selected;
        let Shared { conn, graph, explorer, settings, wallpaper_shortcut, .. } = shared;
        let full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            let time_window = explorer
                .time_window(graph)
                .or_else(|| explorer.replay_state(graph).map(|(cutoff, _)| (graph.time_span.0, cutoff)));
            for (i, pane) in self.panes.iter().enumerate() {
                Overlay {
                    graph,
                    scene,
                    camera: &pane.camera,
                    palette,
                    viewport: pane.region.size,
                    offset: pane.region.offset,
                    pixel_ratio: pane.region.scale,
                    node_scale: settings.node_scale,
                    hovered: self.hovered.filter(|h| h.0 == i).map(|h| h.1),
                    selected: explorer.selected,
                    active_cluster: explorer.active_cluster,
                    search: explorer.search_mask(),
                    time_window,
                    hud_insets: if i == active_idx { active_hud_insets } else { passive_hud_insets },
                    labels: settings.labels,
                    cluster_labels: settings.cluster_labels,
                    date_format: settings.date_format,
                    performance_mode: settings.performance_mode,
                    time,
                }
                .paint(ui);
            }
            let input = explorer::Input {
                graph,
                conn,
                settings,
                palette,
                cluster_colors: &scene.cluster_colors,
                visible_edges: scene.visible_edges,
                monitors: &self.monitors,
                wallpaper_shortcut: *wallpaper_shortcut,
                live: self.mode == Mode::Live,
                panel_open: panels_open,
                launcher: self.mode == Mode::Window || self.cursor.is_some(),
                area,
                import_status: import_status_str.as_deref(),
                sync_status: sync_status.clone(),
                telemetry: telemetry.clone(),
            };
            ui_response.merge(explorer.show(ui, input));
        });
        self.egui_state.handle_platform_output(&self.window, full_output.platform_output);

        if ui_response.theme_changed {
            theme::apply_preset(&self.egui_ctx, shared.settings.theme, shared.settings.accent);
            self.window.request_redraw();
        }
        if ui_response.font_changed {
            theme::apply_font(&self.egui_ctx, shared.settings.font);
            self.window.request_redraw();
        }
        if ui_response.perf_changed {
            theme::apply_performance_mode(&self.egui_ctx, shared.settings.performance_mode);
            if shared.settings.performance_mode {
                self.stop_all_animations();
                self.jelly_blend = if shared.settings.cluster_jelly { 1.0 } else { 0.0 };
                if shared.step_morph(true, Instant::now())
                    || self.scene_cache.as_mut().is_some_and(|c| c.step_color_blend(true, Instant::now()))
                {
                    self.scene_dirty = true;
                    self.base_edges_dirty = true;
                    self.jelly_dirty = true;
                }
            }
            self.window.request_redraw();
        }
        if ui_response.panel_shift_changed {
            for idx in 0..self.panes.len() {
                let fit = self.fit_camera(idx, shared);
                self.panes[idx].fit_distance = fit.distance;
            }
            self.ease_hud_shift(shared);
            self.window.request_redraw();
        }
        if ui_response.merge_changed {
            shared.graph.sync_merge_view(&shared.settings);
            if shared.explorer.active_cluster.is_some_and(|cid| cid >= shared.graph.clusters.len()) {
                shared.explorer.active_cluster = None;
            }
            // Cluster-driven structures (like Topic Islands, Galaxy, Cortex) smoothly morph to
            // physically pull apart or fuse the newly merged concepts in 3D space!
            if shared.settings.merge_scope == crate::settings::MergeScope::PoolsAndTopics
                && shared.settings.structure != BrainStructure::Nebula
            {
                shared.set_structure(shared.settings.structure, shared.settings.performance_mode);
            }
            self.jelly_dirty = true;
            self.scene_dirty = true;
            self.base_edges_dirty = true;
            self.window.request_redraw();
        }
        if ui_response.structure_changed || shared.morph.active != shared.settings.structure {
            shared.set_structure(shared.settings.structure, shared.settings.performance_mode);
            if shared.explorer.selected.is_none() {
                for idx in 0..self.panes.len() {
                    let fit = self.fit_camera(idx, shared);
                    let pane = &mut self.panes[idx];
                    pane.fit_distance = fit.distance;
                    pane.motion.target_goal = Some(shared.bounds.center);
                }
            }
            self.scene_dirty = true;
            self.base_edges_dirty = true;
            self.window.request_redraw();
        }
        if ui_response.layout_engine_changed {
            shared.settings.structure = BrainStructure::Nebula;
            shared.start_relayout();
            self.window.request_redraw();
        }
        if ui_response.autostart_changed {
            if let Err(err) = wallpaper::startup::set_enabled(shared.settings.launch_at_startup) {
                shared.settings.launch_at_startup = wallpaper::startup::is_enabled();
                shared.import_error = Some((format!("Error: {err}"), Instant::now()));
            }
            self.window.request_redraw();
        }
        if ui_response.sync_changed {
            shared.reconcile_sync_server();
            self.window.request_redraw();
        }
        let pane_index = self.active.min(self.panes.len() - 1);
        if let Some(focus) = ui_response.focus {
            let shift = self.hud_shift_px(pane_index, shared);
            let pane = &mut self.panes[pane_index];
            pane.motion.halt();
            pane.motion.target_goal = Some(shared.positions[focus]);
            pane.motion.shift_goal = Some(shift);
            pane.motion.distance_goal = pane.motion.distance_goal.min(pane.fit_distance / 2.5);
            pane.motion.zoom_anchor = pane.middle();
            self.window.request_redraw();
        } else if prev_selected != shared.explorer.selected {
            self.ease_hud_shift(shared);
            self.window.request_redraw();
        }
        if let Some(command) = ui_response.command {
            self.command(pane_index, command, shared);
        }
        if ui_response.base_edges_changed {
            self.base_edges_dirty = true;
            self.scene_dirty = true;
            self.window.request_redraw();
        } else if ui_response.scene_changed {
            self.scene_dirty = true;
            self.window.request_redraw();
        }
        let repaint_delay = full_output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map(|viewport| viewport.repaint_delay);
        if shared.settings.performance_mode {
            // In Performance Mode, stay parked until real user input arrives.
            self.next_repaint = None;
        } else if repaint_delay.is_some_and(|d| d.is_zero()) {
            self.next_repaint = None;
            self.window.request_redraw();
        } else {
            self.next_repaint = repaint_delay.and_then(|d| Instant::now().checked_add(d));
        }

        let paint_jobs = self.egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.gpu.config.width, self.gpu.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        Ok((full_output.textures_delta, paint_jobs, screen, ui_response.command))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focus_anim_sweeps_out_on_connect_and_retracts_on_disconnect() {
        let mut anim = FocusAnim::new();
        let t0 = Instant::now();

        // Hover node 3: starts connecting outward from 0.0.
        let (moving, dirty, u0) = anim.step(Some(3), true, false, t0);
        assert!(moving && dirty);
        assert_eq!(anim.active, Some(3));
        assert_eq!(u0[1], 1.0); // connecting direction

        // Advance ~12 frames at 60 FPS (~192ms): wave front should be strictly mid-trajectory.
        let mut t = t0;
        let mut u_mid = [0.0; 4];
        for _ in 0..12 {
            t += Duration::from_millis(16);
            let (moving, dirty, u) = anim.step(Some(3), true, false, t);
            assert!(moving && !dirty);
            u_mid = u;
        }
        assert!(u_mid[0] > 0.2 && u_mid[0] < 0.98, "mid-connect front = {}", u_mid[0]);

        // Advance another 20 frames (~320ms): wave settles at 1.0.
        let mut u_settled = [0.0; 4];
        let mut still = true;
        for _ in 0..20 {
            t += Duration::from_millis(16);
            let (moving, _, u) = anim.step(Some(3), true, false, t);
            still = moving;
            u_settled = u;
        }
        assert!(!still);
        assert_eq!(u_settled[0], 1.0);

        // Unhover: retracts smoothly back along the trajectory over multiple frames.
        t += Duration::from_millis(16);
        let (moving, dirty, u_ret) = anim.step(None, true, false, t);
        assert!(moving && !dirty);
        assert_eq!(anim.active, Some(3));
        assert_eq!(u_ret[1], -1.0); // disconnecting direction
        assert!(u_ret[0] > 0.0 && u_ret[0] < 1.0, "mid-disconnect front = {}", u_ret[0]);

        // Advance until retract finishes: releases focus cleanly.
        let mut released_dirty = false;
        let mut u_end = [0.0; 4];
        for _ in 0..25 {
            t += Duration::from_millis(16);
            let (moving, dirty, u) = anim.step(None, true, false, t);
            released_dirty |= dirty;
            u_end = u;
            if !moving {
                break;
            }
        }
        assert!(released_dirty);
        assert_eq!(anim.active, None);
        assert_eq!(u_end[0], 0.0);

        // Performance mode snaps immediately with zero moving frames.
        let (moving, dirty, up) = anim.step(Some(5), true, true, t);
        assert!(!moving && dirty);
        assert_eq!(anim.active, Some(5));
        assert_eq!(up, [1.0, 0.0, 1.0, 1.0]);
    }
}
