//! Tight, optically aligned creative-computing interface:
//! - Custom-painted pills, tabs, and list rows centered by optical weight (no jittery baselines).
//! - Full-width sliders with right-aligned monospace readouts on the label row.
//! - Everything anchored cleanly at top/sides with 72pt bottom taskbar clearance.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use egui::{
    Align, Align2, Button, Color32, FontFamily, FontId, Frame, Id, Key, Layout, Margin, OpenUrl, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, TextEdit, Vec2, emath::easing::cubic_out,
};
use rusqlite::Connection;

use super::theme::{self, Palette, lerp_color};
use crate::database::sqlite;
use crate::graph::Graph;
use crate::graph::insights::{self, format_compact, format_with_commas};
use crate::importer::parser::Message;
use crate::renderer;
use crate::settings::{
    AccentPreset, BackdropStyle, BrainStructure, ColorMode, ColorPalette, DateFormat, Display, FontPreset,
    JellyFilterMode, LayoutEngine, MergeLabelStyle, MergeScope, NodeStyle, Settings, ThemePreset,
};
use crate::wallpaper::{self, Monitor};

const PREVIEW_CHARS: usize = 600;
const RELATED: usize = 6;
const SEARCH_LIMIT: usize = 80;
/// Lean panel geometry in points; the camera frames the map beside the panels.
pub const PANEL_WIDTH: f32 = 286.0;
pub const CARD_WIDTH: f32 = 364.0;
const STATS_WIDTH: f32 = 248.0;
pub const MARGIN: f32 = 16.0;
/// Clearance reserved at the bottom so panels never touch the Windows taskbar.
pub const BOTTOM_CLEARANCE: f32 = 72.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Map,
    Clusters,
    Settings,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TimePreset {
    All,
    Days30,
    Days90,
    Year1,
    Replay,
}

pub struct SearchResult {
    pub node: usize,
    pub snippet: Option<String>,
}

pub struct Explorer {
    pub selected: Option<usize>,
    /// Give the search field keyboard focus on the next frame.
    pub focus_search: bool,
    /// Optional cluster isolation filter.
    pub active_cluster: Option<usize>,
    /// Timeline growth replay state.
    pub timeline_playing: bool,
    /// Replay cursor in `0.0..=1.0` across `graph.time_span`.
    pub timeline_progress: f32,
    time_preset: TimePreset,
    tab: Tab,
    search: String,
    matches: Vec<SearchResult>,
    match_mask: Vec<bool>,
    details: Option<Details>,
    /// Selection navigation stack for Back/Forward buttons.
    history: Vec<usize>,
    history_pos: Option<usize>,
    /// Message indices expanded past `PREVIEW_CHARS` in the current conversation.
    expanded_messages: HashSet<usize>,
    /// Whether the NEAREST NEIGHBORS list in the conversation card is expanded.
    neighbors_open: bool,
    /// Collapsible state for each Settings accordion card.
    sec_appearance_open: bool,
    sec_wallpaper_open: bool,
    sec_sync_open: bool,
    sec_graph_open: bool,
    /// Expanded/collapsed state of the bottom-right Insights HUD card.
    stats_open: bool,
    /// Expanded/collapsed state of the top-right System Monitor HUD card.
    telemetry_open: bool,
    /// When true, the Insights widget slides horizontally to its per-widget settings page.
    stats_settings: bool,
    /// Temporary "Copied" confirmation badge keyed by button id.
    copied_tag: Option<(String, Instant)>,
    help_open: bool,
}

struct Details {
    node: usize,
    messages: Result<Vec<Message>, String>,
    related: Vec<(usize, f32)>,
}

/// Everything the panels read or edit this frame.
pub struct Input<'a> {
    pub graph: &'a Graph,
    pub conn: &'a Connection,
    pub settings: &'a mut Settings,
    pub palette: Palette,
    pub cluster_colors: &'a [[u8; 3]],
    pub visible_edges: usize,
    pub monitors: &'a [Monitor],
    /// The mode-switch shortcut in a wallpaper session.
    pub wallpaper_shortcut: Option<&'static str>,
    /// The panels belong to the wallpaper itself rather than a separate window.
    pub live: bool,
    pub panel_open: bool,
    /// Offer a small button to open the panel; set while the pointer is over the map or collapsed.
    pub launcher: bool,
    /// Screen area of the map the panels attach to, in points.
    pub area: egui::Rect,
    /// Optional status banner for background drag-and-drop import.
    pub import_status: Option<&'a str>,
    /// Live status of the local browser sync listener.
    pub sync_status: crate::sync::SyncStatus,
    /// Live system & per-process CPU, GPU, RAM, and storage metrics.
    pub telemetry: crate::telemetry::TelemetrySnapshot,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Command {
    Fit,
    ResetRotation,
    OpenPanel,
    HidePanel,
    Relayout,
    RegenerateSyncToken,
    RefreshBrowserSync,
    FocusCluster(usize),
    Quit,
}

/// What the interface changed this frame.
#[derive(Default)]
pub struct Response {
    /// Node/focus instances must be rebuilt (sizes, focus, selection, or filters).
    pub scene_changed: bool,
    /// Base edge buffer must also be rebuilt (link_share, brightness, colors, theme, or static filters).
    pub base_edges_changed: bool,
    /// Theme preset changed and egui visuals must update.
    pub theme_changed: bool,
    /// Typography preset changed and egui fonts must reload.
    pub font_changed: bool,
    /// Performance mode toggled and animation timers must update.
    pub perf_changed: bool,
    /// Browser sync server settings changed (enabled/port/token).
    pub sync_changed: bool,
    /// Live-morphable brain structure shape changed.
    pub structure_changed: bool,
    /// Concept merge level, scope, or label style changed.
    pub merge_changed: bool,
    /// Panel-framing shift preference changed.
    pub panel_shift_changed: bool,
    /// Base 3D layout engine changed (triggers background relayout).
    pub layout_engine_changed: bool,
    /// Windows logon startup toggle changed.
    pub autostart_changed: bool,
    /// Move the camera to this node.
    pub focus: Option<usize>,
    pub command: Option<Command>,
}

impl Response {
    /// egui may run the interface more than once per frame; keep every pass's effects.
    pub fn merge(&mut self, other: Response) {
        self.scene_changed |= other.scene_changed;
        self.base_edges_changed |= other.base_edges_changed;
        self.theme_changed |= other.theme_changed;
        self.font_changed |= other.font_changed;
        self.perf_changed |= other.perf_changed;
        self.sync_changed |= other.sync_changed;
        self.structure_changed |= other.structure_changed;
        self.merge_changed |= other.merge_changed;
        self.panel_shift_changed |= other.panel_shift_changed;
        self.layout_engine_changed |= other.layout_engine_changed;
        self.autostart_changed |= other.autostart_changed;
        self.focus = other.focus.or(self.focus);
        self.command = other.command.or(self.command);
    }
}

impl Explorer {
    pub fn new() -> Self {
        Self {
            selected: None,
            focus_search: false,
            active_cluster: None,
            timeline_playing: false,
            timeline_progress: 1.0,
            time_preset: TimePreset::All,
            tab: Tab::Map,
            search: String::new(),
            matches: Vec::new(),
            match_mask: Vec::new(),
            details: None,
            history: Vec::new(),
            history_pos: None,
            expanded_messages: HashSet::new(),
            neighbors_open: true,
            sec_appearance_open: true,
            sec_wallpaper_open: true,
            sec_sync_open: true,
            sec_graph_open: true,
            stats_open: true,
            telemetry_open: true,
            stats_settings: false,
            copied_tag: None,
            help_open: false,
        }
    }

    /// Logical-point `[left, right]` horizontal insets occupied by open side panels.
    pub fn hud_insets(&self, panel_open: bool) -> [f32; 2] {
        // Card frame adds 14pt margin on each side (+28pt total) plus outer `MARGIN`.
        let left = if panel_open { MARGIN + PANEL_WIDTH + 28.0 + 12.0 } else { 0.0 };
        let right = if self.selected.is_some() { MARGIN + CARD_WIDTH + 28.0 + 12.0 } else { 0.0 };
        [left, right]
    }

    /// Logical-point `[left, top, right, bottom]` safe-area margins for 3D canvas overlays.
    pub fn overlay_insets(&self, panel_open: bool, top_bar_open: bool, bottom_clearance: bool) -> [f32; 4] {
        let [left, right] = self.hud_insets(panel_open);
        let top = if top_bar_open { MARGIN + 44.0 } else { MARGIN };
        let bottom = if bottom_clearance { BOTTOM_CLEARANCE } else { MARGIN };
        [left, top, right, bottom]
    }

    fn is_copied(&self, key: &str) -> bool {
        self.copied_tag
            .as_ref()
            .is_some_and(|(k, at)| k == key && at.elapsed() < Duration::from_millis(1600))
    }

    fn mark_copied(&mut self, key: impl Into<String>) {
        self.copied_tag = Some((key.into(), Instant::now()));
    }

    pub fn search_mask(&self) -> Option<&[bool]> {
        (!self.search.trim().is_empty()).then_some(self.match_mask.as_slice())
    }

    pub fn time_window(&self, graph: &Graph) -> Option<(f64, f64)> {
        let (min_t, max_t) = graph.time_span;
        if max_t <= min_t {
            return None;
        }
        match self.time_preset {
            TimePreset::All | TimePreset::Replay => None,
            TimePreset::Days30 => Some((max_t - 30.0 * 86_400.0, max_t)),
            TimePreset::Days90 => Some((max_t - 90.0 * 86_400.0, max_t)),
            TimePreset::Year1 => Some((max_t - 365.0 * 86_400.0, max_t)),
        }
    }

    /// Returns `(cutoff_unix, feather_secs)` while Timeline Replay is active so the renderer
    /// can smoothly bud emerging nodes and extend connecting filaments into the 3D shape.
    pub fn replay_state(&self, graph: &Graph) -> Option<(f64, f64)> {
        if self.time_preset != TimePreset::Replay {
            return None;
        }
        let (min_t, max_t) = graph.time_span;
        if max_t <= min_t {
            return None;
        }
        let span = max_t - min_t;
        let feather = (span * 0.055).max(1.0);
        let cutoff = min_t + (span + feather) * f64::from(self.timeline_progress.clamp(0.0, 1.0));
        Some((cutoff, feather))
    }

    pub fn step_timeline(&mut self, dt: f32) -> bool {
        if !self.timeline_playing {
            return false;
        }
        self.time_preset = TimePreset::Replay;
        self.timeline_progress += dt * 0.072;
        if self.timeline_progress >= 1.0 {
            self.timeline_progress = 1.0;
            self.timeline_playing = false;
            self.time_preset = TimePreset::All;
        }
        true
    }

    pub fn select(&mut self, node: Option<usize>) {
        if self.selected == node {
            return;
        }
        self.selected = node;
        self.expanded_messages.clear();
        if let Some(i) = node {
            if let Some(pos) = self.history_pos {
                self.history.truncate(pos + 1);
            }
            if self.history.last().copied() != Some(i) {
                self.history.push(i);
            }
            self.history_pos = Some(self.history.len() - 1);
        }
    }

    pub fn reset_after_reload(&mut self, graph: &Graph, conn: &Connection) {
        self.selected = None;
        self.active_cluster = None;
        self.details = None;
        self.history.clear();
        self.history_pos = None;
        self.expanded_messages.clear();
        if self.search.trim().is_empty() {
            self.matches.clear();
            self.match_mask.clear();
        } else {
            self.update_matches(graph, conn);
        }
    }

    /// Layered Escape dismissal: help popover -> search query -> selected card -> topic/time filters.
    pub fn clear(&mut self) -> bool {
        if self.help_open {
            self.help_open = false;
            return true;
        }
        if !self.search.is_empty() {
            self.search.clear();
            self.matches.clear();
            self.match_mask.clear();
            return true;
        }
        if self.selected.is_some() {
            self.selected = None;
            self.expanded_messages.clear();
            return true;
        }
        if self.active_cluster.is_some() || self.time_preset != TimePreset::All {
            self.active_cluster = None;
            self.time_preset = TimePreset::All;
            self.timeline_playing = false;
            self.timeline_progress = 1.0;
            return true;
        }
        false
    }

    fn update_matches(&mut self, graph: &Graph, conn: &Connection) {
        let trimmed = self.search.trim();
        self.match_mask = vec![false; graph.nodes.len()];
        self.matches.clear();
        if trimmed.is_empty() {
            return;
        }

        if let Ok(hits) = sqlite::search_conversations(conn, trimmed, SEARCH_LIMIT) {
            for hit in hits {
                if self.matches.len() >= SEARCH_LIMIT {
                    break;
                }
                if let Some(i) = graph.index_of(&hit.conversation_id)
                    && !self.match_mask[i]
                {
                    self.match_mask[i] = true;
                    self.matches.push(SearchResult { node: i, snippet: hit.snippet });
                }
            }
        }

        let needle = trimmed.to_lowercase();
        for (i, node) in graph.nodes.iter().enumerate() {
            if self.matches.len() >= SEARCH_LIMIT {
                break;
            }
            if !self.match_mask[i] && node.title.to_lowercase().contains(&needle) {
                self.match_mask[i] = true;
                self.matches.push(SearchResult { node: i, snippet: None });
            }
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, mut input: Input) -> Response {
        let ctx = ui.ctx().clone();
        let mut response = Response::default();
        let mut picked = None;
        let area = input.area;
        let palette = input.palette;
        let (graph, conn) = (input.graph, input.conn);
        let base_edge_inputs = |s: &Settings| {
            (s.link_share.to_bits(), s.link_brightness.to_bits(), s.color_mode, s.color_palette, s.theme, s.accent)
        };
        let before_edges = base_edge_inputs(input.settings);
        let before_node_scale = input.settings.node_scale.to_bits();
        let before_jelly = (input.settings.cluster_jelly, input.settings.jelly_filter_mode);
        let before_today = input.settings.highlight_today;
        let before_panel_shift = input.settings.shift_for_panels;
        let before_merge = (
            input.settings.concept_merge_count,
            input.settings.merge_label_style,
            input.settings.merge_scope,
        );
        let before_theme = input.settings.theme;
        let before_accent = input.settings.accent;
        let before_font = input.settings.font;
        let before_perf = input.settings.performance_mode;
        let before_structure = input.settings.structure;
        let before_layout_engine = input.settings.layout_engine;
        let before_autostart = input.settings.launch_at_startup;
        let before_sync = (
            input.settings.browser_sync_enabled,
            input.settings.browser_sync_auto_capture,
            input.settings.browser_sync_port,
        );
        let date_fmt = input.settings.date_format;
        let corner = area.min + Vec2::new(MARGIN, MARGIN);
        let bottom_pad = if input.live { BOTTOM_CLEARANCE } else { MARGIN };
        let max_panel_h = (area.height() - MARGIN - bottom_pad).max(220.0);

        // Background import progress pill near top center, safely clear of top_studio_bar.
        if let Some(status) = input.import_status {
            egui::Area::new(egui::Id::new("import-toast"))
                .order(egui::Order::Foreground)
                .pivot(Align2::CENTER_TOP)
                .fixed_pos(Pos2::new(area.center().x, area.min.y + MARGIN + 48.0))
                .show(&ctx, |ui| {
                    palette.pill().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let is_err = status.starts_with("Error:");
                            let is_done = status.starts_with("Up to date") || status.starts_with("Synced ");
                            if !is_err && !is_done {
                                ui.spinner();
                            }
                            let col = if is_err {
                                Color32::from_rgb(225, 105, 98)
                            } else if is_done {
                                palette.teal
                            } else {
                                palette.ink
                            };
                            ui.label(RichText::new(status).font(FontId::monospace(11.0)).color(col));
                        });
                    });
                });
        }

        // Top-left panel or compact collapsed launcher pill with smooth slide & fade transitions.
        let panel_t = anim_bool(&ctx, Id::new("left-panel-open"), input.panel_open, 0.22);
        if !input.panel_open {
            if input.launcher {
                let launch_t = (1.0 - panel_t).clamp(0.0, 1.0);
                egui::Area::new(egui::Id::new("launcher"))
                    .fixed_pos(Pos2::new(corner.x - 14.0 * (1.0 - launch_t), corner.y))
                    .show(&ctx, |ui| {
                        ui.multiply_opacity(launch_t.max(0.15));
                        let count_str = format!("{}", graph.nodes.len());
                        let pill_resp = collapsed_launcher_pill(ui, &count_str, palette);
                        let hover = input
                            .wallpaper_shortcut
                            .map_or("Expand explorer (/)".to_owned(), |s| format!("Open explorer ({s})"));
                        if pill_resp.on_hover_text(hover).clicked() {
                            response.command = Some(Command::OpenPanel);
                        }
                    });
            }
        } else {
            let panel_x = corner.x - 20.0 * (1.0 - panel_t);
            egui::Window::new("Chat Brain")
                .title_bar(false)
                .auto_sized()
                .fixed_pos(Pos2::new(panel_x, corner.y))
                .min_width(PANEL_WIDTH)
                .max_width(PANEL_WIDTH)
                .max_height(max_panel_h)
                .frame(palette.card())
                .show(&ctx, |ui| {
                    ui.multiply_opacity(panel_t.max(0.05));
                    ui.set_width(PANEL_WIDTH);

                    // Single optically aligned header row: constellation mark + baseline-locked "Chat Brain" + count + collapse
                    let collapse_tip = if input.live { "Hide panel (Esc)" } else { "Collapse panel" };
                    if brand_header_row(ui, graph.nodes.len(), palette, collapse_tip) {
                        response.command = Some(Command::HidePanel);
                    }

                    ui.add_space(6.0);

                    // Custom studio search bar with vector magnifier, animated focus ring & `/` keycap.
                    let focus_now = std::mem::take(&mut self.focus_search);
                    let search_changed = studio_search_bar(ui, &mut self.search, focus_now, palette);
                    if search_changed {
                        if self.search.trim().is_empty() {
                            self.matches.clear();
                            self.match_mask.clear();
                        } else {
                            self.update_matches(graph, conn);
                        }
                        response.scene_changed = true;
                        response.base_edges_changed = true;
                    }

                    if !self.search.trim().is_empty() {
                        ui.add_space(2.0);
                        let count = self.matches.len();
                        ui.label(
                            RichText::new(match count {
                                0 => "NO MATCHES".to_owned(),
                                1 => "1 MATCH".to_owned(),
                                n if n >= SEARCH_LIMIT => format!("TOP {n} MATCHES"),
                                n => format!("{n} MATCHES"),
                            })
                            .font(FontId::monospace(9.8))
                            .color(palette.ink_faint),
                        );
                        ScrollArea::vertical().id_salt("matches").max_height(195.0).show(ui, |ui| {
                            for result in &self.matches {
                                let i = result.node;
                                let dot = cluster_dot_color(graph, input.cluster_colors, i);
                                let trailing = super::format_date(graph.nodes[i].create_time, date_fmt);
                                let title = title_of(&graph.nodes[i].title);
                                if aligned_list_row(ui, title, &trailing, dot, self.selected == Some(i), false, palette)
                                    .clicked()
                                {
                                    picked = Some(i);
                                }
                                if let Some(snippet) = &result.snippet {
                                    render_snippet(ui, snippet, palette);
                                    ui.add_space(3.0);
                                }
                            }
                        });
                    }

                    // Active filter chips
                    if self.active_cluster.is_some() || self.time_preset != TimePreset::All {
                        ui.add_space(2.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                            if let Some(cid) = self.active_cluster
                                && let Some(c) = graph.clusters.get(cid)
                                && filter_chip(ui, &c.label, palette.amber, palette)
                                    .on_hover_text("Clear topic filter")
                                    .clicked()
                            {
                                self.active_cluster = None;
                                response.scene_changed = true;
                                response.base_edges_changed = true;
                            }
                            if self.time_preset != TimePreset::All {
                                let label = match self.time_preset {
                                    TimePreset::Days30 => "Last 30d".to_owned(),
                                    TimePreset::Days90 => "Last 90d".to_owned(),
                                    TimePreset::Year1 => "Last year".to_owned(),
                                    TimePreset::Replay => {
                                        let (lo, hi) = graph.time_span;
                                        let at = lo + (hi - lo) * f64::from(self.timeline_progress);
                                        format!("Until {}", super::format_date(at, date_fmt))
                                    }
                                    TimePreset::All => String::new(),
                                };
                                if filter_chip(ui, &label, palette.teal, palette)
                                    .on_hover_text("Show all time")
                                    .clicked()
                                {
                                    self.time_preset = TimePreset::All;
                                    self.timeline_playing = false;
                                    self.timeline_progress = 1.0;
                                    response.scene_changed = true;
                                    response.base_edges_changed = true;
                                }
                            }
                        });
                    }

                    ui.add_space(4.0);

                    // Optically centered 3-way segmented control with smooth sliding indicator.
                    let tab_idx = match self.tab {
                        Tab::Map => 0,
                        Tab::Clusters => 1,
                        Tab::Settings => 2,
                    };
                    if let Some(next) = segmented_bar(ui, "main-tabs", &["Map", "Topics", "Settings"], Some(tab_idx), palette) {
                        self.tab = match next {
                            0 => Tab::Map,
                            1 => Tab::Clusters,
                            _ => Tab::Settings,
                        };
                    }

                    ui.add_space(6.0);
                    let tab_t = ctx.animate_bool_with_time_and_easing(
                        Id::new(("tab-content-fade", tab_idx)),
                        true,
                        ctx_anim(&ctx, 0.16),
                        cubic_out,
                    );
                    ui.scope(|ui| {
                        ui.multiply_opacity(0.45 + 0.55 * tab_t);
                        match self.tab {
                            Tab::Map => self.map_tab(ui, &mut input, &mut response),
                            Tab::Clusters => self.clusters_tab(ui, &mut input, max_panel_h, &mut response),
                            Tab::Settings => self.settings_tab(ui, &mut input, max_panel_h, &mut response),
                        }
                    });
                });
        }

        // Top-center studio bar: optically centered, crisp uniform 26pt height.
        if input.panel_open || !input.live {
            self.top_studio_bar(&ctx, &mut input, &mut response);
        }

        // Top-right semi-transparent System Monitor card (auto-hides while conversation card is open).
        self.telemetry_panel(&ctx, &input);

        // Bottom-right semi-transparent Insights HUD card (auto-hides while conversation card is open).
        self.insights_panel(&ctx, &mut input, bottom_pad, &mut picked);

        if before_edges != base_edge_inputs(input.settings) {
            response.base_edges_changed = true;
            response.scene_changed = true;
        }
        if before_node_scale != input.settings.node_scale.to_bits()
            || before_jelly != (input.settings.cluster_jelly, input.settings.jelly_filter_mode)
        {
            response.scene_changed = true;
        }
        if before_today != input.settings.highlight_today {
            response.scene_changed = true;
            response.base_edges_changed = true;
        }
        if before_panel_shift != input.settings.shift_for_panels {
            response.panel_shift_changed = true;
        }
        if before_merge
            != (input.settings.concept_merge_count, input.settings.merge_label_style, input.settings.merge_scope)
        {
            response.merge_changed = true;
            response.scene_changed = true;
            response.base_edges_changed = true;
        }
        if before_theme != input.settings.theme {
            if !input.settings.theme.is_light() {
                input.settings.last_dark_theme = input.settings.theme;
            } else {
                input.settings.last_light_theme = input.settings.theme;
            }
            response.theme_changed = true;
        }
        if before_accent != input.settings.accent {
            response.theme_changed = true;
        }
        if before_font != input.settings.font {
            response.font_changed = true;
        }
        if before_perf != input.settings.performance_mode {
            response.perf_changed = true;
        }
        if before_structure != input.settings.structure {
            response.structure_changed = true;
            response.base_edges_changed = true;
            response.scene_changed = true;
        }
        if before_layout_engine != input.settings.layout_engine {
            response.layout_engine_changed = true;
        }
        if before_autostart != input.settings.launch_at_startup {
            response.autostart_changed = true;
        }
        if before_sync
            != (
                input.settings.browser_sync_enabled,
                input.settings.browser_sync_auto_capture,
                input.settings.browser_sync_port,
            )
        {
            response.sync_changed = true;
        }
        if let Some(i) = picked {
            self.select(Some(i));
            response.focus = Some(i);
            response.scene_changed = true;
        }
        if let Some(i) = self.selected
            && let Some(next) = self.conversation_card(
                &ctx,
                graph,
                conn,
                i,
                area,
                max_panel_h,
                palette,
                input.settings.date_format,
                input.cluster_colors,
                &mut response,
            )
        {
            self.select(next);
            response.focus = next;
            response.scene_changed = true;
        }
        response
    }

    /// Minimal, optically balanced floating pill anchored dead-center across the unobstructed
    /// space between open panels, compacting cleanly on narrower windows instead of colliding.
    fn top_studio_bar(&mut self, ctx: &egui::Context, input: &mut Input, response: &mut Response) {
        let palette = input.palette;
        let area = input.area;
        let left_edge = if input.panel_open {
            area.min.x + MARGIN + PANEL_WIDTH + 28.0 + 12.0
        } else {
            area.min.x + MARGIN + 150.0
        };
        let right_edge = if self.selected.is_some() {
            area.max.x - MARGIN - CARD_WIDTH - 28.0 - 12.0
        } else if input.settings.show_telemetry && area.height() >= 340.0 && (!input.panel_open || area.width() >= 640.0) {
            area.max.x - MARGIN - STATS_WIDTH - 24.0 - 12.0
        } else {
            area.max.x - MARGIN
        };
        let free_w = right_edge - left_edge;
        // Full bar ~560pt, compact bar ~315pt, minimal bar ~135pt.
        if free_w < 130.0 {
            return;
        }
        let compact = free_w < 670.0;
        let minimal = free_w < 310.0;
        let bar_half = if minimal {
            66.0
        } else if compact {
            158.0
        } else {
            332.0
        };
        let min_cx = left_edge + bar_half;
        let max_cx = (right_edge - bar_half).max(min_cx);
        let target_cx = area.center().x.clamp(min_cx, max_cx);
        let center_x = ctx.animate_value_with_time(Id::new("studio-bar-center-x"), target_cx, ctx_anim(ctx, 0.22));
        let top_y = area.min.y + MARGIN;

        let mut help_clicked_this_frame = false;
        let bar_area = egui::Area::new(egui::Id::new("top-studio-bar"))
            .pivot(Align2::CENTER_TOP)
            .fixed_pos(Pos2::new(center_x, top_y))
            .show(ctx, |ui| {
                Frame::new()
                    .fill(palette.surface_elevated)
                    .stroke(Stroke::NONE)
                    .corner_radius(19)
                    .inner_margin(Margin::symmetric(6, 5))
                    .shadow(palette.pill().shadow)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            if !minimal {
                                let mode_labels: &[(ColorMode, &str, &str)] = if compact {
                                    &[
                                        (ColorMode::Spectrum, "Spec", "3D multi-stop spectrum (1)"),
                                        (ColorMode::Cluster, "Top", "Color by semantic topic (2)"),
                                        (ColorMode::Age, "Age", "Chronological gradient (3)"),
                                        (ColorMode::HubHeat, "Hub", "Activity & hub heat map (4)"),
                                        (ColorMode::TimeOfDay, "24h", "Local time of day (5)"),
                                    ]
                                } else {
                                    &[
                                        (ColorMode::Spectrum, "Spectrum", "3D multi-stop spectrum (1)"),
                                        (ColorMode::Cluster, "Topics", "Color by semantic topic (2)"),
                                        (ColorMode::Age, "Age", "Chronological gradient (3)"),
                                        (ColorMode::HubHeat, "Hubs", "Activity & hub heat map (4)"),
                                        (ColorMode::TimeOfDay, "Time", "Local time of day (5)"),
                                    ]
                                };
                                for &(mode, label, tip) in mode_labels {
                                    let active = input.settings.color_mode == mode;
                                    if optical_pill_btn(ui, label, Some(palette.teal), active, palette)
                                        .on_hover_text(tip)
                                        .clicked()
                                    {
                                        input.settings.color_mode = mode;
                                        response.scene_changed = true;
                                    }
                                }
                            }
                            if !compact {
                                hairline_v(ui, palette);
                                if optical_pill_btn(
                                    ui,
                                    "Pools",
                                    Some(palette.teal),
                                    input.settings.cluster_jelly,
                                    palette,
                                )
                                .on_hover_text("Toggle translucent concept jelly pools (J)")
                                .clicked()
                                {
                                    input.settings.cluster_jelly = !input.settings.cluster_jelly;
                                    response.scene_changed = true;
                                }
                                if optical_pill_btn(
                                    ui,
                                    "Sparks",
                                    Some(palette.amber),
                                    input.settings.pulses && !input.settings.performance_mode,
                                    palette,
                                )
                                .on_hover_text("Toggle traveling filament sparks")
                                .clicked()
                                {
                                    input.settings.pulses = !input.settings.pulses;
                                }
                                if optical_pill_btn(
                                    ui,
                                    "Orbit",
                                    Some(palette.amber),
                                    input.settings.spin && !input.settings.performance_mode,
                                    palette,
                                )
                                .on_hover_text("Toggle slow orbital drift")
                                .clicked()
                                {
                                    input.settings.spin = !input.settings.spin;
                                }
                                if optical_pill_btn(
                                    ui,
                                    "Still",
                                    Some(palette.teal),
                                    input.settings.performance_mode,
                                    palette,
                                )
                                .on_hover_text("Performance mode — freeze all animations for low CPU/GPU usage (P)")
                                .clicked()
                                {
                                    input.settings.performance_mode = !input.settings.performance_mode;
                                    response.perf_changed = true;
                                }
                            }
                            if !minimal {
                                hairline_v(ui, palette);
                            }
                            if optical_pill_btn(ui, "Fit", None, false, palette).on_hover_text("Fit map (F)").clicked() {
                                response.command = Some(Command::Fit);
                            }
                            let theme_label = if palette.is_light { "Dark" } else { "Paper" };
                            if optical_pill_btn(ui, theme_label, None, false, palette)
                                .on_hover_text("Toggle Light / Dark theme (T)")
                                .clicked()
                            {
                                input.settings.toggle_light_dark();
                                response.theme_changed = true;
                                response.scene_changed = true;
                            }
                            if optical_pill_btn(ui, "?", None, self.help_open, palette)
                                .on_hover_text("Shortcuts & controls")
                                .clicked()
                            {
                                self.help_open = !self.help_open;
                                help_clicked_this_frame = true;
                            }
                        });
                    });
            });

        let help_t = anim_bool(ctx, Id::new("controls-help-open"), self.help_open, 0.18);
        if help_t > 0.01 {
            let help_cx = center_x.clamp(area.min.x + 165.0, (area.max.x - 165.0).max(area.min.x + 165.0));
            let help_area = egui::Area::new(egui::Id::new("controls-help"))
                .order(egui::Order::Foreground)
                .pivot(Align2::CENTER_TOP)
                .fixed_pos(Pos2::new(help_cx, top_y + 42.0 - 8.0 * (1.0 - help_t)))
                .show(ctx, |ui| {
                    ui.multiply_opacity(help_t);
                    ui.set_max_width(320.0);
                    palette.tip().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("SHORTCUTS").font(FontId::monospace(10.0)).color(palette.amber));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if icon_glyph_btn(ui, "×", 18.0, palette.ink_muted, palette).clicked() {
                                    self.help_open = false;
                                }
                            });
                        });
                        ui.add_space(4.0);
                        for (key, desc) in [
                            ("1 – 5", "Spectrum · Topics · Age · Hubs · Time"),
                            ("C · G", "Color palette · Brain structure"),
                            ("S · B · T", "Node shape · Backdrop · Theme"),
                            ("J · D · P", "Jelly pools · Today · Still mode"),
                            ("Left drag", "Rotate (around selected node)"),
                            ("Q / E / Arrows", "Orbit camera by keyboard"),
                            ("Right / Mid / Shift", "Pan across space"),
                            ("Scroll / + -", "Zoom in / out"),
                            ("/ or Ctrl+F", "Full-text search"),
                            ("F / Home · R", "Center & fit · Reset angle"),
                            ("Esc", "Close help · Clear search/card"),
                        ] {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(key).font(FontId::monospace(10.2)).color(palette.teal));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(RichText::new(desc).color(palette.ink_muted).small());
                                });
                            });
                        }
                    });
                });
            // Dismiss help popover on click outside both the popover and studio bar.
            if self.help_open
                && !help_clicked_this_frame
                && ctx.input(|i| i.pointer.any_pressed())
                && let Some(pos) = ctx.input(|i| i.pointer.interact_pos())
                && !help_area.response.rect.contains(pos)
                && !bar_area.response.rect.contains(pos)
            {
                self.help_open = false;
            }
        }
    }

    /// Semi-transparent smoked-glass System Monitor card anchored in the top-right corner,
    /// displaying total vs. Chat Brain CPU, GPU, RAM, and app drive storage footprint in GB.
    fn telemetry_panel(&mut self, ctx: &egui::Context, input: &Input) {
        let area = input.area;
        let palette = input.palette;
        let tel = &input.telemetry;

        let wants_visible = input.settings.show_telemetry
            && self.selected.is_none()
            && area.height() >= 340.0
            && (!input.panel_open || area.width() >= 640.0);
        let vis_t = anim_bool(ctx, Id::new("telemetry-hud-vis"), wants_visible, 0.20);
        if vis_t <= 0.01 {
            return;
        }

        let card_id = Id::new("brain-telemetry-hud");
        let open_t = anim_bool(ctx, card_id.with("open"), self.telemetry_open, 0.22);
        let slide_y = -14.0 * (1.0 - vis_t);
        let anchor = Pos2::new(area.max.x - MARGIN, area.min.y + MARGIN + slide_y);

        egui::Area::new(card_id)
            .order(egui::Order::Middle)
            .pivot(Align2::RIGHT_TOP)
            .fixed_pos(anchor)
            .interactable(wants_visible)
            .show(ctx, |ui| {
                ui.multiply_opacity(vis_t);
                palette.glass_card().show(ui, |ui| {
                    ui.set_width(STATS_WIDTH);
                    ui.spacing_mut().item_spacing.y = 2.0;

                    // Clickable header row: SYSTEM eyebrow + compact collapsed summary + rotating chevron.
                    let hdr_w = ui.available_width();
                    let (hdr_rect, hdr_resp) = ui.allocate_exact_size(Vec2::new(hdr_w, 20.0), Sense::click());
                    let hdr_hov = hdr_resp.hovered();
                    let hdr_tip = if self.telemetry_open { "Collapse system monitor" } else { "Expand system monitor" };
                    if hdr_resp.on_hover_text(hdr_tip).clicked() {
                        self.telemetry_open = !self.telemetry_open;
                    }
                    let hov_t = anim_bool(ctx, card_id.with("hdr-hov"), hdr_hov, 0.13);
                    let p = ui.painter();
                    if hov_t > 0.01 {
                        p.rect_filled(
                            hdr_rect.expand2(Vec2::new(4.0, 1.5)),
                            6.0,
                            lerp_color(Color32::TRANSPARENT, palette.subtle, hov_t),
                        );
                    }
                    let cy = hdr_rect.center().y;
                    let title_g = p.layout_no_wrap("SYSTEM".to_owned(), FontId::monospace(9.8), palette.amber);
                    p.galley(Pos2::new(hdr_rect.left(), cy - title_g.size().y * 0.5), title_g, palette.amber);

                    let summary = if !tel.ready {
                        "SAMPLING…".to_owned()
                    } else if open_t < 0.5 {
                        if tel.gpu_available {
                            format!("CPU {:.0}% · GPU {:.0}%", tel.cpu_total_pct, tel.gpu_total_pct)
                        } else {
                            format!("CPU {:.0}%", tel.cpu_total_pct)
                        }
                    } else {
                        "TOTAL · APP".to_owned()
                    };
                    let sum_g = p.layout_no_wrap(summary, FontId::monospace(9.2), palette.ink_faint);
                    p.galley(
                        Pos2::new(hdr_rect.right() - 20.0 - sum_g.size().x, cy - sum_g.size().y * 0.5),
                        sum_g,
                        palette.ink_faint,
                    );

                    // Rotating chevron (top-anchored: up when expanded, down when collapsed).
                    let chev_c = Pos2::new(hdr_rect.right() - 7.0, cy);
                    let angle = std::f32::consts::PI * open_t;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let rot = |v: Vec2| {
                        Pos2::new(chev_c.x + v.x * cos_a - v.y * sin_a, chev_c.y + v.x * sin_a + v.y * cos_a)
                    };
                    let chev_col = lerp_color(palette.ink_muted, palette.ink, hov_t.max(open_t * 0.35));
                    let st = Stroke::new(1.4, chev_col);
                    p.line_segment([rot(Vec2::new(-3.5, -1.6)), rot(Vec2::new(0.0, 2.0))], st);
                    p.line_segment([rot(Vec2::new(0.0, 2.0)), rot(Vec2::new(3.5, -1.6))], st);

                    if open_t <= 0.002 {
                        return;
                    }

                    let div_col = lerp_color(Color32::TRANSPARENT, palette.line, open_t);
                    let (div, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 6.0 * open_t), Sense::hover());
                    ui.painter().line_segment(
                        [Pos2::new(div.left(), div.center().y), Pos2::new(div.right(), div.center().y)],
                        Stroke::new(1.0, div_col),
                    );
                    ui.add_space(2.0 * open_t);

                    let render_rows = |ui: &mut egui::Ui| {
                        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
                        const MIB: f64 = 1024.0 * 1024.0;

                        // CPU
                        let cpu_val = if tel.ready {
                            format!("{:.0}% · {:.1}%", tel.cpu_total_pct, tel.cpu_app_pct)
                        } else {
                            "—".to_owned()
                        };
                        let cpu_tip = format!(
                            "System CPU: {:.1}% ({} logical cores)\nChat Brain: {:.2}%",
                            tel.cpu_total_pct, tel.cpu_cores, tel.cpu_app_pct
                        );
                        telemetry_bar_row(
                            ui,
                            "CPU",
                            &cpu_val,
                            (tel.cpu_total_pct / 100.0).clamp(0.0, 1.0),
                            (tel.cpu_app_pct / 100.0).clamp(0.0, 1.0),
                            palette.teal,
                            palette,
                        )
                        .on_hover_text(cpu_tip);

                        // GPU
                        let gpu_val = if !tel.ready {
                            "—".to_owned()
                        } else if tel.gpu_available {
                            format!("{:.0}% · {:.1}%", tel.gpu_total_pct, tel.gpu_app_pct)
                        } else {
                            "N/A".to_owned()
                        };
                        let gpu_hdr = if tel.gpu_name.is_empty() { "GPU" } else { tel.gpu_name.as_str() };
                        let gpu_tip = if tel.gpu_available {
                            format!(
                                "{gpu_hdr}\nSystem GPU: {:.1}%\nChat Brain: {:.2}%",
                                tel.gpu_total_pct, tel.gpu_app_pct
                            )
                        } else {
                            format!("{gpu_hdr}\nGPU engine counters unavailable")
                        };
                        telemetry_bar_row(
                            ui,
                            "GPU",
                            &gpu_val,
                            if tel.gpu_available { (tel.gpu_total_pct / 100.0).clamp(0.0, 1.0) } else { 0.0 },
                            if tel.gpu_available { (tel.gpu_app_pct / 100.0).clamp(0.0, 1.0) } else { 0.0 },
                            palette.amber,
                            palette,
                        )
                        .on_hover_text(gpu_tip);

                        // RAM
                        let ram_total_gb = tel.ram_total_bytes as f64 / GIB;
                        let ram_used_gb = tel.ram_used_bytes as f64 / GIB;
                        let ram_app_gb = tel.ram_app_bytes as f64 / GIB;
                        let ram_app_mb = tel.ram_app_bytes as f64 / MIB;
                        let ram_app_str = if ram_app_gb >= 1.0 {
                            format!("{ram_app_gb:.2} GB")
                        } else {
                            format!("{ram_app_mb:.0} MB")
                        };
                        let ram_val = if tel.ready && tel.ram_total_bytes > 0 {
                            format!("{ram_used_gb:.1}/{ram_total_gb:.0} GB · {ram_app_str}")
                        } else {
                            "—".to_owned()
                        };
                        let ram_sys_frac = if tel.ram_total_bytes > 0 {
                            (tel.ram_used_bytes as f64 / tel.ram_total_bytes as f64).clamp(0.0, 1.0) as f32
                        } else {
                            0.0
                        };
                        let ram_app_frac = if tel.ram_total_bytes > 0 {
                            (tel.ram_app_bytes as f64 / tel.ram_total_bytes as f64).clamp(0.0, 1.0) as f32
                        } else {
                            0.0
                        };
                        let ram_tip = format!(
                            "System RAM: {ram_used_gb:.2} / {ram_total_gb:.1} GB ({:.0}%)\nChat Brain: {ram_app_mb:.1} MB ({ram_app_gb:.3} GB · {:.2}%)",
                            ram_sys_frac * 100.0,
                            ram_app_frac * 100.0
                        );
                        telemetry_bar_row(ui, "RAM", &ram_val, ram_sys_frac, ram_app_frac, palette.teal, palette)
                            .on_hover_text(ram_tip);

                        // App Storage on host drive (in GB)
                        let app_gb = tel.app_storage_bytes as f64 / GIB;
                        let drive_total_gb = tel.drive_total_bytes as f64 / GIB;
                        let drive_free_gb = tel.drive_free_bytes as f64 / GIB;
                        let drive_used_gb = (drive_total_gb - drive_free_gb).max(0.0);
                        let drive_lbl = if tel.drive_label.is_empty() { "Disk" } else { tel.drive_label.as_str() };
                        let disk_val = if tel.ready && tel.drive_total_bytes > 0 {
                            format!("{app_gb:.2} GB / {drive_total_gb:.0} GB ({drive_lbl})")
                        } else if tel.ready {
                            format!("{app_gb:.2} GB")
                        } else {
                            "—".to_owned()
                        };
                        let drive_used_frac = if tel.drive_total_bytes > 0 {
                            (drive_used_gb / drive_total_gb).clamp(0.0, 1.0) as f32
                        } else {
                            0.0
                        };
                        let app_disk_frac = if tel.drive_total_bytes > 0 {
                            (tel.app_storage_bytes as f64 / tel.drive_total_bytes as f64).clamp(0.0, 1.0) as f32
                        } else {
                            0.0
                        };
                        let disk_tip = format!(
                            "Drive {drive_lbl} {drive_used_gb:.1} / {drive_total_gb:.0} GB used ({drive_free_gb:.1} GB free)\n\
                             Chat Brain: {app_gb:.3} GB ({:.3}% of drive)\n\
                             • Database: {:.1} MB\n\
                             • Model & assets: {:.1} MB\n\
                             • Binary: {:.1} MB",
                            app_disk_frac * 100.0,
                            tel.db_bytes as f64 / MIB,
                            tel.assets_bytes as f64 / MIB,
                            tel.exe_bytes as f64 / MIB
                        );
                        telemetry_bar_row(ui, "Storage", &disk_val, drive_used_frac, app_disk_frac, palette.amber, palette)
                            .on_hover_text(disk_tip);
                    };

                    let h_id = card_id.with("measured-h");
                    if open_t >= 0.998 {
                        let start_y = ui.cursor().top();
                        render_rows(ui);
                        let measured = (ui.cursor().top() - start_y).max(1.0);
                        ctx.data_mut(|d| d.insert_temp(h_id, measured));
                    } else {
                        let full_h: f32 = ctx.data(|d| d.get_temp(h_id)).unwrap_or(118.0);
                        let cur_h = (full_h * open_t).max(1.0);
                        let (clip_rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), cur_h), Sense::hover());
                        let content_rect = Rect::from_min_size(
                            Pos2::new(clip_rect.left(), clip_rect.top()),
                            Vec2::new(clip_rect.width(), full_h + 12.0),
                        );
                        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(content_rect));
                        child.set_clip_rect(clip_rect.intersect(ui.clip_rect()));
                        child.multiply_opacity(open_t);
                        render_rows(&mut child);
                    }
                });
            });
    }

    /// Semi-transparent smoked-glass Insights card anchored in the bottom-right corner.
    /// Smoothly hides while the right-side conversation card is open, collapses on click,
    /// and slides horizontally to a dedicated widget-settings page for customizing visible metrics.
    fn insights_panel(&mut self, ctx: &egui::Context, input: &mut Input, bottom_pad: f32, picked: &mut Option<usize>) {
        let area = input.area;
        let palette = input.palette;
        let ins = &input.graph.insights;
        let date_fmt = input.settings.date_format;

        let wants_visible = input.settings.show_stats
            && ins.total_chats > 0
            && self.selected.is_none()
            && area.height() >= 340.0
            && (!input.panel_open || area.width() >= 640.0);
        let vis_t = anim_bool(ctx, Id::new("insights-hud-vis"), wants_visible, 0.20);
        if vis_t <= 0.01 {
            return;
        }

        let card_id = Id::new("brain-insights-hud");
        let open_t = anim_bool(ctx, card_id.with("open"), self.stats_open, 0.22);
        let slide_t = anim_bool(ctx, card_id.with("settings-slide"), self.stats_settings, 0.24);
        let slide_y = 14.0 * (1.0 - vis_t);
        let anchor = Pos2::new(area.max.x - MARGIN, area.max.y - bottom_pad + slide_y);

        egui::Area::new(card_id)
            .order(egui::Order::Middle)
            .pivot(Align2::RIGHT_BOTTOM)
            .fixed_pos(anchor)
            .interactable(wants_visible)
            .show(ctx, |ui| {
                ui.multiply_opacity(vis_t);
                palette.glass_card().show(ui, |ui| {
                    ui.set_width(STATS_WIDTH);
                    ui.spacing_mut().item_spacing.y = 1.0;

                    // Header row: left title (or ← Back when on settings page) + count + settings icon + chevron.
                    let hdr_w = ui.available_width();
                    let (hdr_rect, _) = ui.allocate_exact_size(Vec2::new(hdr_w, 20.0), Sense::hover());
                    let cy = hdr_rect.center().y;

                    // Interactive zones: right chevron (collapse), settings button (slide page), main title bar.
                    let chev_rect = Rect::from_center_size(Pos2::new(hdr_rect.right() - 8.0, cy), Vec2::new(18.0, 20.0));
                    let gear_rect = Rect::from_center_size(Pos2::new(hdr_rect.right() - 28.0, cy), Vec2::new(18.0, 20.0));
                    let show_gear = self.stats_open || open_t > 0.15;
                    let main_right = if show_gear { gear_rect.left() - 2.0 } else { chev_rect.left() - 2.0 };
                    let main_rect = Rect::from_min_max(hdr_rect.min, Pos2::new(main_right.max(hdr_rect.left() + 40.0), hdr_rect.max.y));

                    let chev_resp = ui
                        .interact(chev_rect, card_id.with("hdr-chev"), Sense::click())
                        .on_hover_text(if self.stats_open { "Collapse insights" } else { "Expand insights" });
                    let gear_resp = if show_gear {
                        Some(
                            ui.interact(gear_rect, card_id.with("hdr-gear"), Sense::click())
                                .on_hover_text(if self.stats_settings {
                                    "Back to insights"
                                } else {
                                    "Customize insights widget"
                                }),
                        )
                    } else {
                        None
                    };
                    let main_tip = if self.stats_settings {
                        "Back to insights"
                    } else if self.stats_open {
                        "Collapse insights"
                    } else {
                        "Expand insights"
                    };
                    let main_resp = ui
                        .interact(main_rect, card_id.with("hdr-main"), Sense::click())
                        .on_hover_text(main_tip);

                    if chev_resp.clicked() {
                        self.stats_open = !self.stats_open;
                        if !self.stats_open {
                            self.stats_settings = false;
                        }
                    } else if gear_resp.as_ref().is_some_and(egui::Response::clicked) {
                        self.stats_settings = !self.stats_settings;
                        self.stats_open = true;
                    } else if main_resp.clicked() {
                        if self.stats_settings {
                            self.stats_settings = false;
                        } else {
                            self.stats_open = !self.stats_open;
                        }
                    }

                    let main_hov = anim_bool(ctx, card_id.with("hdr-main-hov"), main_resp.hovered(), 0.13);
                    let chev_hov = anim_bool(ctx, card_id.with("hdr-chev-hov"), chev_resp.hovered(), 0.13);
                    let gear_hov = anim_bool(
                        ctx,
                        card_id.with("hdr-gear-hov"),
                        gear_resp.as_ref().is_some_and(egui::Response::hovered),
                        0.13,
                    );

                    let p = ui.painter();
                    if main_hov > 0.01 {
                        p.rect_filled(
                            main_rect.expand2(Vec2::new(4.0, 1.0)),
                            6.0,
                            lerp_color(Color32::TRANSPARENT, palette.subtle, main_hov),
                        );
                    }
                    if chev_hov > 0.01 {
                        p.rect_filled(chev_rect, 5.5, lerp_color(Color32::TRANSPARENT, palette.subtle, chev_hov));
                    }

                    // Cross-sliding header titles clipped cleanly inside `main_rect`.
                    let title_clip = p.with_clip_rect(main_rect.expand2(Vec2::new(2.0, 2.0)));
                    if slide_t < 0.998 {
                        let a = 1.0 - slide_t;
                        let shift_x = -slide_t * 24.0;
                        let count_str = format!("{} CHATS", format_with_commas(ins.total_chats as u64));
                        let tcol = Color32::from_rgba_unmultiplied(
                            palette.amber.r(),
                            palette.amber.g(),
                            palette.amber.b(),
                            (255.0 * a) as u8,
                        );
                        let count_g = title_clip.layout_no_wrap(count_str, FontId::monospace(9.8), tcol);
                        title_clip.galley(
                            Pos2::new(main_rect.left() + shift_x, cy - count_g.size().y * 0.5),
                            count_g,
                            tcol,
                        );
                    }
                    if slide_t > 0.002 {
                        let a = slide_t;
                        let shift_x = (1.0 - slide_t) * 24.0;
                        let base_arrow = lerp_color(palette.ink_muted, palette.teal, main_hov);
                        let arrow_col = Color32::from_rgba_unmultiplied(
                            base_arrow.r(),
                            base_arrow.g(),
                            base_arrow.b(),
                            (255.0 * a) as u8,
                        );
                        // Crisp left-pointing back arrow vector.
                        let ax = main_rect.left() + 2.0 + shift_x;
                        let ast = Stroke::new(1.35, arrow_col);
                        title_clip.line_segment([Pos2::new(ax + 7.5, cy), Pos2::new(ax + 1.0, cy)], ast);
                        title_clip.line_segment([Pos2::new(ax + 4.0, cy - 3.0), Pos2::new(ax + 1.0, cy)], ast);
                        title_clip.line_segment([Pos2::new(ax + 4.0, cy + 3.0), Pos2::new(ax + 1.0, cy)], ast);

                        let lbl_col = Color32::from_rgba_unmultiplied(
                            palette.teal.r(),
                            palette.teal.g(),
                            palette.teal.b(),
                            (255.0 * a) as u8,
                        );
                        let cfg_g = title_clip.layout_no_wrap("WIDGET SETTINGS".to_owned(), FontId::monospace(9.6), lbl_col);
                        title_clip.galley(
                            Pos2::new(main_rect.left() + 14.0 + shift_x, cy - cfg_g.size().y * 0.5),
                            cfg_g,
                            lbl_col,
                        );
                    }

                    // Crisp 2-rail tune/sliders vector button for opening the widget settings screen.
                    if show_gear {
                        let gear_vis = open_t.clamp(0.0, 1.0);
                        let bg_t = gear_hov.max(slide_t * 0.55);
                        if bg_t > 0.01 {
                            let bg = lerp_color(Color32::TRANSPARENT, palette.subtle, bg_t * gear_vis);
                            p.rect_filled(gear_rect, 5.5, bg);
                        }
                        let base_col = lerp_color(
                            lerp_color(palette.ink_faint, palette.ink, gear_hov),
                            palette.teal,
                            slide_t,
                        );
                        let icon_col = Color32::from_rgba_unmultiplied(
                            base_col.r(),
                            base_col.g(),
                            base_col.b(),
                            (255.0 * gear_vis) as u8,
                        );
                        let gc = gear_rect.center();
                        let rail_st = Stroke::new(1.15, icon_col);
                        // Top slider rail + dot (slides right when active)
                        let y_top = gc.y - 2.6;
                        let y_bot = gc.y + 2.6;
                        p.line_segment([Pos2::new(gc.x - 4.8, y_top), Pos2::new(gc.x + 4.8, y_top)], rail_st);
                        p.line_segment([Pos2::new(gc.x - 4.8, y_bot), Pos2::new(gc.x + 4.8, y_bot)], rail_st);
                        let knob1_x = gc.x - 1.8 + 3.6 * slide_t;
                        let knob2_x = gc.x + 1.8 - 3.6 * slide_t;
                        p.circle_filled(Pos2::new(knob1_x, y_top), 1.85, icon_col);
                        p.circle_filled(Pos2::new(knob2_x, y_bot), 1.85, icon_col);
                    }

                    // Rotating chevron: down when expanded, pointing up when collapsed (since anchored at bottom).
                    let chev_c = chev_rect.center();
                    let angle = std::f32::consts::PI * (1.0 - open_t);
                    let (sin_a, cos_a) = angle.sin_cos();
                    let rot = |v: Vec2| {
                        Pos2::new(chev_c.x + v.x * cos_a - v.y * sin_a, chev_c.y + v.x * sin_a + v.y * cos_a)
                    };
                    let chev_col = lerp_color(palette.ink_muted, palette.ink, chev_hov.max(main_hov * 0.5).max(open_t * 0.35));
                    let st = Stroke::new(1.4, chev_col);
                    p.line_segment([rot(Vec2::new(-3.5, -1.6)), rot(Vec2::new(0.0, 2.0))], st);
                    p.line_segment([rot(Vec2::new(0.0, 2.0)), rot(Vec2::new(3.5, -1.6))], st);

                    if open_t <= 0.002 {
                        return;
                    }

                    // Hairline divider fading with expansion.
                    let div_col = lerp_color(Color32::TRANSPARENT, palette.line, open_t);
                    let (div, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 6.0 * open_t), Sense::hover());
                    ui.painter().line_segment(
                        [Pos2::new(div.left(), div.center().y), Pos2::new(div.right(), div.center().y)],
                        Stroke::new(1.0, div_col),
                    );
                    ui.add_space(2.0 * open_t);

                    let cfg_snapshot = input.settings.insights;
                    let mut open_settings_clicked = false;

                    let mut render_stats_page = |ui: &mut egui::Ui| {
                        let mut shown_any = false;
                        if ins.dated_chats > 0 && ins.span_days > 0 {
                            if cfg_snapshot.avg_chats_per_day {
                                shown_any = true;
                                let avg_str = if ins.avg_chats_per_day >= 10.0 {
                                    format!("{:.1} / d", ins.avg_chats_per_day)
                                } else {
                                    format!("{:.2} / d", ins.avg_chats_per_day)
                                };
                                let tip = format!(
                                    "{:.2} chats/day across {} days ({:.1}/day on active days)",
                                    ins.avg_chats_per_day,
                                    format_with_commas(ins.span_days),
                                    ins.avg_chats_per_active_day
                                );
                                insight_row(ui, "Avg chats / day", &avg_str, Some(palette.teal), false, palette)
                                    .on_hover_text(tip);
                            }

                            if cfg_snapshot.active_days {
                                shown_any = true;
                                let pct = (ins.active_days as f64 / ins.span_days as f64) * 100.0;
                                let active_str = format!("{}d · {:.0}%", format_with_commas(ins.active_days), pct);
                                let active_tip = match (ins.first_day_unix, ins.last_day_unix) {
                                    (Some(lo), Some(hi)) => format!(
                                        "Chatted on {} of {} days ({} → {})",
                                        format_with_commas(ins.active_days),
                                        format_with_commas(ins.span_days),
                                        super::format_date(lo, date_fmt),
                                        super::format_date(hi, date_fmt),
                                    ),
                                    _ => format!("{} active days", format_with_commas(ins.active_days)),
                                };
                                insight_row(ui, "Active days", &active_str, None, false, palette).on_hover_text(active_tip);
                            }

                            if cfg_snapshot.longest_streak && ins.longest_streak_days > 0 {
                                shown_any = true;
                                let streak_str = if ins.longest_streak_days == 1 {
                                    "1 day".to_owned()
                                } else {
                                    format!("{} days", format_with_commas(ins.longest_streak_days))
                                };
                                let streak_tip = match ins.longest_streak_range {
                                    Some((lo, hi)) => format!(
                                        "Longest daily streak: {} → {}",
                                        super::format_date(lo, date_fmt),
                                        super::format_date(hi, date_fmt)
                                    ),
                                    None => "Longest consecutive run of active days".to_owned(),
                                };
                                insight_row(ui, "Longest streak", &streak_str, None, false, palette)
                                    .on_hover_text(streak_tip);
                            }

                            if cfg_snapshot.busiest_day
                                && let Some((day_ts, cnt)) = ins.busiest_day
                            {
                                shown_any = true;
                                let day_fmt = super::format_date(day_ts, date_fmt);
                                let busy_str = format!("{cnt} · {day_fmt}");
                                let busy_tip = format!("Peak single day: {cnt} chats started on {day_fmt}");
                                insight_row(ui, "Busiest day", &busy_str, None, false, palette).on_hover_text(busy_tip);
                            }

                            if cfg_snapshot.peak_hour
                                && let Some((hour, cnt, share)) = ins.peak_hour
                            {
                                shown_any = true;
                                let next_h = (hour + 1) % 24;
                                let hour_str = format!("{hour:02}:00 · {:.0}%", share * 100.0);
                                let hour_tip = format!(
                                    "{} — {} chats between {hour:02}:00 and {next_h:02}:00 (local time)",
                                    insights::chronotype(hour),
                                    format_with_commas(u64::from(cnt))
                                );
                                insight_row(ui, "Peak hour", &hour_str, None, false, palette).on_hover_text(hour_tip);
                            }

                            if cfg_snapshot.peak_weekday
                                && let Some((wd, cnt, share)) = ins.peak_weekday
                            {
                                shown_any = true;
                                let wd_str = format!("{} · {:.0}%", insights::weekday_short(wd), share * 100.0);
                                let wd_tip = format!(
                                    "{} is your most active weekday ({} chats)",
                                    insights::weekday_full(wd),
                                    format_with_commas(u64::from(cnt))
                                );
                                insight_row(ui, "Peak weekday", &wd_str, None, false, palette).on_hover_text(wd_tip);
                            }
                        }

                        if cfg_snapshot.messages && ins.total_messages > 0 {
                            shown_any = true;
                            let msg_str =
                                format!("{} · {:.1}/chat", format_compact(ins.total_messages), ins.avg_msgs_per_chat);
                            let assistant = ins.total_messages.saturating_sub(ins.user_messages);
                            let msg_tip = format!(
                                "{} total messages ({} you · {} assistant)",
                                format_with_commas(ins.total_messages),
                                format_with_commas(ins.user_messages),
                                format_with_commas(assistant)
                            );
                            insight_row(ui, "Messages", &msg_str, None, false, palette).on_hover_text(msg_tip);
                        }

                        if cfg_snapshot.est_words && ins.est_words > 0 {
                            shown_any = true;
                            let words_str = format!("~{}", format_compact(ins.est_words));
                            let novels = ins.est_words as f64 / 80_000.0;
                            let words_tip = if novels >= 0.5 {
                                format!(
                                    "~{} words written by you · ≈ {:.1} full novels total",
                                    format_compact(ins.est_user_words),
                                    novels
                                )
                            } else {
                                format!("~{} words written by you", format_compact(ins.est_user_words))
                            };
                            insight_row(ui, "Est. words", &words_str, None, false, palette).on_hover_text(words_tip);
                        }

                        if cfg_snapshot.first_chat
                            && let Some((node_idx, first_ts)) = ins.first_chat
                        {
                            shown_any = true;
                            let date_str = super::format_date(first_ts, date_fmt);
                            let resp = insight_row(ui, "First chat", &date_str, Some(palette.teal), true, palette)
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(format!("Click to jump to your very first chat ({date_str})"));
                            if resp.clicked() {
                                *picked = Some(node_idx);
                            }
                        }

                        if cfg_snapshot.longest_chat
                            && let Some((node_idx, cnt)) = ins.longest_chat
                        {
                            shown_any = true;
                            let val = format!("{} msgs", format_with_commas(cnt));
                            let resp = insight_row(ui, "Longest chat", &val, Some(palette.amber), true, palette)
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(format!(
                                    "Click to jump to longest conversation ({} messages)",
                                    format_with_commas(cnt)
                                ));
                            if resp.clicked() {
                                *picked = Some(node_idx);
                            }
                        }

                        if cfg_snapshot.most_connected
                            && let Some((node_idx, deg)) = ins.top_hub
                        {
                            shown_any = true;
                            let val = format!("{} links", format_with_commas(deg as u64));
                            let resp = insight_row(ui, "Most connected", &val, Some(palette.teal), true, palette)
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(format!(
                                    "Click to jump to top semantic hub (avg {:.1} links/chat)",
                                    ins.avg_links_per_chat
                                ));
                            if resp.clicked() {
                                *picked = Some(node_idx);
                            }
                        }

                        if !shown_any {
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("All metrics hidden")
                                        .font(FontId::proportional(11.4))
                                        .color(palette.ink_faint),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add(
                                            Button::new(
                                                RichText::new("Configure →")
                                                    .font(FontId::monospace(9.8))
                                                    .color(palette.teal),
                                            )
                                            .frame(false),
                                        )
                                        .clicked()
                                    {
                                        open_settings_clicked = true;
                                    }
                                });
                            });
                            ui.add_space(2.0);
                        }
                    };

                    let mut cfg_mut = input.settings.insights;
                    let mut render_settings_page = |ui: &mut egui::Ui| {
                        insight_toggle_row(ui, "Avg chats / day", &mut cfg_mut.avg_chats_per_day, palette);
                        insight_toggle_row(ui, "Active days", &mut cfg_mut.active_days, palette);
                        insight_toggle_row(ui, "Busiest day", &mut cfg_mut.busiest_day, palette);
                        insight_toggle_row(ui, "Peak hour", &mut cfg_mut.peak_hour, palette);
                        insight_toggle_row(ui, "Peak weekday", &mut cfg_mut.peak_weekday, palette);
                        insight_toggle_row(ui, "Messages", &mut cfg_mut.messages, palette);
                        insight_toggle_row(ui, "First chat", &mut cfg_mut.first_chat, palette);
                        insight_toggle_row(ui, "Longest streak", &mut cfg_mut.longest_streak, palette);
                        insight_toggle_row(ui, "Est. words", &mut cfg_mut.est_words, palette);
                        insight_toggle_row(ui, "Longest chat", &mut cfg_mut.longest_chat, palette);
                        insight_toggle_row(ui, "Most connected", &mut cfg_mut.most_connected, palette);

                        ui.add_space(3.0);
                        let (sep, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 4.0), Sense::hover());
                        ui.painter().line_segment(
                            [Pos2::new(sep.left(), sep.center().y), Pos2::new(sep.right(), sep.center().y)],
                            Stroke::new(1.0, palette.line),
                        );
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            let all_on = cfg_mut.is_all_enabled();
                            let all_lbl = if all_on { "All shown" } else { "Show all" };
                            let all_col = if all_on { palette.ink_faint } else { palette.teal };
                            if ui
                                .add_enabled(
                                    !all_on,
                                    Button::new(RichText::new(all_lbl).font(FontId::monospace(9.6)).color(all_col))
                                        .frame(false),
                                )
                                .clicked()
                            {
                                cfg_mut = crate::settings::InsightsConfig::all_enabled();
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let is_def = cfg_mut == crate::settings::InsightsConfig::default();
                                let rst_col = if is_def { palette.ink_faint } else { palette.amber };
                                if ui
                                    .add_enabled(
                                        !is_def,
                                        Button::new(RichText::new("Defaults").font(FontId::monospace(9.6)).color(rst_col))
                                            .frame(false),
                                    )
                                    .clicked()
                                {
                                    cfg_mut = crate::settings::InsightsConfig::default();
                                }
                            });
                        });
                    };

                    let h_stats_id = card_id.with("measured-h-stats");
                    let h_cfg_id = card_id.with("measured-h-cfg");

                    if open_t >= 0.998 && slide_t <= 0.002 {
                        let start_y = ui.cursor().top();
                        render_stats_page(ui);
                        let measured = (ui.cursor().top() - start_y).max(1.0);
                        ctx.data_mut(|d| d.insert_temp(h_stats_id, measured));
                    } else if open_t >= 0.998 && slide_t >= 0.998 {
                        let start_y = ui.cursor().top();
                        render_settings_page(ui);
                        let measured = (ui.cursor().top() - start_y).max(1.0);
                        ctx.data_mut(|d| d.insert_temp(h_cfg_id, measured));
                    } else {
                        let stats_h: f32 = ctx.data(|d| d.get_temp(h_stats_id)).unwrap_or(146.0);
                        let cfg_h: f32 = ctx.data(|d| d.get_temp(h_cfg_id)).unwrap_or(258.0);
                        let target_h = stats_h + (cfg_h - stats_h) * slide_t;
                        let cur_h = (target_h * open_t).max(1.0);
                        let w = ui.available_width();
                        let (clip_rect, _) = ui.allocate_exact_size(Vec2::new(w, cur_h), Sense::hover());
                        let slide_span = w + 16.0;
                        let combined_clip = clip_rect.intersect(ui.clip_rect());

                        if slide_t < 0.998 {
                            let x = clip_rect.left() - slide_t * slide_span;
                            let rect = Rect::from_min_size(Pos2::new(x, clip_rect.top()), Vec2::new(w, stats_h + 24.0));
                            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
                            child.set_clip_rect(combined_clip);
                            child.multiply_opacity(open_t * (1.0 - slide_t * 0.72));
                            let sy = child.cursor().top();
                            render_stats_page(&mut child);
                            let measured = (child.cursor().top() - sy).max(1.0);
                            ctx.data_mut(|d| d.insert_temp(h_stats_id, measured));
                        }
                        if slide_t > 0.002 {
                            let x = clip_rect.left() + (1.0 - slide_t) * slide_span;
                            let rect = Rect::from_min_size(Pos2::new(x, clip_rect.top()), Vec2::new(w, cfg_h + 24.0));
                            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
                            child.set_clip_rect(combined_clip);
                            child.multiply_opacity(open_t * (0.28 + 0.72 * slide_t));
                            let sy = child.cursor().top();
                            render_settings_page(&mut child);
                            let measured = (child.cursor().top() - sy).max(1.0);
                            ctx.data_mut(|d| d.insert_temp(h_cfg_id, measured));
                        }
                    }

                    input.settings.insights = cfg_mut;
                    if open_settings_clicked {
                        self.stats_settings = true;
                    }
                });
            });
    }

    fn map_tab(&mut self, ui: &mut egui::Ui, input: &mut Input, response: &mut Response) {
        let palette = input.palette;

        // Logarithmic studio slider (0.1%..=100%) gives fine control at low link densities on
        // massive graphs (e.g. 200..5,000 edges out of 200,000) while still reaching 100%.
        let threshold = input.graph.threshold_for(1.0 - input.settings.link_share);
        let mut percent = (input.settings.link_share * 100.0).clamp(0.1, 100.0);
        let live_edges = if self.time_preset == TimePreset::All {
            input.graph.visible_edge_count(threshold)
        } else {
            input.visible_edges
        };
        let readout = format!("{live_edges} · ≥{threshold:.2}");
        if full_width_slider(ui, "LINKS", &readout, true, palette, &mut percent, 0.1..=100.0, true, false).changed() {
            input.settings.link_share = (percent / 100.0).clamp(0.001, 1.0);
        }

        let max_concepts = input.graph.hierarchy.max_concepts();
        if input.settings.cluster_jelly
            && input.settings.jelly_filter_mode != JellyFilterMode::ActiveLinks
            && max_concepts > 1
        {
            ui.add_space(4.0);
            concept_merge_slider(ui, "CONCEPTS", input.settings, max_concepts, palette);
        }

        let date_fmt = input.settings.date_format;
        let color_mode = input.settings.color_mode;
        let color_palette = input.settings.color_palette;
        let theme_preset = input.settings.theme;
        let accent_preset = input.settings.accent;
        let pal_name = color_palette.label().to_uppercase();
        // Smooth capsule color legend matching the active 3D node coloring mode & palette.
        let legend_sample = |t: f32| renderer::legend_color(color_mode, color_palette, theme_preset, accent_preset, t);
        let first_rgb = legend_sample(0.0);
        let last_rgb = legend_sample(1.0);
        let first_col = Color32::from_rgb(first_rgb[0], first_rgb[1], first_rgb[2]);
        let last_col = Color32::from_rgb(last_rgb[0], last_rgb[1], last_rgb[2]);
        match color_mode {
            ColorMode::Age => {
                let (min_t, max_t) = input.graph.time_span;
                if max_t > min_t {
                    ui.add_space(4.0);
                    color_legend_strip(
                        ui,
                        &super::format_date(min_t, date_fmt),
                        &super::format_date(max_t, date_fmt),
                        first_col,
                        last_col,
                        palette,
                        legend_sample,
                    );
                }
            }
            ColorMode::Spectrum => {
                ui.add_space(4.0);
                color_legend_strip(ui, "3D SPECTRUM", &pal_name, first_col, last_col, palette, legend_sample);
            }
            ColorMode::Cluster => {
                ui.add_space(4.0);
                color_legend_strip(ui, "TOPIC PALETTE", &pal_name, first_col, last_col, palette, legend_sample);
            }
            ColorMode::HubHeat => {
                ui.add_space(4.0);
                color_legend_strip(ui, "ISOLATED", "CORE HUBS", first_col, last_col, palette, legend_sample);
            }
            ColorMode::TimeOfDay => {
                ui.add_space(4.0);
                color_legend_strip(ui, "00:00 · NIGHT", "12:00 · 24:00", first_col, last_col, palette, legend_sample);
            }
        }

        ui.add_space(8.0);
        let (min_t, max_t) = input.graph.time_span;
        if max_t > min_t {
            let active_date = match self.time_preset {
                TimePreset::All => super::format_date(max_t, date_fmt),
                TimePreset::Days30 => {
                    format!("≥ {}", super::format_date((max_t - 30.0 * 86_400.0).max(min_t), date_fmt))
                }
                TimePreset::Days90 => {
                    format!("≥ {}", super::format_date((max_t - 90.0 * 86_400.0).max(min_t), date_fmt))
                }
                TimePreset::Year1 => {
                    format!("≥ {}", super::format_date((max_t - 365.0 * 86_400.0).max(min_t), date_fmt))
                }
                TimePreset::Replay => {
                    super::format_date(min_t + (max_t - min_t) * f64::from(self.timeline_progress), date_fmt)
                }
            };
            section_header(ui, "TIMELINE", &active_date, palette);
            ui.add_space(3.0);

            // 4 equal-width segments (zero wrapping; Replay leaves all presets unselected).
            let preset_idx = match self.time_preset {
                TimePreset::All => Some(0),
                TimePreset::Days30 => Some(1),
                TimePreset::Days90 => Some(2),
                TimePreset::Year1 => Some(3),
                TimePreset::Replay => None,
            };
            if let Some(next) = segmented_bar(ui, "time-presets", &["All", "30d", "90d", "1y"], preset_idx, palette) {
                self.time_preset = match next {
                    0 => TimePreset::All,
                    1 => TimePreset::Days30,
                    2 => TimePreset::Days90,
                    _ => TimePreset::Year1,
                };
                self.timeline_playing = false;
                if self.time_preset == TimePreset::All {
                    self.timeline_progress = 1.0;
                }
                response.scene_changed = true;
                response.base_edges_changed = true;
            }

            ui.add_space(4.0);
            let mut progress = if self.time_preset == TimePreset::Replay { self.timeline_progress } else { 1.0 };
            ui.horizontal(|ui| {
                let play_label = if self.timeline_playing { "Pause" } else { "Replay" };
                if optical_pill_btn(ui, play_label, Some(palette.amber), self.timeline_playing, palette)
                    .on_hover_text("Play chronological growth")
                    .clicked()
                {
                    if self.timeline_playing {
                        self.timeline_playing = false;
                    } else {
                        if self.time_preset != TimePreset::Replay || self.timeline_progress >= 0.99 {
                            self.timeline_progress = 0.0;
                        }
                        self.time_preset = TimePreset::Replay;
                        self.timeline_playing = true;
                        response.scene_changed = true;
                        response.base_edges_changed = true;
                    }
                }
                let slider = studio_slider(ui, "timeline-replay", &mut progress, 0.0..=1.0, false, false, true, palette);
                if slider.changed() {
                    self.timeline_progress = progress;
                    self.time_preset = if progress >= 0.999 { TimePreset::All } else { TimePreset::Replay };
                    self.timeline_playing = false;
                    response.scene_changed = true;
                    response.base_edges_changed = true;
                }
            });

            let (today_lo, today_hi) = renderer::today_local_window(input.graph.local_utc_offset_secs);
            let today_count = input
                .graph
                .nodes
                .iter()
                .filter(|n| n.create_time >= today_lo && n.create_time < today_hi)
                .count();
            let today_label = if today_count > 0 {
                format!("Highlight today ({today_count})")
            } else {
                "Highlight today".to_owned()
            };
            ui.add_space(4.0);
            studio_toggle(ui, &today_label, &mut input.settings.highlight_today, palette)
                .on_hover_text("Make conversations created on the current day glow brighter (D)");
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);
        let sync_busy = input.sync_status.refreshing || input.import_status.is_some();
        ui.horizontal(|ui| {
            let sync_label = if input.sync_status.refreshing { "Refreshing…" } else { "Refresh chats" };
            let sync_accent = if input.sync_status.extension_connected {
                Some(palette.teal)
            } else {
                None
            };
            let tip = if input.sync_status.extension_connected {
                "Pull new & edited chats from your open ChatGPT tab now"
            } else {
                "Request new & edited chats from the browser extension (requires an open chatgpt.com tab)"
            };
            if ui
                .add_enabled_ui(!sync_busy, |ui| {
                    bordered_action_btn(ui, sync_label, sync_accent, palette).on_hover_text(tip)
                })
                .inner
                .clicked()
            {
                response.command = Some(Command::RefreshBrowserSync);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let mode_tag = if !input.settings.browser_sync_enabled {
                    "SYNC OFF"
                } else if input.settings.browser_sync_auto_capture {
                    "AUTO"
                } else {
                    "MANUAL"
                };
                let mode_col = if input.sync_status.extension_connected {
                    palette.teal
                } else {
                    palette.ink_faint
                };
                ui.label(RichText::new(mode_tag).font(FontId::monospace(9.4)).color(mode_col));
            });
        });
        ui.add_space(3.0);
        ui.label(
            RichText::new("Drop conversations.json or export folder to update.")
                .color(palette.ink_faint)
                .small(),
        );
        if let (Some(shortcut), true) = (input.wallpaper_shortcut, input.live) {
            ui.label(
                RichText::new(format!("{shortcut} panel · right-click desktop menu"))
                    .font(FontId::monospace(9.8))
                    .color(palette.ink_faint),
            );
        } else if let (Some(shortcut), false) = (input.wallpaper_shortcut, input.live) {
            ui.label(
                RichText::new(format!("{shortcut} or close returns to wallpaper"))
                    .font(FontId::monospace(9.8))
                    .color(palette.ink_faint),
            );
        }
    }

    fn clusters_tab(&mut self, ui: &mut egui::Ui, input: &mut Input, max_panel_h: f32, response: &mut Response) {
        let palette = input.palette;
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("{} TOPICS", input.graph.clusters.len()))
                    .font(FontId::monospace(10.0))
                    .color(palette.amber),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if optical_pill_btn(ui, "Jelly pools", Some(palette.teal), input.settings.cluster_jelly, palette)
                    .on_hover_text("Wrap groups connected by current Map Links in translucent metaball pools (J)")
                    .clicked()
                {
                    input.settings.cluster_jelly = !input.settings.cluster_jelly;
                    response.scene_changed = true;
                }
                if self.active_cluster.is_some()
                    && ui
                        .add(Button::new(RichText::new("Show all").font(FontId::monospace(10.0)).color(palette.teal)).frame(false))
                        .clicked()
                {
                    self.active_cluster = None;
                    response.scene_changed = true;
                    response.base_edges_changed = true;
                }
            });
        });
        let max_concepts = input.graph.hierarchy.max_concepts();
        if max_concepts > 1
            && (input.settings.merge_scope == MergeScope::PoolsAndTopics
                || (input.settings.cluster_jelly && input.settings.jelly_filter_mode != JellyFilterMode::ActiveLinks))
        {
            ui.add_space(4.0);
            concept_merge_slider(ui, "MERGE CONCEPTS", input.settings, max_concepts, palette);
        }
        ui.add_space(3.0);

        ScrollArea::vertical()
            .id_salt("topics-list")
            .max_height((max_panel_h - 230.0).max(160.0))
            .auto_shrink([false, true])
            .show(ui, |ui| {
                if input.graph.clusters.is_empty() {
                    ui.add_space(4.0);
                    ui.label(RichText::new("No topic clusters detected.").color(palette.ink_faint).small());
                    return;
                }
                for cluster in &input.graph.clusters {
                    let active = self.active_cluster == Some(cluster.id);
                    let rgb = input.cluster_colors.get(cluster.id).copied().unwrap_or(palette.teal_rgb);
                    let dot_color = if active { palette.amber } else { Color32::from_rgb(rgb[0], rgb[1], rgb[2]) };
                    let trailing = format!("{}", cluster.size);
                    let mut row = aligned_list_row(ui, &cluster.label, &trailing, Some(dot_color), active, false, palette);
                    if let Some(subs) = input.graph.cluster_subtopics.get(cluster.id)
                        && subs.len() > 1
                    {
                        row = row.on_hover_text(format!("Merges: {}", subs.join(" · ")));
                    }
                    if row.clicked() {
                        if active {
                            self.active_cluster = None;
                        } else {
                            self.active_cluster = Some(cluster.id);
                            response.command = Some(Command::FocusCluster(cluster.id));
                        }
                        response.scene_changed = true;
                        response.base_edges_changed = true;
                    }
                }
            });
    }

    /// Draws the selected conversation; returns `Some(new selection)` when it changes.
    #[allow(clippy::too_many_arguments)]
    fn conversation_card(
        &mut self,
        ctx: &egui::Context,
        graph: &Graph,
        conn: &Connection,
        i: usize,
        area: Rect,
        max_panel_h: f32,
        palette: Palette,
        date_format: DateFormat,
        cluster_colors: &[[u8; 3]],
        response: &mut Response,
    ) -> Option<Option<usize>> {
        if self.details.as_ref().is_none_or(|d| d.node != i) {
            self.details = Some(Details {
                node: i,
                messages: sqlite::messages(conn, &graph.nodes[i].id).map_err(|e| format!("{e:#}")),
                related: graph.neighbors(i, RELATED),
            });
            self.expanded_messages.clear();
        }
        let node = &graph.nodes[i];
        let mut change = None;
        let can_back = self.history_pos.is_some_and(|p| p > 0);
        let can_fwd = self.history_pos.is_some_and(|p| p + 1 < self.history.len());
        let mut nav_delta: Option<isize> = None;
        let msg_count = self.details.as_ref().and_then(|d| d.messages.as_ref().ok()).map(Vec::len);
        let cluster_badge = graph.node_cluster.get(i).and_then(|&cid| {
            let c = graph.clusters.get(cid)?;
            let col = cluster_colors.get(cid).copied().unwrap_or(palette.teal_rgb);
            Some((cid, c.label.clone(), Color32::from_rgb(col[0], col[1], col[2])))
        });

        let mut copied_action: Option<String> = None;
        let link_copied = self.is_copied("link");
        let copied_tag_snapshot = self.copied_tag.clone();

        let card_t = anim_bool(ctx, Id::new(("conv-card-slide", i)), true, 0.22);
        egui::Window::new("Conversation")
            .title_bar(false)
            .resizable(false)
            .pivot(Align2::RIGHT_TOP)
            .fixed_pos(Pos2::new(area.max.x - MARGIN + 22.0 * (1.0 - card_t), area.min.y + MARGIN))
            .min_width(CARD_WIDTH)
            .max_width(CARD_WIDTH)
            .default_height(max_panel_h)
            .max_height(max_panel_h)
            .frame(palette.card())
            .show(ctx, |ui| {
                ui.multiply_opacity(card_t.max(0.05));
                ui.set_width(CARD_WIDTH);

                // Optically aligned top bar: ← → nav | date & count | × close
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let back_col = if can_back { palette.ink } else { palette.ink_faint };
                    let fwd_col = if can_fwd { palette.ink } else { palette.ink_faint };
                    if ui
                        .add_enabled_ui(can_back, |ui| icon_glyph_btn(ui, "←", 22.0, back_col, palette))
                        .inner
                        .on_hover_text("Previous conversation")
                        .clicked()
                    {
                        nav_delta = Some(-1);
                    }
                    if ui
                        .add_enabled_ui(can_fwd, |ui| icon_glyph_btn(ui, "→", 22.0, fwd_col, palette))
                        .inner
                        .on_hover_text("Next conversation")
                        .clicked()
                    {
                        nav_delta = Some(1);
                    }
                    ui.add_space(4.0);
                    let created = super::format_date(node.create_time, date_format);
                    let updated = super::format_date(node.update_time, date_format);
                    let date_part = if updated != created && node.update_time > node.create_time {
                        format!("{created} · UPD {updated}")
                    } else {
                        created
                    };
                    let meta = match msg_count {
                        Some(m) => format!("{date_part} · {m} MSGS"),
                        None => date_part,
                    };
                    ui.label(RichText::new(meta).font(FontId::monospace(10.0)).color(palette.ink_faint));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icon_glyph_btn(ui, "×", 22.0, palette.ink_muted, palette)
                            .on_hover_text("Close (Esc)")
                            .clicked()
                        {
                            change = Some(None);
                        }
                    });
                });

                ui.add_space(3.0);
                ui.label(
                    RichText::new(title_of(&node.title))
                        .font(FontId::new(17.0, theme::semibold()))
                        .color(palette.ink),
                );

                ui.add_space(5.0);
                // Uniform-height action row
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                    let url = format!("https://chatgpt.com/c/{}", node.id);
                    if external_link_action_btn(ui, "Open in ChatGPT", Some(palette.amber), palette).clicked() {
                        ctx.open_url(OpenUrl::new_tab(url.clone()));
                    }
                    let copy_label = if link_copied { "Copied" } else { "Copy link" };
                    let copy_accent = link_copied.then_some(palette.teal);
                    if bordered_action_btn(ui, copy_label, copy_accent, palette).clicked() {
                        ctx.copy_text(url);
                        copied_action = Some("link".to_owned());
                    }
                    if let Some((cid, label, color)) = &cluster_badge {
                        let is_active = self.active_cluster == Some(*cid);
                        let tip = if is_active { "Clear topic filter" } else { "Isolate this topic cluster" };
                        if optical_pill_btn(ui, label, Some(*color), is_active, palette)
                            .on_hover_text(tip)
                            .clicked()
                        {
                            if is_active {
                                self.active_cluster = None;
                            } else {
                                self.active_cluster = Some(*cid);
                                response.command = Some(Command::FocusCluster(*cid));
                            }
                            response.scene_changed = true;
                            response.base_edges_changed = true;
                        }
                    }
                });

                let details = self.details.as_ref().unwrap();
                if !details.related.is_empty() {
                    ui.add_space(7.0);
                    let toggle_label = if self.neighbors_open { "Hide" } else { "Show" };
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("NEAREST NEIGHBORS ({})", details.related.len()))
                                .font(FontId::monospace(9.8))
                                .color(palette.amber),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add(
                                    Button::new(
                                        RichText::new(toggle_label).font(FontId::monospace(9.8)).color(palette.ink_faint),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                self.neighbors_open = !self.neighbors_open;
                            }
                        });
                    });
                    if self.neighbors_open {
                        ui.add_space(2.0);
                        for &(j, similarity) in &details.related {
                            let dot_col = cluster_dot_color(graph, cluster_colors, j);
                            let trailing = format!("{:.0}%", similarity * 100.0);
                            if aligned_list_row(ui, title_of(&graph.nodes[j].title), &trailing, dot_col, false, true, palette)
                                .clicked()
                            {
                                change = Some(Some(j));
                            }
                        }
                    }
                }

                ui.add_space(7.0);
                section_header(ui, "TRANSCRIPT", "", palette);
                ui.add_space(3.0);

                match &details.messages {
                    Ok(messages) => {
                        let expanded = &mut self.expanded_messages;
                        let is_tag_copied = |key: &str| {
                            copied_tag_snapshot
                                .as_ref()
                                .is_some_and(|(k, at)| k == key && at.elapsed() < Duration::from_millis(1600))
                        };
                        ScrollArea::vertical().id_salt("messages").auto_shrink([false, false]).show(ui, |ui| {
                            for (idx, message) in messages.iter().enumerate() {
                                let is_user = message.role == "user";
                                let bg = if is_user { palette.user_bubble } else { palette.assistant_bubble };
                                Frame::new()
                                    .fill(bg)
                                    .stroke(Stroke::NONE)
                                    .corner_radius(10)
                                    .inner_margin(Margin::symmetric(11, 8))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            let who = if is_user { "YOU" } else { "CHATGPT" };
                                            let who_col = if is_user { palette.teal } else { palette.ink_faint };
                                            ui.label(RichText::new(who).font(FontId::monospace(9.8)).color(who_col));
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                let msg_key = format!("msg-{idx}");
                                                let msg_copied = is_tag_copied(&msg_key);
                                                let label = if msg_copied { "Copied" } else { "Copy" };
                                                let col = if msg_copied { palette.teal } else { palette.ink_faint };
                                                if ui
                                                    .add(
                                                        Button::new(RichText::new(label).font(FontId::monospace(9.8)).color(col))
                                                            .frame(false),
                                                    )
                                                    .clicked()
                                                {
                                                    ctx.copy_text(message.text.clone());
                                                    copied_action = Some(msg_key);
                                                }
                                            });
                                        });
                                        ui.add_space(2.0);
                                        let is_long = message.text.chars().count() > PREVIEW_CHARS;
                                        let is_expanded = expanded.contains(&idx);
                                        let shown = if is_long && !is_expanded {
                                            preview(&message.text)
                                        } else {
                                            message.text.clone()
                                        };
                                        if let Some(code_key) =
                                            render_message_body(ui, ctx, idx, &shown, palette, &is_tag_copied)
                                        {
                                            copied_action = Some(code_key);
                                        }
                                        if is_long {
                                            ui.add_space(2.0);
                                            let toggle_label = if is_expanded { "Show less" } else { "Show full message" };
                                            if ui
                                                .add(
                                                    Button::new(
                                                        RichText::new(toggle_label)
                                                            .font(FontId::monospace(10.0))
                                                            .color(palette.amber),
                                                    )
                                                    .frame(false),
                                                )
                                                .clicked()
                                            {
                                                if is_expanded {
                                                    expanded.remove(&idx);
                                                } else {
                                                    expanded.insert(idx);
                                                }
                                            }
                                        }
                                    });
                                ui.add_space(5.0);
                            }
                        });
                    }
                    Err(error) => {
                        ui.colored_label(Color32::from_rgb(220, 100, 95), format!("Could not load messages: {error}"));
                    }
                }
            });

        if let Some(key) = copied_action {
            self.mark_copied(key);
        }

        if let Some(delta) = nav_delta
            && let Some(pos) = self.history_pos
        {
            let next_pos = (pos as isize + delta).clamp(0, self.history.len().saturating_sub(1) as isize) as usize;
            if next_pos != pos {
                self.history_pos = Some(next_pos);
                let target = self.history[next_pos];
                self.selected = Some(target);
                self.expanded_messages.clear();
                response.focus = Some(target);
                response.scene_changed = true;
            }
        }
        change
    }
}

// ---------- Optically Aligned Custom Widgets ----------

fn title_of(title: &str) -> &str {
    if title.is_empty() { "Untitled conversation" } else { title }
}

/// Renders the brand header on a single baseline-locked row; returns true if collapse was clicked.
fn brand_header_row(ui: &mut egui::Ui, count: usize, palette: Palette, collapse_tip: &str) -> bool {
    let w = ui.available_width();
    let h = 26.0;
    let (row_rect, _) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
    let cy = row_rect.center().y;
    let p = ui.painter();

    // Constellation emblem on the left.
    let mark_rect = Rect::from_center_size(Pos2::new(row_rect.left() + 9.0, cy), Vec2::splat(17.0));
    paint_brand_mark(p, mark_rect, palette);

    // Baseline-locked "Chat Brain" using a single LayoutJob.
    let mut job = egui::text::LayoutJob::default();
    job.append(
        "Chat ",
        0.0,
        egui::TextFormat { font_id: FontId::new(17.5, theme::semibold()), color: palette.ink, ..Default::default() },
    );
    job.append(
        "Brain",
        0.0,
        egui::TextFormat {
            font_id: FontId::new(18.5, theme::serif_italic()),
            color: palette.amber,
            ..Default::default()
        },
    );
    let title_galley = p.layout_job(job);
    p.galley(Pos2::new(mark_rect.right() + 7.0, cy - title_galley.size().y * 0.5 - 0.5), title_galley, palette.ink);

    // Collapse button on far right with crisp vector chevron and smooth hover fade.
    let btn_rect = Rect::from_center_size(Pos2::new(row_rect.right() - 12.0, cy), Vec2::splat(24.0));
    let btn_id = ui.id().with("collapse-panel");
    let btn_resp = ui.interact(btn_rect, btn_id, Sense::click()).on_hover_text(collapse_tip);
    let hov_t = anim_bool(ui.ctx(), btn_id.with("hov"), btn_resp.hovered(), 0.14);
    if hov_t > 0.01 {
        p.rect_filled(btn_rect, 7.0, lerp_color(Color32::TRANSPARENT, palette.hovered, hov_t));
    }
    let chev_col = lerp_color(palette.ink_muted, palette.ink, hov_t);
    let cc = btn_rect.center();
    let stroke = Stroke::new(1.5, chev_col);
    p.line_segment([Pos2::new(cc.x + 2.2, cc.y - 4.2), Pos2::new(cc.x - 2.3, cc.y)], stroke);
    p.line_segment([Pos2::new(cc.x - 2.3, cc.y), Pos2::new(cc.x + 2.2, cc.y + 4.2)], stroke);

    // Subtle monospace count pill optically centered to the left of the collapse button.
    let count_galley = p.layout_no_wrap(format!("{count}"), FontId::monospace(10.0), palette.ink_muted);
    let pill_w = count_galley.size().x + 12.0;
    let pill_rect = Rect::from_center_size(Pos2::new(btn_rect.left() - 6.0 - pill_w * 0.5, cy), Vec2::new(pill_w, 19.0));
    p.rect(pill_rect, 9.5, palette.subtle, Stroke::new(1.0, palette.line), egui::StrokeKind::Inside);
    p.galley(pill_rect.center() - count_galley.size() * 0.5, count_galley, palette.ink_muted);

    btn_resp.clicked()
}

/// Bespoke search bar with vector magnifying glass, animated focus ring + soft glow,
/// `/` keycap hint badge when idle, and crisp circular clear button when active.
fn studio_search_bar(ui: &mut egui::Ui, search: &mut String, request_focus: bool, palette: Palette) -> bool {
    let w = ui.available_width();
    let h = 32.0;
    let bar_id = ui.id().with("studio-search-bar");
    let edit_id = ui.id().with("studio-search-input");
    let is_focused = ui.ctx().memory(|m| m.has_focus(edit_id));
    let has_text = !search.is_empty();

    let (outer_rect, bar_resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
    let focus_t = anim_bool(ui.ctx(), bar_id.with("focus"), is_focused, 0.16);
    let hover_t = anim_bool(ui.ctx(), bar_id.with("hover"), bar_resp.hovered(), 0.14);

    let p = ui.painter();
    // Subtle outer focus glow ring
    if focus_t > 0.01 {
        let glow_alpha = (focus_t * if palette.is_light { 38.0 } else { 44.0 }) as u8;
        let glow_col = Color32::from_rgba_unmultiplied(palette.teal.r(), palette.teal.g(), palette.teal.b(), glow_alpha);
        p.rect_stroke(outer_rect.expand(1.5), 11.5, Stroke::new(2.0, glow_col), egui::StrokeKind::Outside);
    }

    let bg = lerp_color(palette.extreme_bg, palette.surface_elevated, focus_t * 0.35);
    let base_border = lerp_color(palette.line, palette.line_strong, hover_t);
    let border_col = lerp_color(base_border, palette.teal, focus_t);
    p.rect(outer_rect, 10.0, bg, Stroke::new(1.0 + 0.25 * focus_t, border_col), egui::StrokeKind::Inside);

    // Crisp vector magnifying glass icon on the left
    let cy = outer_rect.center().y;
    let icon_col = lerp_color(lerp_color(palette.ink_faint, palette.ink_muted, hover_t), palette.teal, focus_t);
    let lens_c = Pos2::new(outer_rect.left() + 14.5, cy - 0.8);
    p.circle_stroke(lens_c, 4.3, Stroke::new(1.35, icon_col));
    p.line_segment(
        [Pos2::new(lens_c.x + 3.1, lens_c.y + 3.1), Pos2::new(lens_c.x + 5.8, lens_c.y + 5.8)],
        Stroke::new(1.5, icon_col),
    );

    // Right accessory slot: clear button when active, subtle `/` keycap hint when empty & unfocused
    let right_reserve = 26.0;
    let mut cleared = false;
    if has_text {
        let clr_rect = Rect::from_center_size(Pos2::new(outer_rect.right() - 15.0, cy), Vec2::splat(20.0));
        let clr_id = bar_id.with("clear");
        let clr_resp = ui.interact(clr_rect, clr_id, Sense::click()).on_hover_text("Clear search");
        let clr_hov = anim_bool(ui.ctx(), clr_id.with("hov"), clr_resp.hovered(), 0.14);
        let pill_bg = lerp_color(palette.subtle, palette.hovered, clr_hov);
        p.circle_filled(clr_rect.center(), 8.0, pill_bg);
        let x_col = lerp_color(palette.ink_muted, palette.ink, clr_hov);
        let c = clr_rect.center();
        let x_st = Stroke::new(1.35, x_col);
        p.line_segment([Pos2::new(c.x - 2.8, c.y - 2.8), Pos2::new(c.x + 2.8, c.y + 2.8)], x_st);
        p.line_segment([Pos2::new(c.x + 2.8, c.y - 2.8), Pos2::new(c.x - 2.8, c.y + 2.8)], x_st);
        if clr_resp.clicked() {
            search.clear();
            cleared = true;
        }
    } else if focus_t < 0.95 {
        let key_alpha = 1.0 - focus_t;
        let key_rect = Rect::from_center_size(Pos2::new(outer_rect.right() - 15.0, cy), Vec2::new(18.0, 18.0));
        let bg_k = lerp_color(Color32::TRANSPARENT, palette.subtle, key_alpha);
        let st_k = lerp_color(Color32::TRANSPARENT, palette.line, key_alpha);
        let fg_k = lerp_color(Color32::TRANSPARENT, palette.ink_faint, key_alpha);
        p.rect(key_rect, 5.0, bg_k, Stroke::new(1.0, st_k), egui::StrokeKind::Inside);
        let g = p.layout_no_wrap("/".to_owned(), FontId::monospace(9.8), fg_k);
        p.galley(key_rect.center() - g.size() * 0.5, g, fg_k);
    }

    // Optically centered single-line TextEdit inside the middle slot
    let text_rect = Rect::from_min_max(
        Pos2::new(outer_rect.left() + 28.0, outer_rect.top() + 5.5),
        Pos2::new(outer_rect.right() - right_reserve, outer_rect.bottom() - 4.5),
    );
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(text_rect).layout(Layout::left_to_right(Align::Center)));
    let edit = child.add(
        TextEdit::singleline(search)
            .id(edit_id)
            .frame(Frame::NONE)
            .font(FontId::proportional(12.5))
            .hint_text(RichText::new("Search conversations…").color(palette.ink_faint))
            .desired_width(text_rect.width()),
    );
    if request_focus {
        edit.request_focus();
    }
    edit.changed() || cleared
}

/// Collapsed brand pill in the top-left corner, optically centered with smooth hover transition.
fn collapsed_launcher_pill(ui: &mut egui::Ui, count: &str, palette: Palette) -> egui::Response {
    let title_g = ui.painter().layout_no_wrap("Chat Brain".to_owned(), FontId::new(12.5, theme::semibold()), palette.ink);
    let count_g = ui.painter().layout_no_wrap(count.to_owned(), FontId::monospace(10.0), palette.ink_faint);
    let w = 12.0 + 16.0 + 7.0 + title_g.size().x + 8.0 + count_g.size().x + 12.0;
    let h = 34.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    let hov_t = anim_bool(ui.ctx(), resp.id.with("hov"), resp.hovered(), 0.14);
    let p = ui.painter();
    let fill = lerp_color(palette.surface_elevated, palette.hovered, hov_t);
    p.rect_filled(rect, h * 0.5, fill);
    let cy = rect.center().y;
    let mark_rect = Rect::from_center_size(Pos2::new(rect.left() + 18.0, cy), Vec2::splat(15.0));
    paint_brand_mark(p, mark_rect, palette);
    let tx = mark_rect.right() + 7.0;
    p.galley(Pos2::new(tx, cy - title_g.size().y * 0.5 - 0.5), title_g.clone(), palette.ink);
    p.galley(Pos2::new(tx + title_g.size().x + 8.0, cy - count_g.size().y * 0.5), count_g, palette.ink_faint);
    resp
}

fn paint_brand_mark(p: &egui::Painter, rect: Rect, palette: Palette) {
    let s = rect.width();
    let a = Pos2::new(rect.left() + s * 0.18, rect.bottom() - s * 0.20);
    let b = Pos2::new(rect.center().x, rect.top() + s * 0.16);
    let c = Pos2::new(rect.right() - s * 0.18, rect.bottom() - s * 0.24);
    let edge_col = Color32::from_rgba_unmultiplied(palette.ink.r(), palette.ink.g(), palette.ink.b(), 105);
    p.line_segment([a, b], Stroke::new(1.0, edge_col));
    p.line_segment([b, c], Stroke::new(1.0, edge_col));
    p.line_segment(
        [a, c],
        Stroke::new(0.85, Color32::from_rgba_unmultiplied(palette.ink.r(), palette.ink.g(), palette.ink.b(), 60)),
    );
    let r = (s * 0.13).max(1.8);
    p.circle_filled(a, r, palette.teal);
    p.circle_filled(b, r * 1.12, palette.amber);
    p.circle_filled(c, r, palette.teal);
}

/// Custom-painted pill button centered by optical weight with smooth hover/active easing.
fn optical_pill_btn(
    ui: &mut egui::Ui,
    label: &str,
    dot: Option<Color32>,
    active: bool,
    palette: Palette,
) -> egui::Response {
    let font = FontId::new(11.8, if active { theme::semibold() } else { FontFamily::Proportional });
    let measure = ui.painter().layout_no_wrap(label.to_owned(), font.clone(), palette.ink);
    // Slightly more right padding than left when a dot leads, so the group balances optically.
    let (pad_l, pad_r, dot_span) = if dot.is_some() { (9.0, 11.0, 10.5) } else { (10.0, 10.0, 0.0) };
    let w = (pad_l + dot_span + measure.size().x + pad_r).max(26.0);
    let h = 26.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    let act_t = anim_bool(ui.ctx(), resp.id.with("act"), active, 0.16);
    let hov_t = anim_bool(ui.ctx(), resp.id.with("hov"), resp.hovered(), 0.13);

    let p = ui.painter();
    let idle_fill = lerp_color(Color32::TRANSPARENT, palette.hovered, hov_t);
    let fill = lerp_color(idle_fill, palette.subtle, act_t);
    let border = lerp_color(Color32::TRANSPARENT, palette.line_strong, act_t);
    if fill != Color32::TRANSPARENT || border != Color32::TRANSPARENT {
        p.rect(rect, h * 0.5, fill, Stroke::new(1.0, border), egui::StrokeKind::Inside);
    }

    let text_col = lerp_color(lerp_color(palette.ink_muted, palette.ink, hov_t * 0.65), palette.ink, act_t);
    let galley = p.layout_no_wrap(label.to_owned(), font, text_col);
    let cy = rect.center().y;
    let text_x = if let Some(dcol) = dot {
        let dot_alpha = (95.0 + 160.0 * act_t.max(hov_t * 0.4)) as u8;
        let col = Color32::from_rgba_unmultiplied(dcol.r(), dcol.g(), dcol.b(), dot_alpha);
        p.circle_filled(Pos2::new(rect.left() + pad_l + 2.5, cy), 2.4 + 0.35 * act_t, col);
        rect.left() + pad_l + dot_span
    } else {
        rect.center().x - galley.size().x * 0.5
    };
    p.galley(Pos2::new(text_x, cy - galley.size().y * 0.5 - 0.4), galley, text_col);
    resp
}

/// Equal-width segmented control with a smoothly sliding active pill indicator.
fn segmented_bar(
    ui: &mut egui::Ui,
    salt: &str,
    labels: &[&str],
    active: Option<usize>,
    palette: Palette,
) -> Option<usize> {
    let w = ui.available_width();
    let h = 28.0;
    let (outer, _) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
    let p = ui.painter();
    p.rect(outer, 9.0, palette.extreme_bg, Stroke::new(1.0, palette.line), egui::StrokeKind::Inside);

    let inner = outer.shrink(3.0);
    let seg_w = inner.width() / labels.len() as f32;
    let bar_id = ui.id().with(("seg-bar", salt));

    // Smoothly slide active indicator across segments and fade cleanly when none is active (e.g. Replay).
    let active_vis = anim_bool(ui.ctx(), bar_id.with("vis"), active.is_some(), 0.16);
    if let Some(idx) = active {
        let slide_idx = ui.ctx().animate_value_with_time(bar_id.with("slide"), idx as f32, ctx_anim(ui.ctx(), 0.18));
        let pill = Rect::from_min_size(
            Pos2::new(inner.left() + slide_idx * seg_w, inner.top()),
            Vec2::new(seg_w, inner.height()),
        );
        let fill = lerp_color(Color32::TRANSPARENT, palette.subtle, active_vis);
        let stroke = lerp_color(Color32::TRANSPARENT, palette.line_strong, active_vis);
        p.rect(pill, 6.5, fill, Stroke::new(1.0, stroke), egui::StrokeKind::Inside);
    }

    let mut clicked = None;
    for (idx, &label) in labels.iter().enumerate() {
        let seg = Rect::from_min_size(Pos2::new(inner.left() + idx as f32 * seg_w, inner.top()), Vec2::new(seg_w, inner.height()));
        let seg_id = bar_id.with(idx);
        let resp = ui.interact(seg, seg_id, Sense::click());
        let is_active = active == Some(idx);
        let hov_t = anim_bool(ui.ctx(), seg_id.with("hov"), resp.hovered() && !is_active, 0.13);
        if hov_t > 0.01 {
            p.rect_filled(seg, 6.5, lerp_color(Color32::TRANSPARENT, palette.hovered, hov_t));
        }
        let act_t = anim_bool(ui.ctx(), seg_id.with("act"), is_active, 0.16);
        let font = FontId::new(12.0, if is_active { theme::semibold() } else { FontFamily::Proportional });
        let col = lerp_color(lerp_color(palette.ink_muted, palette.ink, hov_t * 0.55), palette.ink, act_t);
        let galley = p.layout_no_wrap(label.to_owned(), font, col);
        p.galley(seg.center() - galley.size() * 0.5 - Vec2::new(0.0, 0.3), galley, col);
        if resp.clicked() {
            clicked = Some(idx);
        }
    }
    clicked
}

/// Pixel-perfect full-width list row with smooth hover & selection color transitions.
fn aligned_list_row(
    ui: &mut egui::Ui,
    title: &str,
    trailing: &str,
    dot: Option<Color32>,
    selected: bool,
    accent_trailing: bool,
    palette: Palette,
) -> egui::Response {
    let w = ui.available_width();
    let h = 25.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    let sel_t = anim_bool(ui.ctx(), resp.id.with("sel"), selected, 0.16);
    let hov_t = anim_bool(ui.ctx(), resp.id.with("hov"), resp.hovered(), 0.12);
    let p = ui.painter();

    let bg = lerp_color(lerp_color(Color32::TRANSPARENT, palette.hovered, hov_t), palette.subtle, sel_t);
    let border = lerp_color(Color32::TRANSPARENT, palette.line_strong, sel_t);
    if bg != Color32::TRANSPARENT || border != Color32::TRANSPARENT {
        p.rect(rect, 7.0, bg, Stroke::new(1.0, border), egui::StrokeKind::Inside);
    }

    let cy = rect.center().y;
    let mut left_x = rect.left() + 8.0;
    if let Some(dcol) = dot {
        p.circle_filled(Pos2::new(left_x + 2.5, cy), 2.8 + 0.4 * sel_t.max(hov_t * 0.5), dcol);
        left_x += 12.0;
    }

    let trailing_col = if accent_trailing { palette.teal } else { palette.ink_faint };
    let trailing_g = p.layout_no_wrap(trailing.to_owned(), FontId::monospace(10.0), trailing_col);
    let trailing_x = rect.right() - 8.0 - trailing_g.size().x;
    p.galley(Pos2::new(trailing_x, cy - trailing_g.size().y * 0.5), trailing_g, trailing_col);

    let max_title_w = (trailing_x - left_x - 8.0).max(20.0);
    let title_col = lerp_color(palette.ink_muted, palette.ink, sel_t.max(hov_t));
    let title_font = FontId::new(12.2, if selected { theme::semibold() } else { FontFamily::Proportional });
    let clipped = ellipsize(p, title, &title_font, max_title_w);
    let title_g = p.layout_no_wrap(clipped, title_font, title_col);
    p.galley(Pos2::new(left_x, cy - title_g.size().y * 0.5 - 0.3), title_g, title_col);

    resp
}

/// Dual-layer telemetry row: label + monospace readout over a slim progress bar showing total
/// system utilization (muted fill) with this app's exact share highlighted in `accent`.
fn telemetry_bar_row(
    ui: &mut egui::Ui,
    label: &str,
    readout: &str,
    total_frac: f32,
    app_frac: f32,
    accent: Color32,
    palette: Palette,
) -> egui::Response {
    let w = ui.available_width();
    let h = 25.5;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
    let hov_t = anim_bool(ui.ctx(), resp.id.with("hov"), resp.hovered(), 0.12);
    let p = ui.painter();

    if hov_t > 0.01 {
        p.rect_filled(
            rect.expand2(Vec2::new(4.0, 0.5)),
            5.5,
            lerp_color(Color32::TRANSPARENT, palette.subtle, hov_t),
        );
    }

    let text_y = rect.top() + 1.0;
    let label_col = lerp_color(palette.ink_muted, palette.ink, hov_t * 0.85);
    let label_g = p.layout_no_wrap(label.to_owned(), FontId::proportional(11.2), label_col);
    p.galley(Pos2::new(rect.left(), text_y), label_g, label_col);

    let val_col = lerp_color(palette.ink, accent, hov_t * 0.25);
    let val_g = p.layout_no_wrap(readout.to_owned(), FontId::monospace(9.8), val_col);
    p.galley(Pos2::new(rect.right() - val_g.size().x, text_y + 0.8), val_g, val_col);

    // Slim 3.5px capsule rail at bottom of row.
    let bar_h = 3.5;
    let bar_rect = Rect::from_min_max(
        Pos2::new(rect.left(), rect.bottom() - bar_h - 1.5),
        Pos2::new(rect.right(), rect.bottom() - 1.5),
    );
    p.rect_filled(bar_rect, bar_h * 0.5, palette.extreme_bg);

    let total_clamped = total_frac.clamp(0.0, 1.0);
    if total_clamped > 0.002 {
        let total_w = (bar_rect.width() * total_clamped).max(bar_h);
        let sys_col = Color32::from_rgba_unmultiplied(
            palette.ink_muted.r(),
            palette.ink_muted.g(),
            palette.ink_muted.b(),
            if palette.is_light { 110 } else { 92 },
        );
        p.rect_filled(
            Rect::from_min_size(bar_rect.min, Vec2::new(total_w, bar_h)),
            bar_h * 0.5,
            sys_col,
        );
    }
    let app_clamped = app_frac.clamp(0.0, 1.0);
    if app_clamped > 0.0001 {
        let app_w = (bar_rect.width() * app_clamped).max(bar_h * 1.15);
        p.rect_filled(
            Rect::from_min_size(bar_rect.min, Vec2::new(app_w, bar_h)),
            bar_h * 0.5,
            accent,
        );
    }

    resp
}

/// Compact, optically aligned key-value row for the semi-transparent bottom-right Insights HUD.
fn insight_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &str,
    accent: Option<Color32>,
    clickable: bool,
    palette: Palette,
) -> egui::Response {
    let w = ui.available_width();
    let h = 19.5;
    let sense = if clickable { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), sense);
    let hov_t = anim_bool(ui.ctx(), resp.id.with("hov"), resp.hovered(), 0.12);
    let p = ui.painter();

    if hov_t > 0.01 {
        let hover_fill = if clickable { palette.hovered } else { palette.subtle };
        p.rect_filled(
            rect.expand2(Vec2::new(4.0, 0.0)),
            5.5,
            lerp_color(Color32::TRANSPARENT, hover_fill, hov_t),
        );
    }

    let cy = rect.center().y;
    let label_col = lerp_color(palette.ink_muted, palette.ink, hov_t * 0.85);
    let label_g = p.layout_no_wrap(label.to_owned(), FontId::proportional(11.4), label_col);
    p.galley(Pos2::new(rect.left(), cy - label_g.size().y * 0.5 - 0.3), label_g, label_col);

    let val_base = accent.unwrap_or(palette.ink);
    let val_col = if accent.is_some() {
        val_base
    } else {
        lerp_color(palette.ink, palette.teal, hov_t * 0.25)
    };
    let val_g = p.layout_no_wrap(value.to_owned(), FontId::monospace(10.3), val_col);
    let arrow_space = if clickable { 11.0 } else { 0.0 };
    let val_x = rect.right() - arrow_space - val_g.size().x;
    p.galley(Pos2::new(val_x, cy - val_g.size().y * 0.5), val_g, val_col);

    if clickable {
        let ax = rect.right() - 7.5;
        let nudge = hov_t * 1.1;
        let a0 = Pos2::new(ax, cy + 2.6);
        let a1 = Pos2::new(ax + 5.2 + nudge, cy - 2.6 - nudge);
        let arrow_col = lerp_color(palette.ink_faint, val_base, 0.45 + 0.55 * hov_t);
        let st = Stroke::new(1.2, arrow_col);
        p.line_segment([a0, a1], st);
        p.line_segment([Pos2::new(a1.x - 3.2, a1.y), a1], st);
        p.line_segment([a1, Pos2::new(a1.x, a1.y + 3.2)], st);
    }

    resp
}

/// Compact toggle row tailored for the Insights widget settings screen (matches `insight_row` density).
fn insight_toggle_row(ui: &mut egui::Ui, label: &str, on: &mut bool, palette: Palette) -> egui::Response {
    let w = ui.available_width();
    let h = 20.5;
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let id = ui.id().with(("insight-toggle", label));
    let on_t = anim_bool(ui.ctx(), id.with("on"), *on, 0.16);
    let hov_t = anim_bool(ui.ctx(), id.with("hov"), resp.hovered(), 0.12);

    let p = ui.painter();
    if hov_t > 0.01 {
        p.rect_filled(
            rect.expand2(Vec2::new(4.0, 0.0)),
            5.5,
            lerp_color(Color32::TRANSPARENT, palette.subtle, hov_t),
        );
    }

    let cy = rect.center().y;
    let label_col = lerp_color(palette.ink_faint, palette.ink, (0.35 + 0.65 * on_t).max(hov_t * 0.85));
    let label_g = p.layout_no_wrap(label.to_owned(), FontId::proportional(11.3), label_col);
    p.galley(Pos2::new(rect.left(), cy - label_g.size().y * 0.5 - 0.3), label_g, label_col);

    // Compact 25×13.5 pill switch aligned flush right.
    let sw_w = 25.0;
    let sw_h = 13.5;
    let sw_rect = Rect::from_center_size(Pos2::new(rect.right() - sw_w * 0.5, cy), Vec2::new(sw_w, sw_h));
    let track_off = lerp_color(palette.extreme_bg, palette.hovered, hov_t * 0.4);
    let track_fill = lerp_color(track_off, palette.teal, on_t);
    let track_border = lerp_color(lerp_color(palette.line, palette.line_strong, hov_t), palette.teal, on_t);
    p.rect(sw_rect, sw_h * 0.5, track_fill, Stroke::new(0.9, track_border), egui::StrokeKind::Inside);

    let thumb_r = 4.6;
    let x_off = sw_rect.left() + sw_h * 0.5;
    let x_on = sw_rect.right() - sw_h * 0.5;
    let thumb_x = x_off + (x_on - x_off) * on_t;
    let thumb_col = lerp_color(palette.ink_muted, Color32::WHITE, on_t);
    p.circle_filled(Pos2::new(thumb_x, cy), thumb_r, thumb_col);
    resp
}

fn ellipsize(p: &egui::Painter, text: &str, font: &FontId, max_w: f32) -> String {
    if p.layout_no_wrap(text.to_owned(), font.clone(), Color32::WHITE).size().x <= max_w {
        return text.to_owned();
    }
    let chars: Vec<char> = text.chars().collect();
    let (mut lo, mut hi) = (0usize, chars.len());
    let mut best = "…".to_owned();
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let candidate = format!("{}…", chars[..mid].iter().collect::<String>().trim_end());
        if p.layout_no_wrap(candidate.clone(), font.clone(), Color32::WHITE).size().x <= max_w {
            best = candidate;
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    best
}

fn filter_chip(ui: &mut egui::Ui, label: &str, accent: Color32, palette: Palette) -> egui::Response {
    let text = format!("{label}  ×");
    let galley = ui.painter().layout_no_wrap(text, FontId::monospace(10.0), accent);
    let w = galley.size().x + 16.0;
    let h = 21.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    let hov_t = anim_bool(ui.ctx(), resp.id.with("hov"), resp.hovered(), 0.14);
    let border = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), (110.0 + 90.0 * hov_t) as u8);
    let fill = lerp_color(palette.subtle, palette.hovered, hov_t);
    ui.painter().rect(rect, h * 0.5, fill, Stroke::new(1.0, border), egui::StrokeKind::Inside);
    ui.painter().galley(rect.center() - galley.size() * 0.5, galley, accent);
    resp
}

fn bordered_action_btn(ui: &mut egui::Ui, label: &str, accent_border: Option<Color32>, palette: Palette) -> egui::Response {
    let font = FontId::new(12.0, if accent_border.is_some() { theme::semibold() } else { FontFamily::Proportional });
    let col = if accent_border.is_some() { palette.ink } else { palette.ink_muted };
    let galley = ui.painter().layout_no_wrap(label.to_owned(), font, col);
    let w = galley.size().x + 20.0;
    let h = 27.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    let hov_t = anim_bool(ui.ctx(), resp.id.with("hov"), resp.hovered(), 0.14);
    let base_fill = if accent_border.is_some() { palette.subtle } else { Color32::TRANSPARENT };
    let fill = lerp_color(base_fill, palette.hovered, hov_t);
    let stroke_col = match accent_border {
        Some(a) => Color32::from_rgba_unmultiplied(a.r(), a.g(), a.b(), (135.0 + 85.0 * hov_t) as u8),
        None => lerp_color(palette.line, palette.line_strong, hov_t),
    };
    ui.painter().rect(rect, 9.0, fill, Stroke::new(1.0, stroke_col), egui::StrokeKind::Inside);
    ui.painter().galley(rect.center() - galley.size() * 0.5 - Vec2::new(0.0, 0.3), galley, col);
    resp
}

/// Bordered action button with a crisp vector top-right external-link arrow.
fn external_link_action_btn(
    ui: &mut egui::Ui,
    label: &str,
    accent_border: Option<Color32>,
    palette: Palette,
) -> egui::Response {
    let font = FontId::new(12.0, if accent_border.is_some() { theme::semibold() } else { FontFamily::Proportional });
    let col = if accent_border.is_some() { palette.ink } else { palette.ink_muted };
    let galley = ui.painter().layout_no_wrap(label.to_owned(), font, col);
    let arrow_span = 12.0;
    let w = 10.0 + galley.size().x + 6.0 + arrow_span + 8.0;
    let h = 27.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    let hov_t = anim_bool(ui.ctx(), resp.id.with("hov"), resp.hovered(), 0.14);
    let base_fill = if accent_border.is_some() { palette.subtle } else { Color32::TRANSPARENT };
    let fill = lerp_color(base_fill, palette.hovered, hov_t);
    let stroke_col = match accent_border {
        Some(a) => Color32::from_rgba_unmultiplied(a.r(), a.g(), a.b(), (135.0 + 85.0 * hov_t) as u8),
        None => lerp_color(palette.line, palette.line_strong, hov_t),
    };
    let p = ui.painter();
    p.rect(rect, 9.0, fill, Stroke::new(1.0, stroke_col), egui::StrokeKind::Inside);
    let cy = rect.center().y;
    let text_x = rect.left() + 10.0;
    let text_w = galley.size().x;
    p.galley(Pos2::new(text_x, cy - galley.size().y * 0.5 - 0.3), galley, col);
    let ax = text_x + text_w + 6.0;
    let nudge = hov_t * 1.2;
    let a0 = Pos2::new(ax + 1.0, cy + 3.2);
    let a1 = Pos2::new(ax + 7.5 + nudge, cy - 3.3 - nudge);
    let ast = Stroke::new(1.35, accent_border.unwrap_or(col));
    p.line_segment([a0, a1], ast);
    p.line_segment([Pos2::new(a1.x - 4.2, a1.y), a1], ast);
    p.line_segment([a1, Pos2::new(a1.x, a1.y + 4.2)], ast);
    resp
}

fn icon_glyph_btn(ui: &mut egui::Ui, glyph: &str, size: f32, color: Color32, palette: Palette) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
    let hov_t = anim_bool(ui.ctx(), resp.id.with("hov"), resp.hovered(), 0.13);
    if hov_t > 0.01 {
        ui.painter().rect_filled(rect, 6.0, lerp_color(Color32::TRANSPARENT, palette.subtle, hov_t));
    }
    let col = lerp_color(color, palette.ink, hov_t * 0.5);
    let g = ui.painter().layout_no_wrap(glyph.to_owned(), FontId::proportional(14.5), col);
    ui.painter().galley(rect.center() - g.size() * 0.5 - Vec2::new(0.0, 0.5), g, col);
    resp
}

fn hairline_v(ui: &mut egui::Ui, palette: Palette) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(8.0, 16.0), Sense::hover());
    ui.painter().line_segment(
        [Pos2::new(rect.center().x, rect.top() + 1.0), Pos2::new(rect.center().x, rect.bottom() - 1.0)],
        Stroke::new(1.0, palette.line),
    );
}

/// Two-column header row: monospace eyebrow on the left, optional monospace value on the right.
fn section_header(ui: &mut egui::Ui, label: &str, value: &str, palette: Palette) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).font(FontId::monospace(9.8)).color(palette.amber));
        if !value.is_empty() {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(value).font(FontId::monospace(10.0)).color(palette.ink_muted));
            });
        }
    });
}

/// Precision custom-painted architectural slider with smooth track fill, tactile animated thumb,
/// soft focus/hover halo, click-to-seek, drag, keyboard arrow support, and optional log/int scaling.
#[allow(clippy::too_many_arguments)]
fn studio_slider(
    ui: &mut egui::Ui,
    salt: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    logarithmic: bool,
    integer: bool,
    enabled: bool,
    palette: Palette,
) -> egui::Response {
    let min = *range.start();
    let max = *range.end();
    let w = ui.available_width().max(56.0);
    let h = 22.0;
    let sense = if enabled { Sense::click_and_drag() } else { Sense::hover() };
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(w, h), sense);
    let id = ui.id().with(("studio-slider", salt));

    let pad = 8.0;
    let track_l = rect.left() + pad;
    let track_r = (rect.right() - pad).max(track_l + 1.0);
    let track_w = track_r - track_l;

    let to_norm = |v: f32| -> f32 {
        let clamped = v.clamp(min, max);
        if logarithmic && min > 0.0 && max > min {
            ((clamped.ln() - min.ln()) / (max.ln() - min.ln())).clamp(0.0, 1.0)
        } else {
            ((clamped - min) / (max - min).max(1e-6)).clamp(0.0, 1.0)
        }
    };
    let from_norm = |t: f32| -> f32 {
        let t = t.clamp(0.0, 1.0);
        let raw = if logarithmic && min > 0.0 && max > min {
            (min.ln() + (max.ln() - min.ln()) * t).exp()
        } else {
            min + (max - min) * t
        };
        if integer { raw.round().clamp(min, max) } else { raw.clamp(min, max) }
    };

    if enabled {
        if (resp.is_pointer_button_down_on() || resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let next = from_norm((pos.x - track_l) / track_w);
            if (next - *value).abs() > 1e-6 {
                *value = next;
                resp.mark_changed();
            }
        }
        if resp.has_focus() {
            let step = if integer { 1.0 / (max - min).max(1.0) } else { 0.025 };
            let delta = if ui.input(|i| i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::ArrowUp)) {
                step
            } else if ui.input(|i| i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::ArrowDown)) {
                -step
            } else {
                0.0
            };
            if delta != 0.0 {
                let next = from_norm(to_norm(*value) + delta);
                if (next - *value).abs() > 1e-6 {
                    *value = next;
                    resp.mark_changed();
                }
            }
        }
    }

    let norm = to_norm(*value);
    let interacting = enabled && (resp.dragged() || resp.is_pointer_button_down_on());
    let hovered = enabled && (resp.hovered() || resp.has_focus() || interacting);
    let hov_t = anim_bool(ui.ctx(), id.with("hov"), hovered, 0.14);
    let act_t = anim_bool(ui.ctx(), id.with("act"), interacting, 0.12);

    let p = ui.painter();
    let cy = rect.center().y;
    let track_h = 4.0;
    let track_rect = Rect::from_min_max(
        Pos2::new(track_l, cy - track_h * 0.5),
        Pos2::new(track_r, cy + track_h * 0.5),
    );
    let knob_x = track_l + norm * track_w;

    // Recessed track + hairline border
    let track_fill = if enabled { palette.extreme_bg } else { palette.subtle };
    let track_stroke = if enabled { lerp_color(palette.line, palette.line_strong, hov_t * 0.6) } else { palette.line };
    p.rect(track_rect, track_h * 0.5, track_fill, Stroke::new(0.8, track_stroke), egui::StrokeKind::Inside);

    // Filled progress rail
    let fill_col = if enabled {
        palette.teal
    } else {
        Color32::from_rgba_unmultiplied(palette.ink_faint.r(), palette.ink_faint.g(), palette.ink_faint.b(), 120)
    };
    let filled_rect = Rect::from_min_max(track_rect.min, Pos2::new(knob_x.max(track_l + track_h), track_rect.max.y));
    if norm > 0.002 {
        p.rect_filled(filled_rect, track_h * 0.5, fill_col);
    }

    // Soft hover / drag halo around thumb
    let knob_c = Pos2::new(knob_x, cy);
    let halo_t = hov_t.max(act_t);
    if enabled && halo_t > 0.01 {
        let halo_r = 8.5 + 3.5 * act_t + 1.5 * hov_t;
        let halo_alpha = ((34.0 + 36.0 * act_t) * halo_t) as u8;
        p.circle_filled(
            knob_c,
            halo_r,
            Color32::from_rgba_unmultiplied(palette.teal.r(), palette.teal.g(), palette.teal.b(), halo_alpha),
        );
    }

    // Tactile circular thumb with crisp contrast core & accent rim
    let knob_r = 5.5 + 1.1 * hov_t + 0.6 * act_t;
    let knob_fill = if enabled {
        if palette.is_light { Color32::WHITE } else { palette.ink }
    } else {
        palette.ink_faint
    };
    let knob_ring = if enabled {
        lerp_color(palette.teal, palette.amber, act_t * 0.25)
    } else {
        palette.line_strong
    };
    p.circle(knob_c, knob_r, knob_fill, Stroke::new(1.75, knob_ring));

    resp
}

/// Full-width studio slider with crisp label (left) and monospace value (right) aligned cleanly above it.
#[allow(clippy::too_many_arguments)]
fn full_width_slider(
    ui: &mut egui::Ui,
    caption: &str,
    readout: &str,
    enabled: bool,
    palette: Palette,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    logarithmic: bool,
    integer: bool,
) -> egui::Response {
    let cap_col = if enabled { palette.ink } else { palette.ink_faint };
    let val_col = if enabled { palette.ink } else { palette.ink_faint };
    ui.horizontal(|ui| {
        if caption.chars().all(|c| !c.is_lowercase()) {
            ui.label(RichText::new(caption).font(FontId::monospace(9.8)).color(palette.amber));
        } else {
            ui.label(RichText::new(caption).font(FontId::proportional(12.2)).color(cap_col));
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(readout).font(FontId::monospace(10.5)).color(val_col));
        });
    });
    studio_slider(ui, caption, value, range, logarithmic, integer, enabled, palette)
}

/// Full-width hoverable row with a smoothly animated pill toggle switch on the right.
fn studio_toggle(ui: &mut egui::Ui, label: &str, on: &mut bool, palette: Palette) -> egui::Response {
    let w = ui.available_width();
    let h = 26.0;
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let id = ui.id().with(("studio-toggle", label));
    let on_t = anim_bool(ui.ctx(), id.with("on"), *on, 0.17);
    let hov_t = anim_bool(ui.ctx(), id.with("hov"), resp.hovered(), 0.13);

    let p = ui.painter();
    if hov_t > 0.01 {
        p.rect_filled(rect, 7.0, lerp_color(Color32::TRANSPARENT, palette.subtle, hov_t));
    }

    let cy = rect.center().y;
    let label_col = lerp_color(
        lerp_color(palette.ink_muted, palette.ink, 0.55),
        palette.ink,
        on_t.max(hov_t),
    );
    let g = p.layout_no_wrap(label.to_owned(), FontId::proportional(12.3), label_col);
    p.galley(Pos2::new(rect.left() + 4.0, cy - g.size().y * 0.5 - 0.3), g, label_col);

    // Sleek 30×16 pill switch on the right
    let sw_w = 30.0;
    let sw_h = 16.0;
    let sw_rect = Rect::from_center_size(Pos2::new(rect.right() - sw_w * 0.5 - 2.0, cy), Vec2::new(sw_w, sw_h));
    let track_off = lerp_color(palette.extreme_bg, palette.hovered, hov_t * 0.4);
    let track_fill = lerp_color(track_off, palette.teal, on_t);
    let track_border = lerp_color(lerp_color(palette.line, palette.line_strong, hov_t), palette.teal, on_t);
    p.rect(sw_rect, sw_h * 0.5, track_fill, Stroke::new(1.0, track_border), egui::StrokeKind::Inside);

    let thumb_r = 5.5;
    let x_off = sw_rect.left() + sw_h * 0.5;
    let x_on = sw_rect.right() - sw_h * 0.5;
    let thumb_x = x_off + (x_on - x_off) * on_t;
    let thumb_col = lerp_color(palette.ink_muted, Color32::WHITE, on_t);
    p.circle_filled(Pos2::new(thumb_x, cy), thumb_r, thumb_col);
    resp
}

/// Paints a compact 3-dot palette preview swatch (canvas bg, teal accent, amber accent).
fn paint_theme_swatch(p: &egui::Painter, center_left: Pos2, preset: ThemePreset) {
    let pal = Palette::of(preset);
    let bg = Color32::from_rgb(pal.bg[0], pal.bg[1], pal.bg[2]);
    let rim = if pal.is_light { Color32::from_black_alpha(65) } else { Color32::from_white_alpha(75) };
    p.circle(Pos2::new(center_left.x + 4.0, center_left.y), 4.0, bg, Stroke::new(0.8, rim));
    p.circle_filled(Pos2::new(center_left.x + 13.0, center_left.y), 3.6, pal.teal);
    p.circle_filled(Pos2::new(center_left.x + 21.0, center_left.y), 3.6, pal.amber);
}

/// Paints a compact 2-dot swatch previewing an `AccentPreset` (primary + heading text) on `theme_preset`.
fn paint_accent_swatch(p: &egui::Painter, center_left: Pos2, accent: AccentPreset, theme_preset: ThemePreset) {
    let pal = Palette::resolved(theme_preset, accent);
    p.circle_filled(Pos2::new(center_left.x + 4.0, center_left.y), 3.7, pal.teal);
    p.circle_filled(Pos2::new(center_left.x + 13.0, center_left.y), 3.7, pal.amber);
}

/// Paints a compact 5-dot chromatic swatch previewing a `ColorPalette` under the active theme.
fn paint_color_palette_swatch(
    p: &egui::Painter,
    center_left: Pos2,
    color_palette: ColorPalette,
    theme_preset: ThemePreset,
    accent: AccentPreset,
) {
    let stops = renderer::palette_stops(color_palette, theme_preset, accent);
    for idx in 0..5 {
        let t = idx as f32 / 4.0;
        let [r, g, b] = renderer::multi_stop_oklch(t, &stops, false);
        p.circle_filled(
            Pos2::new(center_left.x + 3.5 + idx as f32 * 6.8, center_left.y),
            3.1,
            Color32::from_rgb(r, g, b),
        );
    }
}

/// Smooth, continuous vertex-colored capsule gradient legend (zero stepped segments)
/// with clean two-column labels above so long dates never compress the gradient bar.
fn color_legend_strip(
    ui: &mut egui::Ui,
    left_label: &str,
    right_label: &str,
    left_color: Color32,
    right_color: Color32,
    palette: Palette,
    sample: impl Fn(f32) -> [u8; 3],
) {
    Frame::new()
        .fill(palette.extreme_bg)
        .stroke(Stroke::NONE)
        .corner_radius(9)
        .inner_margin(Margin::symmetric(9, 7))
        .show(ui, |ui| {
            let w = ui.available_width();
            let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 24.0), Sense::hover());
            let p = ui.painter();

            let lo_g = p.layout_no_wrap(left_label.to_owned(), FontId::monospace(9.5), left_color);
            let hi_g = p.layout_no_wrap(right_label.to_owned(), FontId::monospace(9.5), right_color);
            let hi_w = hi_g.size().x;
            p.galley(Pos2::new(rect.left(), rect.top()), lo_g, left_color);
            p.galley(Pos2::new(rect.right() - hi_w, rect.top()), hi_g, right_color);

            let bar = Rect::from_min_max(
                Pos2::new(rect.left(), rect.bottom() - 7.0),
                Pos2::new(rect.right(), rect.bottom()),
            );
            paint_smooth_capsule_gradient(p, bar, palette.line, sample);
        });
}

/// Paints a truly smooth horizontal gradient inside a rounded pill capsule using a single
/// vertex-interpolated `epaint::Mesh` (semicircular endcaps + seamless interior quad strip).
fn paint_smooth_capsule_gradient(
    p: &egui::Painter,
    rect: Rect,
    border_col: Color32,
    sample: impl Fn(f32) -> [u8; 3],
) {
    let r = (rect.height() * 0.5).min(rect.width() * 0.5);
    if r <= 0.5 || rect.width() <= 2.0 {
        return;
    }
    let cy = rect.center().y;
    let body_l = rect.left() + r;
    let body_r = (rect.right() - r).max(body_l);
    let body_w = body_r - body_l;

    let color_at = |x: f32| -> Color32 {
        let t = ((x - rect.left()) / rect.width().max(1e-4)).clamp(0.0, 1.0);
        let [cr, cg, cb] = sample(t);
        Color32::from_rgb(cr, cg, cb)
    };

    let mut mesh = egui::Mesh::default();
    let cap_steps: usize = 10;

    // Left semicircular cap fan
    let lc_center = Pos2::new(body_l, cy);
    let lc_idx = mesh.vertices.len() as u32;
    mesh.colored_vertex(lc_center, color_at(lc_center.x));
    for s in 0..=cap_steps {
        let ang = std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * (s as f32 / cap_steps as f32);
        let pt = Pos2::new(body_l + r * ang.cos(), cy - r * ang.sin());
        mesh.colored_vertex(pt, color_at(pt.x));
    }
    for s in 0..cap_steps as u32 {
        mesh.add_triangle(lc_idx, lc_idx + 1 + s, lc_idx + 2 + s);
    }

    // Smooth vertex-interpolated middle body
    let body_steps: usize = 48;
    let base = mesh.vertices.len() as u32;
    for s in 0..=body_steps {
        let x = body_l + body_w * (s as f32 / body_steps as f32);
        let col = color_at(x);
        mesh.colored_vertex(Pos2::new(x, rect.top()), col);
        mesh.colored_vertex(Pos2::new(x, rect.bottom()), col);
    }
    for s in 0..body_steps as u32 {
        let i0 = base + s * 2;
        mesh.add_triangle(i0, i0 + 2, i0 + 1);
        mesh.add_triangle(i0 + 1, i0 + 2, i0 + 3);
    }

    // Right semicircular cap fan
    let rc_center = Pos2::new(body_r, cy);
    let rc_idx = mesh.vertices.len() as u32;
    mesh.colored_vertex(rc_center, color_at(rc_center.x));
    for s in 0..=cap_steps {
        let ang = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * (s as f32 / cap_steps as f32);
        let pt = Pos2::new(body_r + r * ang.cos(), cy - r * ang.sin());
        mesh.colored_vertex(pt, color_at(pt.x));
    }
    for s in 0..cap_steps as u32 {
        mesh.add_triangle(rc_idx, rc_idx + 1 + s, rc_idx + 2 + s);
    }

    p.add(egui::Shape::mesh(mesh));
    p.rect_stroke(rect, r, Stroke::new(0.8, border_col), egui::StrokeKind::Inside);
}

fn render_message_body(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    msg_idx: usize,
    text: &str,
    palette: Palette,
    is_copied: &impl Fn(&str) -> bool,
) -> Option<String> {
    if !text.contains("```") {
        ui.add(egui::Label::new(RichText::new(text).color(palette.ink)).wrap());
        return None;
    }
    let mut in_code = false;
    let mut lang = String::new();
    let mut buf = String::new();
    let mut block_idx = 0usize;
    let mut copied_out = None;

    let flush_text = |ui: &mut egui::Ui, buf: &mut String| {
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            ui.add(egui::Label::new(RichText::new(trimmed).color(palette.ink)).wrap());
        }
        buf.clear();
    };
    let mut flush_code = |ui: &mut egui::Ui, ctx: &egui::Context, lang: &mut String, buf: &mut String| {
        let code = buf.trim_end().to_owned();
        if !code.is_empty() {
            let code_key = format!("code-{msg_idx}-{block_idx}");
            block_idx += 1;
            let copied = is_copied(&code_key);
            Frame::new()
                .fill(palette.extreme_bg)
                .stroke(Stroke::NONE)
                .corner_radius(8)
                .inner_margin(Margin::symmetric(9, 7))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let header = if lang.is_empty() { "CODE" } else { lang.as_str() };
                        ui.label(RichText::new(header.to_uppercase()).font(FontId::monospace(9.5)).color(palette.ink_faint));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let label = if copied { "Copied" } else { "Copy" };
                            if ui
                                .add(
                                    Button::new(RichText::new(label).font(FontId::monospace(9.8)).color(palette.teal))
                                        .frame(false),
                                )
                                .clicked()
                            {
                                ctx.copy_text(code.clone());
                                copied_out = Some(code_key.clone());
                            }
                        });
                    });
                    ui.add(egui::Label::new(RichText::new(&code).font(FontId::monospace(11.2)).color(palette.ink)).wrap());
                });
        }
        buf.clear();
        lang.clear();
    };

    for line in text.lines() {
        if let Some(fence_rest) = line.trim_start().strip_prefix("```") {
            if in_code {
                flush_code(ui, ctx, &mut lang, &mut buf);
                in_code = false;
            } else if let Some(inline_code) = fence_rest.trim_end().strip_suffix("```") {
                // Single-line fenced snippet such as ```foo```: render as a self-contained code block.
                flush_text(ui, &mut buf);
                buf.push_str(inline_code.trim());
                flush_code(ui, ctx, &mut lang, &mut buf);
            } else {
                flush_text(ui, &mut buf);
                lang = fence_rest.trim().to_owned();
                in_code = true;
            }
        } else {
            if !buf.is_empty() {
                buf.push('\n');
            }
            buf.push_str(line);
        }
    }
    if in_code {
        flush_code(ui, ctx, &mut lang, &mut buf);
    } else {
        flush_text(ui, &mut buf);
    }
    copied_out
}

fn render_snippet(ui: &mut egui::Ui, snippet: &str, palette: Palette) {
    let mut job = egui::text::LayoutJob::default();
    let normal = egui::TextFormat { font_id: FontId::proportional(11.0), color: palette.ink_muted, ..Default::default() };
    let match_fmt = egui::TextFormat {
        font_id: FontId::new(11.0, theme::semibold()),
        color: palette.amber,
        ..Default::default()
    };
    let mut rest = snippet;
    while let Some(start) = rest.find('«') {
        if start > 0 {
            job.append(&rest[..start], 0.0, normal.clone());
        }
        rest = &rest[start + '«'.len_utf8()..];
        if let Some(end) = rest.find('»') {
            job.append(&rest[..end], 0.0, match_fmt.clone());
            rest = &rest[end + '»'.len_utf8()..];
        } else {
            job.append(rest, 0.0, match_fmt.clone());
            rest = "";
            break;
        }
    }
    if !rest.is_empty() {
        job.append(rest, 0.0, normal);
    }
    ui.horizontal(|ui| {
        ui.add_space(18.0);
        ui.add(egui::Label::new(job).wrap());
    });
}

fn cluster_dot_color(graph: &Graph, cluster_colors: &[[u8; 3]], node: usize) -> Option<Color32> {
    let cid = *graph.node_cluster.get(node)?;
    let [r, g, b] = *cluster_colors.get(cid)?;
    Some(Color32::from_rgb(r, g, b))
}

fn labelled_combo(
    ui: &mut egui::Ui,
    caption: &str,
    palette: Palette,
    selected: String,
    popup_height: f32,
    add: impl FnOnce(&mut egui::Ui),
) {
    ui.label(RichText::new(caption).font(FontId::proportional(12.2)).color(palette.ink));
    egui::ComboBox::from_id_salt(caption)
        .selected_text(RichText::new(selected).font(FontId::proportional(12.2)).color(palette.ink))
        .width(ui.available_width())
        .height(popup_height)
        .show_ui(ui, add);
}

/// Returns `0.0` when Performance Mode has disabled animations, otherwise `secs`.
fn ctx_anim(ctx: &egui::Context, secs: f32) -> f32 {
    if ctx.global_style().animation_time <= 0.0 { 0.0 } else { secs }
}

fn anim_bool(ctx: &egui::Context, id: Id, target: bool, secs: f32) -> f32 {
    ctx.animate_bool_with_time_and_easing(id, target, ctx_anim(ctx, secs), cubic_out)
}

/// Smoothly collapsible inset card for each Settings group: clickable header with rotating
/// vector chevron, animated height clip, subtle fade, and instant snap in Performance Mode.
fn settings_card(
    ui: &mut egui::Ui,
    salt: &str,
    title: &str,
    open: &mut bool,
    palette: Palette,
    body: impl FnOnce(&mut egui::Ui),
) {
    let card_fill = if palette.is_light {
        lerp_color(palette.surface, palette.extreme_bg, 0.35)
    } else {
        lerp_color(palette.surface, palette.extreme_bg, 0.48)
    };
    let card_id = ui.id().with(("settings-card", salt));
    let open_t = ui.ctx().animate_bool_with_time_and_easing(
        card_id.with("open"),
        *open,
        ctx_anim(ui.ctx(), 0.22),
        cubic_out,
    );

    Frame::new()
        .fill(card_fill)
        .stroke(Stroke::NONE)
        .corner_radius(11)
        .inner_margin(Margin::symmetric(11, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());

            // Clickable header row with subtle hover tint and rotating chevron.
            let hdr_w = ui.available_width();
            let (hdr_rect, hdr_resp) = ui.allocate_exact_size(Vec2::new(hdr_w, 22.0), Sense::click());
            if hdr_resp.clicked() {
                *open = !*open;
            }
            let hov_t = ui.ctx().animate_bool_with_time_and_easing(
                card_id.with("hdr-hov"),
                hdr_resp.hovered(),
                ctx_anim(ui.ctx(), 0.13),
                cubic_out,
            );
            let p = ui.painter();
            if hov_t > 0.01 {
                p.rect_filled(
                    hdr_rect.expand2(Vec2::new(4.0, 1.0)),
                    6.0,
                    lerp_color(Color32::TRANSPARENT, palette.subtle, hov_t),
                );
            }
            let cy = hdr_rect.center().y;
            let title_g = p.layout_no_wrap(title.to_owned(), FontId::monospace(10.2), palette.amber);
            p.galley(Pos2::new(hdr_rect.left(), cy - title_g.size().y * 0.5), title_g, palette.amber);

            // Smoothly rotating vector chevron: 0 rad (pointing down) when open, -PI/2 (pointing right) when collapsed.
            let chev_c = Pos2::new(hdr_rect.right() - 8.0, cy);
            let angle = -std::f32::consts::FRAC_PI_2 * (1.0 - open_t);
            let (sin_a, cos_a) = angle.sin_cos();
            let rot = |v: Vec2| Pos2::new(chev_c.x + v.x * cos_a - v.y * sin_a, chev_c.y + v.x * sin_a + v.y * cos_a);
            let c0 = rot(Vec2::new(-3.8, -1.8));
            let c1 = rot(Vec2::new(0.0, 2.2));
            let c2 = rot(Vec2::new(3.8, -1.8));
            let chev_col = lerp_color(palette.ink_muted, palette.ink, hov_t.max(open_t * 0.4));
            let st = Stroke::new(1.45, chev_col);
            p.line_segment([c0, c1], st);
            p.line_segment([c1, c2], st);

            if open_t <= 0.002 {
                return;
            }

            // Hairline divider that fades cleanly with section expansion.
            let div_col = lerp_color(Color32::TRANSPARENT, palette.line, open_t);
            let (div, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 5.0 * open_t), Sense::hover());
            ui.painter().line_segment(
                [Pos2::new(div.left(), div.center().y), Pos2::new(div.right(), div.center().y)],
                Stroke::new(1.0, div_col),
            );
            ui.add_space(3.0 * open_t);

            let h_id = card_id.with("measured-h");
            if open_t >= 0.998 {
                let start_y = ui.cursor().top();
                body(ui);
                let measured = (ui.cursor().top() - start_y).max(1.0);
                ui.ctx().data_mut(|d| d.insert_temp(h_id, measured));
            } else {
                // Smoothly clipped height + subtle upward slide + opacity fade during collapse/expand!
                let full_h: f32 = ui.ctx().data(|d| d.get_temp(h_id)).unwrap_or(180.0);
                let cur_h = (full_h * open_t).max(1.0);
                let (clip_rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), cur_h), Sense::hover());
                let slide_y = -6.0 * (1.0 - open_t);
                let content_rect = Rect::from_min_size(
                    Pos2::new(clip_rect.left(), clip_rect.top() + slide_y),
                    Vec2::new(clip_rect.width(), full_h + 16.0),
                );
                let mut child = ui.new_child(egui::UiBuilder::new().max_rect(content_rect));
                child.set_clip_rect(clip_rect.intersect(ui.clip_rect()));
                child.multiply_opacity(open_t);
                body(&mut child);
            }
        });
}

impl Explorer {
    fn settings_tab(&mut self, ui: &mut egui::Ui, input: &mut Input, max_panel_h: f32, response: &mut Response) {
        let palette = input.palette;
        let busy_job = input.import_status.is_some();

        ScrollArea::vertical()
            .id_salt("settings-scroll")
            .max_height((max_panel_h - 156.0).max(160.0))
            .auto_shrink([false, true])
            .show(ui, |ui| {
                let settings = &mut *input.settings;
                ui.spacing_mut().item_spacing.y = 6.0;

                settings_card(ui, "appearance", "APPEARANCE", &mut self.sec_appearance_open, palette, |ui| {
                    ui.label(RichText::new("Theme").font(FontId::proportional(12.2)).color(palette.ink));
                    egui::ComboBox::from_id_salt("Theme")
                        .selected_text(RichText::new(settings.theme.label()).font(FontId::proportional(12.2)).color(palette.ink))
                        .width(ui.available_width())
                        .height(310.0)
                        .show_ui(ui, |ui| {
                            let mut shown_light_hdr = false;
                            ui.label(RichText::new("DARK PALETTES").font(FontId::monospace(9.2)).color(palette.ink_faint));
                            for preset in ThemePreset::ALL {
                                if preset.is_light() && !shown_light_hdr {
                                    shown_light_hdr = true;
                                    ui.add_space(4.0);
                                    ui.label(RichText::new("LIGHT PALETTES").font(FontId::monospace(9.2)).color(palette.ink_faint));
                                }
                                let selected = settings.theme == preset;
                                let row_w = ui.available_width().max(200.0);
                                let (rect, resp) = ui.allocate_exact_size(Vec2::new(row_w, 24.0), Sense::click());
                                let hov_t = ui.ctx().animate_bool_with_time_and_easing(
                                    resp.id.with("hov"),
                                    resp.hovered(),
                                    ctx_anim(ui.ctx(), 0.12),
                                    cubic_out,
                                );
                                let p = ui.painter();
                                if selected {
                                    p.rect(rect, 6.0, palette.subtle, Stroke::new(1.0, palette.line_strong), egui::StrokeKind::Inside);
                                } else if hov_t > 0.01 {
                                    p.rect_filled(rect, 6.0, lerp_color(Color32::TRANSPARENT, palette.hovered, hov_t));
                                }
                                let cy = rect.center().y;
                                paint_theme_swatch(p, Pos2::new(rect.left() + 8.0, cy), preset);
                                let font = FontId::new(12.0, if selected { theme::semibold() } else { FontFamily::Proportional });
                                let col = if selected { palette.ink } else { lerp_color(palette.ink_muted, palette.ink, hov_t) };
                                let g = p.layout_no_wrap(preset.label().to_owned(), font, col);
                                p.galley(Pos2::new(rect.left() + 38.0, cy - g.size().y * 0.5 - 0.3), g, col);
                                if resp.clicked() {
                                    settings.theme = preset;
                                    ui.close();
                                }
                            }
                        });

                    ui.label(RichText::new("Accent color").font(FontId::proportional(12.2)).color(palette.ink));
                    let active_theme_for_accent = settings.theme;
                    egui::ComboBox::from_id_salt("Accent color")
                        .selected_text(
                            RichText::new(settings.accent.label())
                                .font(FontId::proportional(12.2))
                                .color(palette.ink),
                        )
                        .width(ui.available_width())
                        .height(260.0)
                        .show_ui(ui, |ui| {
                            for acc in AccentPreset::ALL {
                                let selected = settings.accent == acc;
                                let row_w = ui.available_width().max(200.0);
                                let (rect, resp) = ui.allocate_exact_size(Vec2::new(row_w, 24.0), Sense::click());
                                let hov_t = ui.ctx().animate_bool_with_time_and_easing(
                                    resp.id.with("hov"),
                                    resp.hovered(),
                                    ctx_anim(ui.ctx(), 0.12),
                                    cubic_out,
                                );
                                let p = ui.painter();
                                if selected {
                                    p.rect(rect, 6.0, palette.subtle, Stroke::new(1.0, palette.line_strong), egui::StrokeKind::Inside);
                                } else if hov_t > 0.01 {
                                    p.rect_filled(rect, 6.0, lerp_color(Color32::TRANSPARENT, palette.hovered, hov_t));
                                }
                                let cy = rect.center().y;
                                paint_accent_swatch(p, Pos2::new(rect.left() + 8.0, cy), acc, active_theme_for_accent);
                                let font = FontId::new(12.0, if selected { theme::semibold() } else { FontFamily::Proportional });
                                let col = if selected { palette.ink } else { lerp_color(palette.ink_muted, palette.ink, hov_t) };
                                let g = p.layout_no_wrap(acc.label().to_owned(), font, col);
                                p.galley(Pos2::new(rect.left() + 30.0, cy - g.size().y * 0.5 - 0.3), g, col);
                                if resp.clicked() {
                                    settings.accent = acc;
                                    ui.close();
                                }
                            }
                        });

                    labelled_combo(ui, "Font", palette, settings.font.label().to_owned(), 280.0, |ui| {
                        for font in FontPreset::ALL {
                            ui.selectable_value(&mut settings.font, font, font.label());
                        }
                    });

                    labelled_combo(ui, "Date format", palette, settings.date_format.label().to_owned(), 200.0, |ui| {
                        for fmt in DateFormat::ALL {
                            ui.selectable_value(&mut settings.date_format, fmt, fmt.label());
                        }
                    });

                    labelled_combo(ui, "Color mode", palette, settings.color_mode.label().to_owned(), 200.0, |ui| {
                        for mode in ColorMode::ALL {
                            ui.selectable_value(&mut settings.color_mode, mode, mode.label());
                        }
                    });

                    ui.label(RichText::new("Color palette").font(FontId::proportional(12.2)).color(palette.ink));
                    let active_theme = settings.theme;
                    let active_accent = settings.accent;
                    egui::ComboBox::from_id_salt("Color palette")
                        .selected_text(
                            RichText::new(settings.color_palette.label())
                                .font(FontId::proportional(12.2))
                                .color(palette.ink),
                        )
                        .width(ui.available_width())
                        .height(240.0)
                        .show_ui(ui, |ui| {
                            for pal_opt in ColorPalette::ALL {
                                let selected = settings.color_palette == pal_opt;
                                let row_w = ui.available_width().max(200.0);
                                let (rect, resp) = ui.allocate_exact_size(Vec2::new(row_w, 24.0), Sense::click());
                                let hov_t = ui.ctx().animate_bool_with_time_and_easing(
                                    resp.id.with("hov"),
                                    resp.hovered(),
                                    ctx_anim(ui.ctx(), 0.12),
                                    cubic_out,
                                );
                                let p = ui.painter();
                                if selected {
                                    p.rect(rect, 6.0, palette.subtle, Stroke::new(1.0, palette.line_strong), egui::StrokeKind::Inside);
                                } else if hov_t > 0.01 {
                                    p.rect_filled(rect, 6.0, lerp_color(Color32::TRANSPARENT, palette.hovered, hov_t));
                                }
                                let cy = rect.center().y;
                                paint_color_palette_swatch(p, Pos2::new(rect.left() + 8.0, cy), pal_opt, active_theme, active_accent);
                                let font = FontId::new(12.0, if selected { theme::semibold() } else { FontFamily::Proportional });
                                let col = if selected { palette.ink } else { lerp_color(palette.ink_muted, palette.ink, hov_t) };
                                let g = p.layout_no_wrap(pal_opt.label().to_owned(), font, col);
                                p.galley(Pos2::new(rect.left() + 48.0, cy - g.size().y * 0.5 - 0.3), g, col);
                                if resp.clicked() {
                                    settings.color_palette = pal_opt;
                                    ui.close();
                                }
                            }
                        });

                    labelled_combo(ui, "Brain structure", palette, settings.structure.label().to_owned(), 240.0, |ui| {
                        for shape in BrainStructure::ALL {
                            ui.selectable_value(&mut settings.structure, shape, shape.label());
                        }
                    });

                    labelled_combo(ui, "Node shape", palette, settings.node_style.label().to_owned(), 240.0, |ui| {
                        for style in NodeStyle::ALL {
                            ui.selectable_value(&mut settings.node_style, style, style.label());
                        }
                    });

                    labelled_combo(ui, "Backdrop", palette, settings.backdrop.label().to_owned(), 180.0, |ui| {
                        for bg in BackdropStyle::ALL {
                            ui.selectable_value(&mut settings.backdrop, bg, bg.label());
                        }
                    });

                    ui.add_space(2.0);
                    let node_str = format!("{:.1}×", settings.node_scale);
                    full_width_slider(ui, "Node size", &node_str, true, palette, &mut settings.node_scale, 0.5..=2.5, false, false);
                    let link_str = format!("{:.1}×", settings.link_brightness);
                    full_width_slider(
                        ui,
                        "Link brightness",
                        &link_str,
                        true,
                        palette,
                        &mut settings.link_brightness,
                        0.2..=2.5,
                        false,
                        false,
                    );
                    ui.add_space(2.0);
                    studio_toggle(ui, "Titles when zoomed in", &mut settings.labels, palette);
                    studio_toggle(ui, "Floating topic badges", &mut settings.cluster_labels, palette);
                    let (today_lo, today_hi) = renderer::today_local_window(input.graph.local_utc_offset_secs);
                    let today_count = input
                        .graph
                        .nodes
                        .iter()
                        .filter(|n| n.create_time >= today_lo && n.create_time < today_hi)
                        .count();
                    let today_tip = format!(
                        "Make conversations created today glow brighter ({today_count} today) (D)"
                    );
                    studio_toggle(ui, "Highlight today's chats", &mut settings.highlight_today, palette)
                        .on_hover_text(today_tip);
                    studio_toggle(ui, "Shift map beside panels", &mut settings.shift_for_panels, palette)
                        .on_hover_text("Slide the 3D brain aside when the left panel or conversation card is open");
                    studio_toggle(ui, "Cluster jelly pools", &mut settings.cluster_jelly, palette)
                        .on_hover_text("Wrap concept groups in translucent organic metaball pools (J)");
                    let max_concepts = input.graph.hierarchy.max_concepts();
                    if settings.cluster_jelly {
                        labelled_combo(
                            ui,
                            "Pool mode",
                            palette,
                            settings.jelly_filter_mode.label().to_owned(),
                            170.0,
                            |ui| {
                                for mode in JellyFilterMode::ALL {
                                    ui.selectable_value(&mut settings.jelly_filter_mode, mode, mode.label());
                                }
                            },
                        );
                        let pool_str = format!("{:.0}%", settings.jelly_opacity * 100.0);
                        full_width_slider(
                            ui,
                            "Pool intensity",
                            &pool_str,
                            true,
                            palette,
                            &mut settings.jelly_opacity,
                            0.25..=2.0,
                            false,
                            false,
                        );
                    }
                    if max_concepts > 1 {
                        if settings.merge_scope == MergeScope::PoolsAndTopics
                            || (settings.cluster_jelly && settings.jelly_filter_mode != JellyFilterMode::ActiveLinks)
                        {
                            concept_merge_slider(ui, "Concept merge", settings, max_concepts, palette);
                        }
                        labelled_combo(
                            ui,
                            "Merge scope",
                            palette,
                            settings.merge_scope.label().to_owned(),
                            140.0,
                            |ui| {
                                for scope in MergeScope::ALL {
                                    ui.selectable_value(&mut settings.merge_scope, scope, scope.label());
                                }
                            },
                        );
                        labelled_combo(
                            ui,
                            "Merge labels",
                            palette,
                            settings.merge_label_style.label().to_owned(),
                            160.0,
                            |ui| {
                                for style in MergeLabelStyle::ALL {
                                    ui.selectable_value(&mut settings.merge_label_style, style, style.label());
                                }
                            },
                        );
                    }
                    studio_toggle(ui, "Bottom-right insights panel", &mut settings.show_stats, palette)
                        .on_hover_text("Semi-transparent statistics card in the bottom-right corner");
                    studio_toggle(ui, "Top-right system monitor", &mut settings.show_telemetry, palette)
                        .on_hover_text("Live CPU, GPU, RAM, and app storage usage card in the top-right corner");
                    studio_toggle(ui, "Traveling filament sparks", &mut settings.pulses, palette);
                    studio_toggle(ui, "Connection highlight wave", &mut settings.hover_highlight_anim, palette)
                        .on_hover_text("Animate highlights traveling along edge trajectories on hover/unhover");
                });

                ui.add_space(4.0);
                settings_card(ui, "wallpaper", "WALLPAPER & PERFORMANCE", &mut self.sec_wallpaper_open, palette, |ui| {
                    studio_toggle(ui, "Performance mode (still)", &mut settings.performance_mode, palette)
                        .on_hover_text("Stops all animations & renders a static image for low CPU/GPU usage (P)");
                    if settings.performance_mode {
                        ui.label(
                            RichText::new("All animations paused — rendering static frames only.")
                                .font(FontId::proportional(11.0))
                                .color(palette.teal),
                        );
                    }
                    ui.add_space(2.0);
                    let monitors = wallpaper::labelled(input.monitors);
                    let display_name = match &settings.display {
                        Display::Primary => "Primary display".to_owned(),
                        Display::Each => "Every display".to_owned(),
                        Display::Span => "Stretched across displays".to_owned(),
                        Display::Monitor(name) => monitors
                            .iter()
                            .find(|(m, _)| &m.name == name)
                            .map_or_else(|| "Disconnected display".to_owned(), |(_, label)| label.clone()),
                    };
                    labelled_combo(ui, "Show on", palette, display_name, 180.0, |ui| {
                        ui.selectable_value(&mut settings.display, Display::Primary, "Primary display");
                        if monitors.len() > 1 {
                            ui.selectable_value(&mut settings.display, Display::Each, "Every display");
                            ui.selectable_value(&mut settings.display, Display::Span, "Stretched across displays");
                            for (monitor, label) in &monitors {
                                ui.selectable_value(&mut settings.display, Display::Monitor(monitor.name.clone()), label);
                            }
                        }
                    });
                    let perf = settings.performance_mode;
                    studio_toggle(ui, "Slow orbital drift", &mut settings.spin, palette);
                    let spin = settings.spin && !perf;
                    let speed_str = format!("{:.1}°/s", settings.spin_speed);
                    full_width_slider(
                        ui,
                        "Drift speed",
                        &speed_str,
                        spin,
                        palette,
                        &mut settings.spin_speed,
                        0.2..=20.0,
                        true,
                        false,
                    );
                    let mut fps_f = settings.wallpaper_fps as f32;
                    let fps_str = format!("{} FPS", settings.wallpaper_fps);
                    if full_width_slider(
                        ui,
                        "Frame rate",
                        &fps_str,
                        !perf && (settings.spin || settings.pulses || settings.backdrop.animates()),
                        palette,
                        &mut fps_f,
                        15.0..=60.0,
                        false,
                        true,
                    )
                    .changed()
                    {
                        settings.wallpaper_fps = fps_f.round().clamp(15.0, 60.0) as u32;
                    }
                    studio_toggle(ui, "Suspend during fullscreen games", &mut settings.pause_on_fullscreen, palette)
                        .on_hover_text(
                            "Completely destroys the wallpaper window and DX12 GPU device while fullscreen games or apps are active (zero DWM, Explorer, or GPU context overhead)",
                        );
                    studio_toggle(ui, "Pause animation on battery", &mut settings.pause_on_battery, palette);
                    studio_toggle(ui, "Interactive desktop (icons hidden)", &mut settings.desktop_interaction, palette);
                    #[cfg(windows)]
                    studio_toggle(ui, "Start wallpaper with Windows", &mut settings.launch_at_startup, palette)
                        .on_hover_text("Automatically launch Chat Brain silently as your desktop wallpaper on Windows sign-in");
                });

                ui.add_space(4.0);
                let sync_status = input.sync_status.clone();
                let mut copied_sync_token = false;
                let sync_token_copied = self.is_copied("sync-token");
                settings_card(ui, "browser-sync", "BROWSER SYNC", &mut self.sec_sync_open, palette, |ui| {
                    studio_toggle(ui, "Local sync server", &mut settings.browser_sync_enabled, palette)
                        .on_hover_text("Listen on 127.0.0.1 for the Firefox Nightly / Brave companion extension");

                    if settings.browser_sync_enabled {
                        studio_toggle(ui, "Auto-capture chats", &mut settings.browser_sync_auto_capture, palette)
                            .on_hover_text(
                                "Automatically sync new & edited chats after a 25s quiet pause; turn off to sync only via Refresh",
                            );
                    }

                    ui.add_space(2.0);
                    let (dot_col, status_txt) = if let Some(err) = &sync_status.bind_error {
                        (Color32::from_rgb(225, 105, 98), format!("Port error: {err}"))
                    } else if sync_status.listening {
                        let suffix = if sync_status.refreshing {
                            " · Refreshing…".to_owned()
                        } else if sync_status.pending_count > 0 {
                            format!(" · {} queued", sync_status.pending_count)
                        } else if sync_status.synced_session > 0 {
                            format!(" · +{} synced", sync_status.synced_session)
                        } else if sync_status.extension_connected {
                            " · Connected".to_owned()
                        } else {
                            " · Listening".to_owned()
                        };
                        let col = if sync_status.extension_connected { palette.teal } else { palette.amber };
                        (col, format!("127.0.0.1:{}{}", sync_status.port, suffix))
                    } else {
                        (palette.ink_faint, "Listener paused".to_owned())
                    };
                    ui.horizontal(|ui| {
                        let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 3.2, dot_col);
                        ui.label(RichText::new(status_txt).font(FontId::monospace(10.0)).color(palette.ink_muted));
                    });

                    if let Some(summary) = &sync_status.last_sync_summary {
                        ui.label(
                            RichText::new(format!("Last sync: {summary}"))
                                .font(FontId::monospace(9.6))
                                .color(palette.teal),
                        );
                    }

                    ui.add_space(3.0);
                    let tok = settings.browser_sync_token.as_str();
                    let masked = if tok.len() > 6 {
                        format!("••••••••••••{}", &tok[tok.len() - 6..])
                    } else {
                        "••••••••".to_owned()
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("TOKEN").font(FontId::monospace(9.4)).color(palette.ink_faint));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(RichText::new(masked).font(FontId::monospace(10.0)).color(palette.ink_muted));
                        });
                    });

                    ui.add_space(2.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                        let refresh_label = if sync_status.refreshing { "Refreshing…" } else { "Refresh" };
                        if ui
                            .add_enabled_ui(!busy_job && !sync_status.refreshing, |ui| {
                                bordered_action_btn(ui, refresh_label, Some(palette.teal), palette)
                                    .on_hover_text("Gather new & edited chats from your browser now")
                            })
                            .inner
                            .clicked()
                        {
                            response.command = Some(Command::RefreshBrowserSync);
                        }
                        let copy_label = if sync_token_copied { "Copied" } else { "Copy token" };
                        let copy_accent = Some(if sync_token_copied { palette.teal } else { palette.amber });
                        if bordered_action_btn(ui, copy_label, copy_accent, palette)
                            .on_hover_text("Copy bearer token to paste into the browser extension popup")
                            .clicked()
                        {
                            ui.ctx().copy_text(settings.browser_sync_token.clone());
                            copied_sync_token = true;
                        }
                        if bordered_action_btn(ui, "Rotate", None, palette)
                            .on_hover_text("Generate a new local sync token (requires re-pasting in extension)")
                            .clicked()
                        {
                            response.command = Some(Command::RegenerateSyncToken);
                        }
                    });

                    ui.add_space(2.0);
                    ui.label(
                        RichText::new("Load extension/ in Firefox Nightly or Brave, then paste this token.")
                            .color(palette.ink_faint)
                            .small(),
                    );
                });
                if copied_sync_token {
                    self.mark_copied("sync-token");
                }

                ui.add_space(4.0);
                settings_card(ui, "graph", "GRAPH", &mut self.sec_graph_open, palette, |ui| {
                    ui.add_enabled_ui(!busy_job, |ui| {
                        labelled_combo(
                            ui,
                            "Base layout engine",
                            palette,
                            settings.layout_engine.label().to_owned(),
                            150.0,
                            |ui| {
                                for engine in LayoutEngine::ALL {
                                    ui.selectable_value(&mut settings.layout_engine, engine, engine.label());
                                }
                            },
                        );
                    });
                    ui.add_space(2.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                        if ui
                            .add_enabled_ui(!busy_job, |ui| {
                                bordered_action_btn(ui, "Relayout 3D", None, palette)
                                    .on_hover_text("Clears pinned positions and recomputes the base 3D layout using the selected engine")
                            })
                            .inner
                            .clicked()
                        {
                            response.command = Some(Command::Relayout);
                        }
                        if bordered_action_btn(ui, "Reset defaults", None, palette).clicked() {
                            *settings = Settings {
                                yaw: settings.yaw,
                                pitch: settings.pitch,
                                launch_at_startup: settings.launch_at_startup,
                                browser_sync_enabled: settings.browser_sync_enabled,
                                browser_sync_auto_capture: settings.browser_sync_auto_capture,
                                browser_sync_port: settings.browser_sync_port,
                                browser_sync_token: settings.browser_sync_token.clone(),
                                ..Settings::default_for_edges(input.graph.edges.len())
                            };
                        }
                        if input.wallpaper_shortcut.is_some()
                            && bordered_action_btn(ui, "Quit", Some(palette.amber), palette).clicked()
                        {
                            response.command = Some(Command::Quit);
                        }
                    });
                });
                ui.add_space(4.0);
            });
    }
}

fn concept_merge_slider(
    ui: &mut egui::Ui,
    caption: &str,
    settings: &mut Settings,
    max_concepts: usize,
    palette: Palette,
) {
    let max_u32 = (max_concepts as u32).max(1);
    let cur = settings.concept_merge_count.clamp(1, max_u32);
    let mut val = cur as f32;
    let readout = if cur <= 1 {
        "1 · ALL MERGED".to_owned()
    } else if cur >= max_u32 {
        format!("{max_u32} · ALL TOPICS")
    } else {
        let pct = (cur as f32 / max_u32 as f32) * 100.0;
        format!("{cur}/{max_u32} · {pct:.0}%")
    };
    let resp = full_width_slider(ui, caption, &readout, max_u32 > 1, palette, &mut val, 1.0..=max_u32 as f32, false, true)
        .on_hover_text("1 = all concepts merged into one jelly; max = all individual topics");
    if resp.changed() {
        settings.concept_merge_count = val.round().clamp(1.0, max_u32 as f32) as u32;
    }
}

fn preview(text: &str) -> String {
    match text.char_indices().nth(PREVIEW_CHARS) {
        Some((cut, _)) => format!("{}…", &text[..cut]),
        None => text.to_owned(),
    }
}
