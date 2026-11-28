//! Crisp mathematical overlays drawn over the 3D canvas: monospace floating cluster badges
//! when zoomed out, precision targeting reticles on focused/hovered nodes, crisp node titles
//! when zoomed in, and viewport-clamped hover cards that stay clear of the Windows taskbar.

use egui::{Color32, FontFamily, FontId, Id, Order, Pos2, Rect, RichText, Stroke, Vec2};

use super::theme::{self, Palette};
use crate::graph::Graph;
use crate::renderer::{self, Camera, Projected, Scene};
use crate::settings::DateFormat;

/// Individual conversation titles appear once at most this many nodes are on screen.
const MAX_LABELS: usize = 60;
/// Maximum floating cluster topic pills drawn simultaneously when zoomed out.
const MAX_CLUSTER_LABELS: usize = 16;

pub struct Overlay<'a> {
    pub graph: &'a Graph,
    pub scene: &'a Scene,
    pub camera: &'a Camera,
    pub palette: Palette,
    /// Physical pixels: the map's size, and its top-left corner within the window.
    pub viewport: [f32; 2],
    pub offset: [f32; 2],
    pub pixel_ratio: f32,
    pub node_scale: f32,
    pub hovered: Option<usize>,
    pub selected: Option<usize>,
    pub active_cluster: Option<usize>,
    pub search: Option<&'a [bool]>,
    pub time_window: Option<(f64, f64)>,
    /// Logical-point margins occupied by open HUD panels: `[left, top, right, bottom]`.
    pub hud_insets: [f32; 4],
    pub labels: bool,
    pub cluster_labels: bool,
    pub date_format: DateFormat,
    pub performance_mode: bool,
    pub time: f32,
}

impl Overlay<'_> {
    pub fn paint(&self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let ppp = ctx.pixels_per_point();
        let to_points = |p: [f32; 2]| Pos2::new((p[0] + self.offset[0]) / ppp, (p[1] + self.offset[1]) / ppp);
        let pane_rect = Rect::from_min_size(
            Pos2::new(self.offset[0] / ppp, self.offset[1] / ppp),
            Vec2::new(self.viewport[0] / ppp, self.viewport[1] / ppp),
        );
        let [in_l, in_t, in_r, in_b] = self.hud_insets;
        let min_x = (pane_rect.min.x + in_l).min(pane_rect.center().x - 60.0).max(pane_rect.min.x);
        let max_x = (pane_rect.max.x - in_r).max(min_x + 120.0).min(pane_rect.max.x);
        let min_y = (pane_rect.min.y + in_t).min(pane_rect.max.y - 120.0).max(pane_rect.min.y);
        let max_y = (pane_rect.max.y - in_b).max(min_y + 120.0).min(pane_rect.max.y);
        let safe_rect = Rect::from_min_max(Pos2::new(min_x, min_y), Pos2::new(max_x, max_y));
        let proj = self.camera.projector(self.viewport);
        let radius_points = |i: usize, at: &Projected| {
            renderer::node_radius_px_with_focal(
                self.scene.radii[i],
                at.depth,
                proj.focal,
                self.pixel_ratio,
                self.node_scale,
            ) / ppp
        };
        let on_viewport = |at: &Projected| {
            let [x, y] = at.screen;
            (0.0..self.viewport[0]).contains(&x) && (0.0..self.viewport[1]).contains(&y)
        };
        let project_visible = |idx: usize| -> Option<Projected> {
            let at = proj.project(self.graph.nodes.get(idx)?.position)?;
            on_viewport(&at).then_some(at)
        };

        let painter = ui.painter();

        // Precision astronomical targeting reticle around the selected node (O(1) direct projection).
        if let Some(sel) = self.selected
            && let Some(at) = project_visible(sel)
        {
            let lock_t = if self.performance_mode {
                1.0
            } else {
                ctx.animate_bool_with_time_and_easing(
                    Id::new(("reticle-lock", sel)),
                    true,
                    0.24,
                    egui::emath::easing::cubic_out,
                )
            };
            let center = to_points(at.screen);
            let base_r = renderer::node_radius_px_with_focal(
                self.scene.radii[sel] * 1.45,
                at.depth,
                proj.focal,
                self.pixel_ratio,
                self.node_scale,
            ) / ppp;
            let breath = if self.performance_mode { 0.5 } else { 0.5 + 0.5 * (self.time * 2.2).sin() };
            let lock_expand = (1.0 - lock_t) * 14.0;
            let outer_r = base_r + 6.0 + 2.0 * breath + lock_expand;
            let [sr, sg, sb] = self
                .scene
                .node_colors
                .get(sel)
                .copied()
                .map(|c| renderer::highlight_rgb(c, self.palette.is_light))
                .unwrap_or(self.palette.amber_rgb);
            let ring_col = Color32::from_rgba_unmultiplied(sr, sg, sb, ((150.0 + 70.0 * (1.0 - breath)) * lock_t) as u8);
            painter.circle_stroke(center, outer_r, Stroke::new(1.0, ring_col));
            // 4 crisp cardinal micro-ticks outside the ring.
            let tick_col = Color32::from_rgba_unmultiplied(sr, sg, sb, (215.0 * lock_t) as u8);
            for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                let p0 = center + Vec2::new(dx, dy) * (outer_r + 1.5);
                let p1 = center + Vec2::new(dx, dy) * (outer_r + 5.0);
                painter.line_segment([p0, p1], Stroke::new(1.0, tick_col));
            }
        }
        let hover_t = if self.performance_mode {
            if self.hovered.is_some_and(|h| self.selected != Some(h)) { 1.0 } else { 0.0 }
        } else {
            ctx.animate_bool_with_time_and_easing(
                Id::new("hover-reticle"),
                self.hovered.is_some_and(|h| self.selected != Some(h)),
                0.14,
                egui::emath::easing::cubic_out,
            )
        };
        let hovered_proj = self.hovered.and_then(project_visible);
        if let Some(hov) = self.hovered
            && self.selected != Some(hov)
            && hover_t > 0.01
            && let Some(at) = hovered_proj
        {
            let center = to_points(at.screen);
            let r = renderer::node_radius_px_with_focal(
                self.scene.radii[hov] * 1.45,
                at.depth,
                proj.focal,
                self.pixel_ratio,
                self.node_scale,
            ) / ppp
                + 4.0
                + (1.0 - hover_t) * 5.0;
            let [hr, hg, hb] = self
                .scene
                .node_colors
                .get(hov)
                .copied()
                .map(|c| renderer::highlight_rgb(c, self.palette.is_light))
                .unwrap_or(self.palette.teal_rgb);
            painter.circle_stroke(
                center,
                r,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(hr, hg, hb, (195.0 * hover_t) as u8)),
            );
        }

        // Count nodes in `safe_rect` with an early exit once we exceed `MAX_LABELS + 45` (enough
        // for full cluster-label fade): when zoomed out on 7,000+ nodes this projects ~110 nodes
        // instead of 7,697 and avoids allocating a full-graph Vec every frame!
        const COUNT_CAP: usize = MAX_LABELS + 46;
        let mut in_safe_count = 0usize;
        let mut safe_nodes: Vec<(usize, Projected)> = Vec::new();
        for (i, node) in self.graph.nodes.iter().enumerate() {
            let Some(at) = proj.project(node.position) else { continue };
            if !on_viewport(&at) {
                continue;
            }
            if safe_rect.contains(to_points(at.screen)) {
                in_safe_count += 1;
                if self.labels && in_safe_count <= MAX_LABELS {
                    safe_nodes.push((i, at));
                }
                if in_safe_count >= COUNT_CAP {
                    break;
                }
            }
        }
        let everything = self.labels && in_safe_count <= MAX_LABELS;
        let mut placed: Vec<Rect> = Vec::new();

        // Editorial monospace floating cluster pills when zoomed out or showing most of the map.
        let macro_overview = !everything
            || (!self.graph.clusters.is_empty()
                && in_safe_count >= 24
                && self.selected.is_none()
                && self.search.is_none());
        if self.cluster_labels && macro_overview && !self.graph.clusters.is_empty() {
            let zoom_fade = if !everything {
                ((in_safe_count as f32 - MAX_LABELS as f32) / 45.0).clamp(0.38, 1.0)
            } else {
                0.85
            };
            let mut drawn = 0usize;
            for cluster in &self.graph.clusters {
                if drawn >= MAX_CLUSTER_LABELS || (cluster.size < 3 && self.graph.clusters.len() > 6) {
                    continue;
                }
                if self.active_cluster.is_some_and(|c| c != cluster.id) {
                    continue;
                }
                let Some(at) = proj.project(cluster.centroid) else { continue };
                let center = to_points(at.screen);
                if !safe_rect.shrink(12.0).contains(center) {
                    continue;
                }
                let is_active = self.active_cluster == Some(cluster.id);
                let alpha = if is_active {
                    240
                } else if self.selected.is_some() || self.search.is_some() {
                    (85.0 * zoom_fade) as u8
                } else {
                    (205.0 * zoom_fade) as u8
                };

                let dot_rgb = if is_active {
                    self.palette.amber_rgb
                } else {
                    self.scene.cluster_colors.get(cluster.id).copied().unwrap_or(self.palette.teal_rgb)
                };
                let text_col = Color32::from_rgba_unmultiplied(
                    self.palette.ink.r(),
                    self.palette.ink.g(),
                    self.palette.ink.b(),
                    alpha,
                );
                let label_text = cluster.label.to_uppercase();
                let font = FontId::new(if is_active { 11.0 } else { 10.2 }, FontFamily::Monospace);
                let galley = painter.layout_no_wrap(label_text, font, text_col);

                let (pad_l, pad_r, dot_span) = (8.0, 10.0, 10.0);
                let pill_w = pad_l + dot_span + galley.size().x + pad_r;
                let pill_h = galley.size().y + 8.0;
                let mut pill_rect = Rect::from_center_size(center, Vec2::new(pill_w, pill_h));
                // Clamp horizontally inside safe_rect so pills near edges remain visible.
                if pill_rect.left() < safe_rect.left() + 4.0 {
                    pill_rect = pill_rect.translate(Vec2::new(safe_rect.left() + 4.0 - pill_rect.left(), 0.0));
                } else if pill_rect.right() > safe_rect.right() - 4.0 {
                    pill_rect = pill_rect.translate(Vec2::new(safe_rect.right() - 4.0 - pill_rect.right(), 0.0));
                }
                if !safe_rect.contains_rect(pill_rect) || placed.iter().any(|r| r.intersects(pill_rect)) {
                    continue;
                }
                placed.push(pill_rect.expand(5.0));
                drawn += 1;

                let [br, bg, bb] = self.palette.bg;
                let bg_alpha = (f32::from(alpha) * if self.palette.is_light { 0.84 } else { 0.68 }) as u8;
                let border_col = if is_active {
                    Color32::from_rgba_unmultiplied(dot_rgb[0], dot_rgb[1], dot_rgb[2], 165)
                } else if self.palette.is_light {
                    Color32::from_rgba_unmultiplied(20, 23, 31, (f32::from(alpha) * 0.20) as u8)
                } else {
                    Color32::from_rgba_unmultiplied(255, 255, 255, (f32::from(alpha) * 0.16) as u8)
                };
                painter.rect(
                    pill_rect,
                    pill_rect.height() * 0.5,
                    Color32::from_rgba_unmultiplied(br, bg, bb, bg_alpha),
                    Stroke::new(0.85, border_col),
                    egui::StrokeKind::Inside,
                );
                let dot_center = Pos2::new(pill_rect.left() + pad_l + 2.5, pill_rect.center().y);
                painter.circle_filled(
                    dot_center,
                    2.5,
                    Color32::from_rgba_unmultiplied(dot_rgb[0], dot_rgb[1], dot_rgb[2], alpha),
                );
                painter.galley(
                    Pos2::new(pill_rect.left() + pad_l + dot_span, pill_rect.center().y - galley.size().y * 0.5 - 0.3),
                    galley,
                    text_col,
                );
            }
        }

        // Individual node titles when zoomed in or emphasized; hide dimmed ghost labels during active filters.
        let has_filter = self.search.is_some() || self.active_cluster.is_some() || self.time_window.is_some();
        let matches_filter = |i: usize| -> bool {
            let in_search = self.search.is_none_or(|m| m.get(i).copied().unwrap_or(false));
            let in_cluster = self.active_cluster.is_none_or(|c| self.graph.node_cluster.get(i) == Some(&c));
            let in_time = self.time_window.is_none_or(|(lo, hi)| {
                let t = self.graph.nodes[i].create_time;
                t >= lo && t <= hi
            });
            in_search && in_cluster && in_time
        };
        let emphasized = |i: usize| self.selected == Some(i) || self.search.is_some_and(|m| m.get(i).copied().unwrap_or(false));
        let mut candidates: Vec<(usize, Projected)> = Vec::new();
        if everything {
            for &(i, at) in &safe_nodes {
                if Some(i) != self.hovered && (emphasized(i) || !has_filter || matches_filter(i)) {
                    candidates.push((i, at));
                }
            }
        } else {
            if let Some(sel) = self.selected
                && Some(sel) != self.hovered
                && let Some(at) = project_visible(sel)
            {
                candidates.push((sel, at));
            }
            if let Some(search) = self.search {
                for (i, &matched) in search.iter().enumerate() {
                    if matched
                        && Some(i) != self.hovered
                        && Some(i) != self.selected
                        && let Some(at) = project_visible(i)
                    {
                        candidates.push((i, at));
                    }
                }
            }
        }
        candidates.sort_by(|a, b| emphasized(b.0).cmp(&emphasized(a.0)).then(a.1.depth.total_cmp(&b.1.depth)));

        for (i, at) in candidates {
            let is_emph = emphasized(i);
            let alpha = if is_emph { 245 } else { 195 };
            let color = Color32::from_rgba_unmultiplied(
                self.palette.ink.r(),
                self.palette.ink.g(),
                self.palette.ink.b(),
                alpha,
            );
            let title = short_title(&self.graph.nodes[i].title);
            let font = if is_emph { FontId::new(12.5, theme::semibold()) } else { FontId::proportional(11.8) };
            let galley = painter.layout_no_wrap(title.clone(), font.clone(), color);
            let node_pt = to_points(at.screen);
            let r_pt = radius_points(i, &at);
            let mut anchor = node_pt + Vec2::new(r_pt + 6.5, -galley.size().y / 2.0);
            let mut rect = Rect::from_min_size(anchor, galley.size()).expand(2.5);
            // Flip to the left of the node if the right-side placement clips past the safe area.
            if rect.max.x > safe_rect.max.x {
                anchor = node_pt + Vec2::new(-(r_pt + 6.5 + galley.size().x), -galley.size().y / 2.0);
                rect = Rect::from_min_size(anchor, galley.size()).expand(2.5);
            }
            if !safe_rect.contains_rect(rect) || placed.iter().any(|r| r.intersects(rect)) {
                continue;
            }
            placed.push(rect);

            let [br, bg, bb] = self.palette.bg;
            let halo_col = Color32::from_rgba_unmultiplied(br, bg, bb, if self.palette.is_light { 210 } else { 190 });
            let shadow = painter.layout_no_wrap(title, font, halo_col);
            painter.galley(anchor + Vec2::new(0.8, 0.9), shadow, halo_col);
            painter.galley(anchor, galley, color);
        }

        // Smoothly animated viewport- and HUD-clamped hover card.
        let tip_t = if self.performance_mode {
            if self.hovered.is_some() { 1.0 } else { 0.0 }
        } else {
            ctx.animate_bool_with_time_and_easing(
                Id::new(("hover-card", self.hovered)),
                self.hovered.is_some(),
                0.14,
                egui::emath::easing::cubic_out,
            )
        };
        if let Some(i) = self.hovered
            && tip_t > 0.01
            && let Some(at) = hovered_proj
        {
            let node = &self.graph.nodes[i];
            let node_pos = to_points(at.screen);
            let r = radius_points(i, &at);
            let cluster_info = self.graph.node_cluster.get(i).and_then(|&cid| {
                let c = self.graph.clusters.get(cid)?;
                let col = self.scene.cluster_colors.get(cid).copied().unwrap_or(self.palette.teal_rgb);
                Some((c.label.as_str(), Color32::from_rgb(col[0], col[1], col[2])))
            });
            let rel_sim = self.selected.filter(|&sel| sel != i).and_then(|sel| self.graph.similarity_between(sel, i));
            let degree = self.graph.adjacency_of(i).len();

            let est_width = 276.0;
            let title_text = short_title(&node.title);
            let title_lines = if title_text.chars().count() > 28 { 2.0 } else { 1.0 };
            let est_height = 46.0 + title_lines * 18.0 + if rel_sim.is_some() { 18.0 } else { 0.0 };
            let x = if node_pos.x + r + 14.0 + est_width > safe_rect.max.x - 8.0 {
                (node_pos.x - r - 14.0 - est_width).max(safe_rect.min.x + 8.0)
            } else {
                (node_pos.x + r + 14.0).max(safe_rect.min.x + 8.0)
            };
            let y = (node_pos.y - 20.0)
                .clamp(safe_rect.min.y + 8.0, (safe_rect.max.y - est_height - 8.0).max(safe_rect.min.y + 8.0))
                + (1.0 - tip_t) * 6.0;

            egui::Area::new(Id::new("hovered-node"))
                .order(Order::Tooltip)
                .interactable(false)
                .fixed_pos(Pos2::new(x, y))
                .show(&ctx, |ui| {
                    ui.multiply_opacity(tip_t);
                    ui.set_max_width(est_width);
                    self.palette.tip().show(ui, |ui| {
                        ui.label(
                            RichText::new(title_text)
                                .font(FontId::new(13.5, theme::semibold()))
                                .color(self.palette.ink),
                        );
                        ui.horizontal(|ui| {
                            if let Some((label, color)) = cluster_info {
                                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), egui::Sense::hover());
                                ui.painter().circle_filled(dot_rect.center(), 3.0, color);
                                ui.label(
                                    RichText::new(label.to_uppercase())
                                        .font(FontId::monospace(10.0))
                                        .color(self.palette.ink_muted),
                                );
                                ui.label(RichText::new("·").font(FontId::monospace(10.0)).color(self.palette.ink_faint));
                            }
                            ui.label(
                                RichText::new(format!(
                                    "{} · {degree} LINKS",
                                    super::format_date(node.create_time, self.date_format)
                                ))
                                .font(FontId::monospace(10.0))
                                .color(self.palette.ink_faint),
                            );
                        });
                        if let Some(sim) = rel_sim {
                            ui.label(
                                RichText::new(format!("SIMILARITY TO SELECTED · {:.0}%", sim * 100.0))
                                    .font(FontId::monospace(10.2))
                                    .color(self.palette.amber),
                            );
                        }
                    });
                });
        }
    }
}

fn short_title(title: &str) -> String {
    const MAX: usize = 48;
    match title.char_indices().nth(MAX) {
        Some((cut, _)) => format!("{}…", &title[..cut]),
        None if title.is_empty() => "Untitled conversation".to_owned(),
        None => title.to_owned(),
    }
}
