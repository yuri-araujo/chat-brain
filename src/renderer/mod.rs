//! GPU rendering of the graph with `wgpu`: signature Teal → Warm Amber dual-tone spectrum
//! and muted editorial OKLCH palettes, cached base scene geometry, and 3D orbit camera.

pub mod gpu;

use std::f32::consts::{PI, TAU};

use glam::{Mat4, Quat, Vec3};

use crate::graph::Graph;
use crate::settings::{BackdropStyle, ColorMode, MAX_PITCH, NodeStyle, Settings, ThemePreset};
use crate::ui::theme::Palette;
use gpu::{EdgeInstance, Globals, NodeInstance};

/// Vertical field of view.
const FOV_Y: f32 = 40.0 * PI / 180.0;
const MIN_NODE_PX: f32 = 2.0;
const MAX_NODE_PX: f32 = 26.0;

/// Smallest sphere-ish bound of the layout: the bounding box center and the largest
/// distance from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub center: [f32; 3],
    pub radius: f32,
}

impl Bounds {
    /// True center of mass of the structure (componentwise median for larger graphs so
    /// stray outliers never pull the rotation pivot off the dense body), paired with the
    /// enclosing sphere radius from that pivot.
    pub fn of(points: &[[f32; 3]]) -> Self {
        if points.is_empty() {
            return Self { center: [0.0; 3], radius: 1.0 };
        }
        let center = if points.len() >= 10 {
            let mut axes: [Vec<f32>; 3] = [
                Vec::with_capacity(points.len()),
                Vec::with_capacity(points.len()),
                Vec::with_capacity(points.len()),
            ];
            for p in points {
                for k in 0..3 {
                    axes[k].push(p[k]);
                }
            }
            let mid = points.len() / 2;
            [0, 1, 2].map(|k| {
                axes[k].select_nth_unstable_by(mid, f32::total_cmp);
                axes[k][mid]
            })
        } else {
            let inv = 1.0 / points.len() as f32;
            let mut sum = [0.0f32; 3];
            for p in points {
                for k in 0..3 {
                    sum[k] += p[k];
                }
            }
            sum.map(|v| v * inv)
        };
        let radius = points.iter().map(|p| (Vec3::from(*p) - Vec3::from(center)).length()).fold(1e-3, f32::max);
        Self { center, radius }
    }
}

/// A node's place on screen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projected {
    /// Pixels from the viewport's top-left corner.
    pub screen: [f32; 2],
    /// Distance in front of the camera, in world units.
    pub depth: f32,
}

/// Orbits `target` at `distance`, looking at it from `yaw` (around the vertical axis)
/// and `pitch` (above the horizon). Screen y points down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    /// Pixels the projection center sits right of the viewport center, keeping the map
    /// clear of side panels.
    pub shift_px: f32,
}

/// Precomputed camera projection state so projecting thousands of nodes computes trig once
/// instead of 3× per node.
#[derive(Clone, Copy, Debug)]
pub struct CameraProjector {
    eye: Vec3,
    back: Vec3,
    right: Vec3,
    up: Vec3,
    pub focal: f32,
    cx: f32,
    cy: f32,
    min_depth: f32,
}

impl CameraProjector {
    #[inline]
    pub fn project(&self, p: [f32; 3]) -> Option<Projected> {
        let d = Vec3::from(p) - self.eye;
        let depth = -d.dot(self.back);
        if depth < self.min_depth {
            return None;
        }
        let inv_depth = self.focal / depth;
        Some(Projected {
            screen: [self.cx + d.dot(self.right) * inv_depth, self.cy - d.dot(self.up) * inv_depth],
            depth,
        })
    }
}

impl Camera {
    /// Frames the whole layout in the part of `viewport` not covered by `insets`
    /// (left and right pixels). The bound is a sphere, so any orientation fits.
    pub fn fit(bounds: Bounds, viewport: [f32; 2], insets: [f32; 2], yaw: f32, pitch: f32) -> Self {
        let focal = focal_px(viewport);
        let free = (viewport[0] - insets[0] - insets[1]).max(1.0);
        let half_angle = (FOV_Y / 2.0).min((free / 2.0 / focal).atan());
        Self {
            target: bounds.center,
            yaw,
            pitch,
            distance: bounds.radius / half_angle.sin() * 1.04,
            shift_px: (insets[0] - insets[1]) / 2.0,
        }
    }

    /// Unit vector from the target towards the eye.
    fn back(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cp * sy, sp, cp * cy)
    }

    /// Camera right and up directions in world space.
    fn basis(&self) -> (Vec3, Vec3) {
        let back = self.back();
        let right = Vec3::Y.cross(back).normalize();
        (right, back.cross(right))
    }

    fn eye(&self) -> Vec3 {
        Vec3::from(self.target) + self.back() * self.distance
    }

    /// Precomputes the orthonormal basis, eye position, and focal length once for batch projection.
    pub fn projector(&self, viewport: [f32; 2]) -> CameraProjector {
        let back = self.back();
        let right = Vec3::Y.cross(back).normalize();
        let up = back.cross(right);
        let eye = Vec3::from(self.target) + back * self.distance;
        CameraProjector {
            eye,
            back,
            right,
            up,
            focal: focal_px(viewport),
            cx: viewport[0] * 0.5 + self.shift_px,
            cy: viewport[1] * 0.5,
            min_depth: self.distance * 1e-3,
        }
    }

    /// World units per screen pixel at the target's depth.
    pub fn world_per_px(&self, viewport: [f32; 2]) -> f32 {
        self.distance / focal_px(viewport)
    }

    #[cfg(test)]
    pub fn project(&self, p: [f32; 3], viewport: [f32; 2]) -> Option<Projected> {
        self.projector(viewport).project(p)
    }

    /// The point on the plane through the target, facing the camera, under `screen`.
    fn on_target_plane(&self, screen: [f32; 2], viewport: [f32; 2]) -> Vec3 {
        let (right, up) = self.basis();
        let s = self.world_per_px(viewport);
        Vec3::from(self.target) + right * (screen[0] - viewport[0] / 2.0 - self.shift_px) * s
            - up * (screen[1] - viewport[1] / 2.0) * s
    }

    /// Moves closer by `factor`, keeping the target-plane point under `screen` in place.
    pub fn zoom_around(&mut self, screen: [f32; 2], factor: f32, viewport: [f32; 2]) {
        let anchor = self.on_target_plane(screen, viewport);
        self.distance /= factor;
        self.target = (anchor + (Vec3::from(self.target) - anchor) / factor).into();
    }

    /// Moves the map with the pointer by `delta_px` screen pixels; points at the
    /// target's depth follow the pointer exactly.
    pub fn pan(&mut self, delta_px: [f32; 2], viewport: [f32; 2]) {
        let (right, up) = self.basis();
        let s = self.world_per_px(viewport);
        self.target = (Vec3::from(self.target) - right * delta_px[0] * s + up * delta_px[1] * s).into();
    }

    /// Turns the structure: `yaw` around the vertical axis, `pitch` towards the viewer.
    pub fn orbit(&mut self, yaw: f32, pitch: f32) {
        self.yaw = wrap_angle(self.yaw + yaw);
        self.pitch = (self.pitch + pitch).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Orbits around an arbitrary 3D world `pivot` (e.g. the selected node) without snapping
    /// the view: both camera orientation and target offset rotate rigidly around `pivot`.
    pub fn orbit_around(&mut self, pivot: [f32; 3], yaw: f32, pitch: f32) {
        let old_pitch = self.pitch;
        let new_pitch = (old_pitch + pitch).clamp(-MAX_PITCH, MAX_PITCH);
        let actual_dp = new_pitch - old_pitch;
        let (old_right, _) = self.basis();
        let offset = Vec3::from(self.target) - Vec3::from(pivot);
        if offset.length_squared() > 1e-10 {
            let rot = Quat::from_rotation_y(yaw) * Quat::from_axis_angle(old_right, -actual_dp);
            self.target = (Vec3::from(pivot) + rot * offset).into();
        }
        self.yaw = wrap_angle(self.yaw + yaw);
        self.pitch = new_pitch;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn globals(
        &self,
        viewport: [f32; 2],
        pixel_ratio: f32,
        node_scale: f32,
        bounds: Bounds,
        theme_colors: ThemeColors,
        time: f32,
        pulse_strength: f32,
        backdrop: BackdropStyle,
        node_style: NodeStyle,
        focus_anim: [f32; 4],
    ) -> Globals {
        let eye = self.eye();
        let to_center = (eye - Vec3::from(bounds.center)).length();
        let near = (to_center - bounds.radius * 1.3).max(self.distance * 0.01).max(1e-3);
        let far = (to_center + bounds.radius * 1.3).max(near * 2.0);
        let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::from(self.target), Vec3::Y);
        let projection =
            glam::camera::rh::proj::directx::perspective(FOV_Y, viewport[0] / viewport[1].max(1.0), near, far);
        let shift = Mat4::from_translation(Vec3::new(2.0 * self.shift_px / viewport[0].max(1.0), 0.0, 0.0));
        let bg = theme_colors.bg;
        let teal = theme_colors.teal;
        let amber = theme_colors.amber;
        let fog_start = (self.distance * 0.85).max(near);
        let fog_end = (self.distance + bounds.radius * 1.6).max(fog_start + bounds.radius.max(1.0));
        Globals {
            view_proj: (shift * projection * view).to_cols_array_2d(),
            screen: [viewport[0], viewport[1], pixel_ratio, focal_px(viewport)],
            params: [
                MIN_NODE_PX * pixel_ratio,
                MAX_NODE_PX * pixel_ratio * node_scale.max(1.0),
                fog_start,
                fog_end,
            ],
            bg_time: [bg[0], bg[1], bg[2], time],
            teal_pulse: [teal[0], teal[1], teal[2], pulse_strength],
            amber_light: [amber[0], amber[1], amber[2], theme_colors.lightness],
            atmosphere: [self.yaw, self.pitch, backdrop.shader_id(), node_style.shader_id()],
            focus_anim,
        }
    }
}

/// Smoothly interpolated 3D backdrop/accent colors so theme switches cross-fade seamlessly.
#[derive(Clone, Copy, Debug)]
pub struct ThemeColors {
    pub bg: [f32; 3],
    pub teal: [f32; 3],
    pub amber: [f32; 3],
    pub lightness: f32,
}

impl ThemeColors {
    pub fn from_palette(p: Palette) -> Self {
        Self {
            bg: p.bg_f32(),
            teal: p.teal_f32(),
            amber: p.amber_f32(),
            lightness: if p.is_light { 1.0 } else { 0.0 },
        }
    }

    /// Exponentially approaches `target`; returns true while still transitioning.
    pub fn approach(&mut self, target: Self, alpha: f32) -> bool {
        let mut moving = false;
        let mut step = |cur: &mut f32, goal: f32| {
            let d = goal - *cur;
            if d.abs() < 0.0015 {
                *cur = goal;
            } else {
                *cur += d * alpha;
                moving = true;
            }
        };
        for k in 0..3 {
            step(&mut self.bg[k], target.bg[k]);
            step(&mut self.teal[k], target.teal[k]);
            step(&mut self.amber[k], target.amber[k]);
        }
        step(&mut self.lightness, target.lightness);
        moving
    }
}

/// Pixels per world unit at depth 1.
fn focal_px(viewport: [f32; 2]) -> f32 {
    viewport[1].max(1.0) / (2.0 * (FOV_Y / 2.0).tan())
}

/// `angle` mapped into `-π..=π`.
pub fn wrap_angle(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}

/// On-screen node radius in physical pixels using a precomputed `focal` from [`CameraProjector`];
/// mirrors the clamp in `vs_node_core`.
#[inline]
pub fn node_radius_px_with_focal(radius: f32, depth: f32, focal: f32, pixel_ratio: f32, node_scale: f32) -> f32 {
    (radius * focal / depth).clamp(MIN_NODE_PX * pixel_ratio, MAX_NODE_PX * pixel_ratio * node_scale.max(1.0))
}

/// What to emphasize or filter; everything else dims while any filter/focus is active.
pub struct Highlight<'a> {
    pub focus: Option<usize>,
    pub search: Option<&'a [bool]>,
    pub cluster: Option<usize>,
    /// Inclusive `[min, max]` unix timestamp filter; nodes outside dim and hide edges.
    pub time_window: Option<(f64, f64)>,
}

/// Layered cache for non-hover scene attributes:
/// - Colors only rebuild when `color_mode` or `theme` changes.
/// - Edge cutoff / node degrees / hubs only rebuild when `link_share` changes (using the
///   pre-sorted descending edge prefix in O(visible_edges) instead of scanning all edges).
/// - Scaled radii only multiply by `node_scale` without touching edges or colors.
pub struct SceneCache {
    color_key: (ColorMode, ThemePreset),
    link_share_bits: u32,
    node_scale_bits: u32,
    pub threshold: f32,
    /// Leading slice length in `Graph::edges` (sorted descending) with `similarity >= threshold`.
    pub visible_count: usize,
    pub colors: Vec<[u8; 3]>,
    pub cluster_colors: Vec<[u8; 3]>,
    base_radii: Vec<f32>,
    pub radii: Vec<f32>,
    /// Top-degree hub flag per node (renders a delicate concentric reticle ring).
    pub is_hub: Vec<bool>,
}

impl SceneCache {
    pub fn update<'a>(cache: &'a mut Option<Self>, graph: &Graph, settings: &Settings) -> &'a Self {
        let color_key = (settings.color_mode, settings.theme);
        let link_bits = settings.link_share.to_bits();
        let scale_bits = settings.node_scale.to_bits();

        match cache {
            None => {
                let (colors, cluster_colors) = compute_colors(graph, settings);
                let (threshold, visible_count, base_radii, is_hub) = compute_topology(graph, settings.link_share);
                let radii = base_radii.iter().map(|&r| r * settings.node_scale).collect();
                *cache = Some(Self {
                    color_key,
                    link_share_bits: link_bits,
                    node_scale_bits: scale_bits,
                    threshold,
                    visible_count,
                    colors,
                    cluster_colors,
                    base_radii,
                    radii,
                    is_hub,
                });
            }
            Some(c) => {
                if c.color_key != color_key {
                    let (colors, cluster_colors) = compute_colors(graph, settings);
                    c.colors = colors;
                    c.cluster_colors = cluster_colors;
                    c.color_key = color_key;
                }
                let mut scale_dirty = c.node_scale_bits != scale_bits;
                if c.link_share_bits != link_bits {
                    let (threshold, visible_count, base_radii, is_hub) = compute_topology(graph, settings.link_share);
                    c.threshold = threshold;
                    c.visible_count = visible_count;
                    c.base_radii = base_radii;
                    c.is_hub = is_hub;
                    c.link_share_bits = link_bits;
                    scale_dirty = true;
                }
                if scale_dirty {
                    let s = settings.node_scale;
                    c.radii.resize(c.base_radii.len(), 0.0);
                    for (dst, &base) in c.radii.iter_mut().zip(&c.base_radii) {
                        *dst = base * s;
                    }
                    c.node_scale_bits = scale_bits;
                }
            }
        }
        cache.as_ref().unwrap()
    }
}

fn compute_colors(graph: &Graph, settings: &Settings) -> (Vec<[u8; 3]>, Vec<[u8; 3]>) {
    let palette = Palette::of(settings.theme);
    let cluster_colors: Vec<[u8; 3]> = graph
        .clusters
        .iter()
        .map(|c| cluster_palette_color(c.hue_slot, palette))
        .collect();
    let colors = match settings.color_mode {
        ColorMode::Spectrum => spectrum_colors(graph, palette),
        ColorMode::Cluster => cluster_node_colors(graph, &cluster_colors, palette.is_light),
        ColorMode::Age => age_colors(graph, palette),
    };
    (colors, cluster_colors)
}

fn compute_topology(graph: &Graph, link_share: f32) -> (f32, usize, Vec<f32>, Vec<bool>) {
    let n = graph.nodes.len();
    let threshold = graph.threshold_for(1.0 - link_share);
    let visible_count = graph.visible_edge_count(threshold);
    let mut degree = vec![0u32; n];
    for e in &graph.edges[..visible_count] {
        degree[e.a as usize] += 1;
        degree[e.b as usize] += 1;
    }
    // Mark top ~7% highest-degree nodes as subtle architectural landmarks.
    let mut sorted_deg = degree.clone();
    let hub_idx = (n.saturating_mul(93)) / 100;
    let hub_cutoff = if hub_idx < sorted_deg.len() {
        let (_, &mut val, _) = sorted_deg.select_nth_unstable(hub_idx);
        val.max(5)
    } else {
        u32::MAX
    };
    let is_hub: Vec<bool> = degree.iter().map(|&d| d >= hub_cutoff).collect();
    let base_radii: Vec<f32> = degree.iter().map(|&d| 0.19 + 0.062 * (d as f32).sqrt()).collect();
    (threshold, visible_count, base_radii, is_hub)
}

pub struct Scene {
    /// Fully lit nodes first, then the dimmed ones.
    pub nodes: Vec<NodeInstance>,
    /// How many of `nodes` are fully lit; those hide what lies behind them.
    pub solid: u32,
    /// Tiny list of focused edges radiating from `highlight.focus` (0..degree).
    pub focus_edges: Vec<EdgeInstance>,
    /// World-space radius per node index, for hit testing.
    pub radii: Vec<f32>,
    /// Per-cluster display color, matching the rendered nodes.
    pub cluster_colors: Vec<[u8; 3]>,
    pub visible_edges: usize,
}

/// Builds the static/filtered base edge buffer (uploaded ONLY when links, brightness, theme,
/// color mode, or static filters change — NEVER touched on hover/unhover/selection!).
pub fn build_base_edges(
    graph: &Graph,
    cache: &SceneCache,
    settings: &Settings,
    highlight: &Highlight,
) -> (Vec<EdgeInstance>, usize) {
    let n = graph.nodes.len();
    let palette = Palette::of(settings.theme);
    let has_static_filter = highlight.search.is_some() || highlight.cluster.is_some() || highlight.time_window.is_some();

    let time_active = |i: usize| -> bool {
        highlight.time_window.is_none_or(|(lo, hi)| {
            let t = graph.nodes[i].create_time;
            t >= lo && t <= hi
        })
    };

    let static_lit: Vec<bool> = if has_static_filter {
        (0..n)
            .map(|i| {
                let in_search = highlight.search.is_none_or(|m| m.get(i).copied().unwrap_or(false));
                let in_cluster = highlight.cluster.is_none_or(|c| graph.node_cluster.get(i) == Some(&c));
                in_search && in_cluster && time_active(i)
            })
            .collect()
    } else {
        Vec::new()
    };

    let brightness = settings.link_brightness;
    let range = (graph.max_similarity() - cache.threshold).max(1e-6);
    let visible_slice = &graph.edges[..cache.visible_count];
    let mut edges = Vec::with_capacity(visible_slice.len());
    let mut drawn_edges = 0usize;

    let soft_knee = |raw: f32| -> f32 {
        let raw = raw.max(0.0);
        if raw <= 0.62 {
            raw
        } else {
            0.62 + 0.38 * (1.0 - (-(raw - 0.62) * 1.8).exp())
        }
    };

    for e in visible_slice {
        let (a, b) = (e.a as usize, e.b as usize);
        if highlight.time_window.is_some() && (!time_active(a) || !time_active(b)) {
            continue;
        }
        drawn_edges += 1;
        let strength = ((e.similarity - cache.threshold) / range).clamp(0.0, 1.0);
        let seed = edge_pulse_seed(e.a, e.b);

        let (alpha_f, pulse_seed) = if has_static_filter {
            if static_lit[a] && static_lit[b] {
                (soft_knee((0.10 + 0.34 * strength) * brightness), seed)
            } else {
                // `2.0 + seed` tags static-filter-dimmed filaments so `fs_edge` keeps them
                // stably dimmed without ever flashing brighter when focus changes.
                (0.028 + 0.055 * strength, 2.0 + seed)
            }
        } else {
            let base_a = if palette.is_light { 0.11 + 0.34 * strength } else { 0.08 + 0.30 * strength };
            (soft_knee(base_a * brightness), seed)
        };

        let alpha = (alpha_f.clamp(0.0, 1.0) * 255.0) as u8;
        let ca = cache.colors[a];
        let cb = cache.colors[b];
        edges.push(EdgeInstance {
            a: graph.nodes[a].position,
            b: graph.nodes[b].position,
            color_a: [ca[0], ca[1], ca[2], alpha],
            color_b: [cb[0], cb[1], cb[2], alpha],
            width: 0.75 + 0.55 * strength,
            pulse_seed,
        });
    }
    (edges, drawn_edges)
}

/// Builds ONLY the interactive layers (`nodes` + the tiny `focus_edges` overlay for the focused
/// node) in O(N + degree), keeping hover/selection instantaneous even with 200,000+ edges.
pub fn build_interactive_scene(
    graph: &Graph,
    cache: &SceneCache,
    settings: &Settings,
    highlight: &Highlight,
    visible_edges: usize,
) -> Scene {
    let n = graph.nodes.len();
    let palette = Palette::of(settings.theme);
    let focus_rgb = palette.amber_rgb;

    let time_active = |i: usize| -> bool {
        highlight.time_window.is_none_or(|(lo, hi)| {
            let t = graph.nodes[i].create_time;
            t >= lo && t <= hi
        })
    };

    let has_static_filter = highlight.search.is_some() || highlight.cluster.is_some() || highlight.time_window.is_some();
    let has_focus = highlight.focus.is_some();

    // `static_lit[i]` tracks whether node `i` passes active Search / Topic / Time filters.
    // Static-filter-dimmed nodes keep `emphasis = 0.0` (always dimmed); nodes that pass static
    // filters but are dimmed solely because of hover/selection get `emphasis = -1.0` so the
    // shader animates their dimming smoothly with `dim_blend` without ever flickering filters!
    let mut static_lit = vec![true; n];
    if has_static_filter {
        for (i, slot) in static_lit.iter_mut().enumerate() {
            let in_search = highlight.search.is_none_or(|m| m.get(i).copied().unwrap_or(false));
            let in_cluster = highlight.cluster.is_none_or(|c| graph.node_cluster.get(i) == Some(&c));
            *slot = in_search && in_cluster && time_active(i);
        }
    }

    // Build focused edges directly from O(degree) adjacency list (typically 0..30 edges!).
    let mut neighbor_of_focus = vec![false; n];
    let mut focus_edges = Vec::new();
    if let Some(focus) = highlight.focus {
        let range = (graph.max_similarity() - cache.threshold).max(1e-6);
        let focus_in_time = time_active(focus);
        for &(other, sim) in graph.adjacency_of(focus) {
            // Adjacency is sorted descending by similarity, so we can break early!
            if sim < cache.threshold {
                break;
            }
            if !focus_in_time || !time_active(other) {
                continue;
            }
            neighbor_of_focus[other] = true;
            let strength = ((sim - cache.threshold) / range).clamp(0.0, 1.0);
            let alpha = ((0.64 + 0.34 * strength).clamp(0.0, 1.0) * 255.0) as u8;
            let other_tint = blend_rgb(focus_rgb, cache.colors[other], 0.35);
            let seed = edge_pulse_seed(focus.min(other) as u32, focus.max(other) as u32);
            focus_edges.push(EdgeInstance {
                a: graph.nodes[focus].position,
                b: graph.nodes[other].position,
                color_a: [focus_rgb[0], focus_rgb[1], focus_rgb[2], alpha],
                color_b: [other_tint[0], other_tint[1], other_tint[2], alpha],
                width: 1.35 + 0.80 * strength,
                pulse_seed: 10.0 + seed,
            });
        }
    }

    let is_lit = |i: usize| -> bool {
        if has_focus {
            if Some(i) == highlight.focus || neighbor_of_focus[i] {
                return true;
            }
            if highlight.search.is_some_and(|m| m.get(i).copied().unwrap_or(false)) && time_active(i) {
                return true;
            }
            if highlight.cluster.is_some_and(|c| graph.node_cluster.get(i) == Some(&c)) && time_active(i) {
                return true;
            }
            false
        } else {
            static_lit[i]
        }
    };

    let instance = |i: usize, alpha: u8, emphasis: f32| {
        let [r, g, b] = cache.colors[i];
        NodeInstance { position: graph.nodes[i].position, radius: cache.radii[i], color: [r, g, b, alpha], emphasis }
    };

    let mut nodes = Vec::with_capacity(n);
    for (i, &is_neighbor) in neighbor_of_focus.iter().enumerate() {
        if is_lit(i) && Some(i) != highlight.focus {
            let emp = if is_neighbor {
                0.45
            } else if cache.is_hub[i] {
                0.25
            } else {
                0.0
            };
            nodes.push(instance(i, 255, emp));
        }
    }
    if let Some(focus) = highlight.focus {
        let [r, g, b] = focus_rgb;
        nodes.push(NodeInstance {
            position: graph.nodes[focus].position,
            radius: cache.radii[focus] * 1.45,
            color: [r, g, b, 255],
            emphasis: 1.0,
        });
    }
    let solid = nodes.len() as u32;
    let dim_alpha = if palette.is_light { 58 } else { 38 };
    for (i, &is_static_lit) in static_lit.iter().enumerate() {
        if !is_lit(i) {
            // Focus-only dimmed nodes (`is_static_lit == true`) get `-1.0` so the shader smoothly
            // fades them in/out with `dim_blend`; static-filter-dimmed nodes keep `0.0` (always dim).
            let emp = if has_focus && is_static_lit { -1.0 } else { 0.0 };
            nodes.push(instance(i, dim_alpha, emp));
        }
    }

    Scene {
        nodes,
        solid,
        focus_edges,
        radii: cache.radii.clone(),
        cluster_colors: cache.cluster_colors.clone(),
        visible_edges,
    }
}

fn edge_pulse_seed(a: u32, b: u32) -> f32 {
    let mut x = a.wrapping_mul(0x9e37_79b1) ^ b.wrapping_mul(0x85eb_ca77);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    (x & 0x00ff_ffff) as f32 / 16_777_216.0
}

fn blend_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    [0, 1, 2].map(|k| (f32::from(a[k]) * (1.0 - t) + f32::from(b[k]) * t).round() as u8)
}

/// Smooth perceptual OKLCH gradient between the active theme's dual accents (`teal_rgb` → `amber_rgb`),
/// preserving vibrant midtones without arbitrary off-palette blue/purple shifts.
pub fn dual_spectrum_color(t: f32, palette: Palette) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let (l0, c0, h0) = rgb_to_oklch(palette.teal_rgb);
    let (l1, c1, h1) = rgb_to_oklch(palette.amber_rgb);
    // Interpolate along the shortest angular arc on the OKLCH hue wheel.
    let mut dh = (h1 - h0).rem_euclid(TAU);
    if dh > PI {
        dh -= TAU;
    }
    let l = l0 + (l1 - l0) * t;
    // Keep chroma lively through the midpoint so complementary accents never look muddy gray.
    let arch = 4.0 * t * (1.0 - t);
    let c_lin = c0 + (c1 - c0) * t;
    let c_min = c0.min(c1).max(0.08);
    let c = c_lin.max(c_min * (0.85 + 0.22 * arch));
    let h = h0 + dh * t;
    oklch_to_rgb(l, c, h)
}

/// Converts sRGB `[u8; 3]` to OKLCH `(lightness 0..1, chroma, hue_rad)`.
fn rgb_to_oklch(rgb: [u8; 3]) -> (f32, f32, f32) {
    let to_lin = |c: u8| -> f32 {
        let s = f32::from(c) / 255.0;
        if s <= 0.040_45 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
    };
    let r = to_lin(rgb[0]);
    let g = to_lin(rgb[1]);
    let b = to_lin(rgb[2]);

    let l = (0.412_221_47 * r + 0.536_332_54 * g + 0.051_445_99 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b).cbrt();

    let ok_l = 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s;
    let ok_a = 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s;
    let ok_b = 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s;

    let c = ok_a.hypot(ok_b);
    let h = ok_b.atan2(ok_a);
    (ok_l, c, h)
}

/// Maps every node smoothly along the luminous jewel spectrum across the 3D manifold.
fn spectrum_colors(graph: &Graph, palette: Palette) -> Vec<[u8; 3]> {
    if graph.nodes.is_empty() {
        return Vec::new();
    }
    let positions = graph.positions();
    let bounds = Bounds::of(&positions);
    let r = bounds.radius.max(1e-3);
    // Precompute a 256-entry OKLCH gradient LUT once instead of converting RGB->OKLCH->RGB per node.
    let lut: [[u8; 3]; 256] = std::array::from_fn(|i| dual_spectrum_color(i as f32 / 255.0, palette));
    positions
        .iter()
        .map(|p| {
            let dx = (p[0] - bounds.center[0]) * 0.82 + (p[2] - bounds.center[2]) * 0.57;
            let t = (dx / (r * 1.45) + 0.5).clamp(0.0, 1.0);
            let base = lut[(t * 255.0).round() as usize];
            let dy = (p[1] - bounds.center[1]) / r;
            let lift = if palette.is_light { 1.0 - 0.08 * dy } else { 1.0 + 0.08 * dy };
            base.map(|ch| (f32::from(ch) * lift).clamp(0.0, 255.0).round() as u8)
        })
        .collect()
}

/// High-clarity OKLCH jewel palette per semantic cluster (electric teal, sky, sapphire,
/// amethyst, rose-quartz, warm gold).
pub fn cluster_palette_color(slot: f32, palette: Palette) -> [u8; 3] {
    let (l, c) = if palette.is_light { (0.50, 0.135) } else { (0.80, 0.140) };
    let hue_deg = (165.0 + slot.fract() * 210.0) % 360.0;
    oklch_to_rgb(l, c, hue_deg.to_radians())
}

fn cluster_node_colors(graph: &Graph, cluster_colors: &[[u8; 3]], is_light: bool) -> Vec<[u8; 3]> {
    if graph.nodes.is_empty() {
        return Vec::new();
    }
    let bounds = Bounds::of(&graph.positions());
    let max_h = graph
        .nodes
        .iter()
        .map(|n| (n.position[1] - bounds.center[1]).abs())
        .fold(1e-6f32, f32::max);
    graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let base = graph
                .node_cluster
                .get(i)
                .and_then(|&cid| cluster_colors.get(cid))
                .copied()
                .unwrap_or([90, 209, 200]);
            let dy = (node.position[1] - bounds.center[1]) / max_h;
            let lift = if is_light { 1.0 - 0.08 * dy } else { 1.0 + 0.08 * dy };
            base.map(|ch| (f32::from(ch) * lift).clamp(0.0, 255.0).round() as u8)
        })
        .collect()
}

/// Editorial Age gradient: Warm Amber for earliest memories → crisp Teal for newest conversations.
fn age_colors(graph: &Graph, palette: Palette) -> Vec<[u8; 3]> {
    let (min, max) = graph.time_span;
    let span = (max - min).max(1.0);
    let lut: [[u8; 3]; 256] = std::array::from_fn(|i| age_gradient_color(i as f32 / 255.0, palette));
    graph
        .nodes
        .iter()
        .map(|node| {
            let t = ((node.create_time - min) / span).clamp(0.0, 1.0) as f32;
            lut[(t * 255.0).round() as usize]
        })
        .collect()
}

/// Public helper so the UI age legend matches the 3D nodes exactly (0.0 = oldest Amber, 1.0 = newest Teal).
pub fn age_gradient_color(t: f32, palette: Palette) -> [u8; 3] {
    dual_spectrum_color(1.0 - t.clamp(0.0, 1.0), palette)
}

/// Converts OKLCH (lightness `0..1`, chroma `0..~0.3`, hue in radians) to sRGB `[u8; 3]`.
pub fn oklch_to_rgb(l: f32, c: f32, h_rad: f32) -> [u8; 3] {
    let (sin_h, cos_h) = h_rad.sin_cos();
    let a = c * cos_h;
    let b = c * sin_h;

    let l_ = l + 0.396_337_78 * a + 0.215_803_76 * b;
    let m_ = l - 0.105_561_35 * a - 0.063_854_17 * b;
    let s_ = l - 0.089_484_18 * a - 1.291_485_5 * b;

    let l3 = l_ * l_ * l_;
    let m3 = m_ * m_ * m_;
    let s3 = s_ * s_ * s_;

    let lin_r = 4.076_741_7 * l3 - 3.307_711_6 * m3 + 0.230_969_94 * s3;
    let lin_g = -1.268_438 * l3 + 2.609_757_4 * m3 - 0.341_319_4 * s3;
    let lin_b = -0.004_196_086_3 * l3 - 0.703_418_6 * m3 + 1.707_614_7 * s3;

    let to_srgb = |x: f32| -> u8 {
        let x = x.clamp(0.0, 1.0);
        let gamma = if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
        (gamma.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    [to_srgb(lin_r), to_srgb(lin_g), to_srgb(lin_b)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() < 1e-2 && (a[1] - b[1]).abs() < 1e-2
    }

    fn points() -> Vec<[f32; 3]> {
        vec![[-10.0, -2.0, 4.0], [14.0, 3.0, -1.0], [0.0, 9.0, 2.0], [2.0, -7.0, -8.0], [3.0, 1.0, 11.0]]
    }

    #[test]
    fn projection_matches_the_gpu_matrix() {
        let viewport = [1600.0, 900.0];
        let points = points();
        let bounds = Bounds::of(&points);
        let camera = Camera { target: [1.0, 0.5, -2.0], yaw: 0.8, pitch: 0.4, distance: 45.0, shift_px: 120.0 };
        let palette = Palette::of(ThemePreset::Obsidian);
        let matrix = Mat4::from_cols_array_2d(
            &camera
                .globals(
                    viewport,
                    1.0,
                    1.0,
                    bounds,
                    ThemeColors::from_palette(palette),
                    0.0,
                    0.0,
                    BackdropStyle::Minimal,
                    NodeStyle::Starlight,
                    [1.0, 0.0, 1.0, 0.0],
                )
                .view_proj,
        );
        for p in points {
            let clip = matrix * Vec3::from(p).extend(1.0);
            let ndc = clip.truncate() / clip.w;
            assert!((0.0..=1.0).contains(&ndc.z), "{p:?} lies inside the depth range");
            let from_gpu = [(ndc.x + 1.0) / 2.0 * viewport[0], (1.0 - ndc.y) / 2.0 * viewport[1]];
            let projected = camera.project(p, viewport).unwrap();
            assert!(close(from_gpu, projected.screen), "{from_gpu:?} vs {:?}", projected.screen);
            assert!((projected.depth - clip.w).abs() < 1e-3);
        }
    }

    #[test]
    fn fit_keeps_the_whole_structure_beside_the_panels_at_any_angle() {
        let viewport = [1920.0, 1080.0];
        let points = points();
        let bounds = Bounds::of(&points);
        let insets = [350.0, 410.0];
        for (yaw, pitch) in [(0.0, 0.0), (1.2, 0.5), (-2.5, -1.3)] {
            let camera = Camera::fit(bounds, viewport, insets, yaw, pitch);
            for p in &points {
                let [x, y] = camera.project(*p, viewport).unwrap().screen;
                assert!(x >= insets[0] && x <= viewport[0] - insets[1], "x {x} at yaw {yaw}");
                assert!((0.0..=viewport[1]).contains(&y), "y {y} at pitch {pitch}");
            }
        }
    }

    #[test]
    fn zoom_and_pan_keep_the_grabbed_point_under_the_pointer() {
        let viewport = [1280.0, 720.0];
        let mut camera = Camera { target: [0.0, 0.0, 0.0], yaw: 0.6, pitch: 0.3, distance: 30.0, shift_px: 40.0 };
        let cursor = [300.0, 500.0];
        let grabbed = camera.on_target_plane(cursor, viewport);
        camera.zoom_around(cursor, 1.8, viewport);
        assert!(close(camera.project(grabbed.into(), viewport).unwrap().screen, cursor));

        let before = camera.project(grabbed.into(), viewport).unwrap().screen;
        camera.pan([25.0, -40.0], viewport);
        let after = camera.project(grabbed.into(), viewport).unwrap().screen;
        assert!(close([after[0] - before[0], after[1] - before[1]], [25.0, -40.0]), "pan follows the pointer");
    }

    #[test]
    fn orbit_around_keeps_pivot_stationary_on_screen() {
        let viewport = [1280.0, 720.0];
        let mut camera = Camera { target: [1.5, -0.5, 2.0], yaw: 0.4, pitch: 0.25, distance: 24.0, shift_px: 30.0 };
        let pivot = [5.0, 2.0, -3.0];
        let before = camera.project(pivot, viewport).unwrap();
        let before_dist = (camera.eye() - Vec3::from(pivot)).length();

        camera.orbit_around(pivot, 0.75, -0.35);

        let after = camera.project(pivot, viewport).unwrap();
        let after_dist = (camera.eye() - Vec3::from(pivot)).length();
        assert!(close(before.screen, after.screen), "{:?} vs {:?}", before.screen, after.screen);
        assert!((before.depth - after.depth).abs() < 1e-2);
        assert!((before_dist - after_dist).abs() < 1e-3);
    }

    #[test]
    fn oklch_produces_valid_srgb_extremes_and_midtones() {
        assert_eq!(oklch_to_rgb(0.0, 0.0, 0.0), [0, 0, 0]);
        assert_eq!(oklch_to_rgb(1.0, 0.0, 0.0), [255, 255, 255]);
        let cyan = oklch_to_rgb(0.8, 0.13, 195.0f32.to_radians());
        assert!(cyan[2] > cyan[0] && cyan[1] > cyan[0]);
    }

    #[test]
    fn static_filter_dimmed_nodes_stay_dimmed_and_focus_edges_are_decoupled() {
        use crate::database::sqlite;
        use crate::importer::parser::{Conversation, Message};
        let mut conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, create_time REAL NOT NULL,
             update_time REAL NOT NULL, content_hash BLOB NOT NULL, x REAL, y REAL, z REAL) STRICT;
             CREATE TABLE messages (conversation_id TEXT NOT NULL, seq INTEGER NOT NULL, role TEXT NOT NULL,
             create_time REAL, text TEXT NOT NULL, PRIMARY KEY (conversation_id, seq)) STRICT, WITHOUT ROWID;
             CREATE VIRTUAL TABLE messages_fts USING fts5(conversation_id UNINDEXED, title, body);
             CREATE TABLE segments (conversation_id TEXT NOT NULL, seq INTEGER NOT NULL, text TEXT NOT NULL,
             tokens INTEGER NOT NULL, embedding BLOB, PRIMARY KEY (conversation_id, seq)) STRICT;
             CREATE TABLE edges (source TEXT NOT NULL, target TEXT NOT NULL, similarity REAL NOT NULL,
             PRIMARY KEY (source, target)) STRICT, WITHOUT ROWID;
             CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT, WITHOUT ROWID;",
        )
        .unwrap();
        for i in 0..6 {
            let conv = Conversation {
                id: format!("c{i}"),
                title: format!("Topic {i}"),
                create_time: 1000.0 + i as f64 * 100.0,
                update_time: 1000.0 + i as f64 * 100.0,
                messages: vec![Message { role: "user".into(), create_time: None, text: "hi".into() }],
            };
            sqlite::upsert_conversation(&conn, &conv, &[i as u8]).unwrap();
        }
        let pos: Vec<(&str, [f64; 3])> = [
            ("c0", [0.0, 0.0, 0.0]),
            ("c1", [1.0, 0.0, 0.0]),
            ("c2", [2.0, 0.0, 0.0]),
            ("c3", [10.0, 0.0, 0.0]),
            ("c4", [11.0, 0.0, 0.0]),
            ("c5", [12.0, 0.0, 0.0]),
        ]
        .into_iter()
        .collect();
        let edges = [("c0", "c1", 0.95), ("c1", "c2", 0.92), ("c3", "c4", 0.94), ("c4", "c5", 0.91), ("c0", "c3", 0.60)];
        sqlite::replace_graph(&mut conn, &edges, &pos).unwrap();

        let graph = Graph::load(&conn).unwrap();
        // Edges must be sorted descending by similarity for O(log E) prefix slicing.
        assert!(graph.edges.windows(2).all(|w| w[0].similarity >= w[1].similarity));

        let settings = Settings { link_share: 1.0, ..Settings::default() };
        let mut cache = None;
        let cache_ref = SceneCache::update(&mut cache, &graph, &settings);

        // Static time filter with NO hover focus: filtered-out nodes MUST have emphasis == 0.0 (never -1.0!)
        // so `dim_blend = 0.0` never pops them back to 100% opaque.
        let static_hl = Highlight { focus: None, search: None, cluster: None, time_window: Some((1000.0, 1250.0)) };
        let (base_edges, visible) = build_base_edges(&graph, cache_ref, &settings, &static_hl);
        assert_eq!(visible, 2); // only c0-c1 and c1-c2 are inside 1000..=1250
        assert_eq!(base_edges.len(), 2);
        let static_scene = build_interactive_scene(&graph, cache_ref, &settings, &static_hl, visible);
        assert_eq!(static_scene.solid, 3);
        assert!(static_scene.focus_edges.is_empty());
        assert!(static_scene.nodes[3..].iter().all(|n| n.emphasis == 0.0));

        // Focus hover with NO static filter: non-neighbor dimmed nodes get emphasis == -1.0
        // (smoothly animated by `dim_blend`) and `focus_edges` holds only edges touching focus.
        let focus_hl = Highlight { focus: Some(0), search: None, cluster: None, time_window: None };
        let focus_scene = build_interactive_scene(&graph, cache_ref, &settings, &focus_hl, graph.edges.len());
        assert_eq!(focus_scene.focus_edges.len(), 2); // c0-c1 and c0-c3
        assert!(focus_scene.focus_edges.iter().all(|e| e.pulse_seed >= 10.0));
        let solid = focus_scene.solid as usize;
        assert!(focus_scene.nodes[solid..].iter().all(|n| n.emphasis == -1.0));
    }
}
