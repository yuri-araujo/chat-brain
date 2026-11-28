//! GPU rendering of the graph with `wgpu`: signature Teal → Warm Amber dual-tone spectrum
//! and muted editorial OKLCH palettes, cached base scene geometry, and 3D orbit camera.

pub mod gpu;
pub mod jelly;

use std::f32::consts::{PI, TAU};
use std::time::Instant;

use glam::{Mat4, Quat, Vec3};

use crate::graph::Graph;
use crate::settings::{
    AccentPreset, BackdropStyle, BrainStructure, ColorMode, ColorPalette, MAX_PITCH, MergeScope, NodeStyle, Settings,
    ThemePreset,
};
use crate::ui::theme::{self, Palette};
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

    /// Projects a 3D metaball lobe `(center, radius)` softly so flying close to or inside a
    /// cluster smoothly attenuates without popping or dividing by zero.
    /// Returns `(screen_px, effective_depth, radius_px, near_fade)`.
    #[inline]
    pub fn project_lobe(&self, center: [f32; 3], radius: f32) -> Option<([f32; 2], f32, f32, f32)> {
        let d = Vec3::from(center) - self.eye;
        let depth = -d.dot(self.back);
        if depth <= -radius * 0.85 {
            return None;
        }
        let soft_near = (radius * 0.55).max(self.min_depth);
        let eff_depth = depth.max(soft_near);
        let near_fade = if depth < soft_near {
            ((depth + radius * 0.85) / (soft_near + radius * 0.85)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let inv_depth = self.focal / eff_depth;
        let screen = [self.cx + d.dot(self.right) * inv_depth, self.cy - d.dot(self.up) * inv_depth];
        Some((screen, eff_depth, radius * inv_depth, near_fade))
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

/// Current local calendar day index (`days since 1970-01-01` in the user's local timezone).
pub fn current_local_day(local_offset_secs: i64) -> i64 {
    let now_utc = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    (now_utc + local_offset_secs).div_euclid(86_400)
}

/// `[start_utc, end_utc)` unix timestamp window covering the user's current local calendar day.
pub fn today_local_window(local_offset_secs: i64) -> (f64, f64) {
    let start_local = current_local_day(local_offset_secs) * 86_400;
    let start_utc = (start_local - local_offset_secs) as f64;
    (start_utc, start_utc + 86_400.0)
}

/// What to emphasize or filter; everything else dims while any filter/focus is active.
pub struct Highlight<'a> {
    pub focus: Option<usize>,
    pub search: Option<&'a [bool]>,
    pub cluster: Option<usize>,
    /// Inclusive `[min, max]` unix timestamp filter; nodes outside dim and hide edges.
    pub time_window: Option<(f64, f64)>,
    /// Organic chronological growth replay `(cutoff_unix, feather_secs)`: nodes bud smoothly into
    /// their 3D positions and filaments physically extend outward from older thoughts.
    pub replay: Option<(f64, f64)>,
    /// Optional `[start_utc, end_utc)` window for highlighting conversations created today.
    pub highlight_today: Option<(f64, f64)>,
}

/// Layered cache for non-hover scene attributes:
/// - Colors only rebuild when `color_mode`, `color_palette`, `theme`, `accent`, or `structure`
///   changes, and smoothly cross-fade on interactive updates instead of snapping in 1 frame.
/// - Edge cutoff / node degrees / hubs only rebuild when `link_share` changes (using the
///   pre-sorted descending edge prefix in O(visible_edges) instead of scanning all edges).
/// - Scaled radii only multiply by `node_scale` without touching edges or colors.
pub struct SceneCache {
    color_key: (ColorMode, ColorPalette, ThemePreset, AccentPreset, BrainStructure, u32, MergeScope),
    link_share_bits: u32,
    node_scale_bits: u32,
    pub threshold: f32,
    /// Leading slice length in `Graph::edges` (sorted descending) with `similarity >= threshold`.
    pub visible_count: usize,
    /// Live displayed sRGB colors (smoothly interpolated from `from_colors` → `target_colors`).
    pub colors: Vec<[u8; 3]>,
    from_colors: Vec<[u8; 3]>,
    target_colors: Vec<[u8; 3]>,
    color_blend: f32,
    color_duration: f32,
    last_color_step: Option<Instant>,
    pub cluster_colors: Vec<[u8; 3]>,
    base_radii: Vec<f32>,
    pub radii: Vec<f32>,
    /// Top-degree hub flag per node (renders a delicate concentric reticle ring).
    pub is_hub: Vec<bool>,
}

impl SceneCache {
    pub fn update<'a>(
        cache: &'a mut Option<Self>,
        graph: &Graph,
        color_positions: &[[f32; 3]],
        settings: &Settings,
    ) -> &'a Self {
        let color_key = (
            settings.color_mode,
            settings.color_palette,
            settings.theme,
            settings.accent,
            settings.structure,
            settings.concept_merge_count,
            settings.merge_scope,
        );
        let link_bits = settings.link_share.to_bits();
        let scale_bits = settings.node_scale.to_bits();

        match cache {
            None => {
                let (colors, cluster_colors) = compute_colors(graph, color_positions, settings);
                let (threshold, visible_count, base_radii, is_hub) = compute_topology(graph, settings.link_share);
                let radii = base_radii.iter().map(|&r| r * settings.node_scale).collect();
                *cache = Some(Self {
                    color_key,
                    link_share_bits: link_bits,
                    node_scale_bits: scale_bits,
                    threshold,
                    visible_count,
                    from_colors: colors.clone(),
                    target_colors: colors.clone(),
                    colors,
                    color_blend: 1.0,
                    color_duration: 0.42,
                    last_color_step: None,
                    cluster_colors,
                    base_radii,
                    radii,
                    is_hub,
                });
            }
            Some(c) => {
                if c.color_key != color_key {
                    let structure_changed = c.color_key.4 != color_key.4;
                    let (new_colors, cluster_colors) = compute_colors(graph, color_positions, settings);
                    c.cluster_colors = cluster_colors;
                    c.color_key = color_key;
                    if settings.performance_mode || c.colors.len() != new_colors.len() {
                        c.from_colors = new_colors.clone();
                        c.target_colors = new_colors.clone();
                        c.colors = new_colors;
                        c.color_blend = 1.0;
                        c.last_color_step = None;
                    } else {
                        c.from_colors.clone_from(&c.colors);
                        c.target_colors = new_colors;
                        c.color_blend = 0.0;
                        // Sync color transition nicely with the 1.25s structure morph when reshaping.
                        c.color_duration = if structure_changed { 0.85 } else { 0.42 };
                        c.last_color_step = Some(Instant::now());
                    }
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

    /// Advances smooth per-node color cross-fading; returns `true` when colors changed this frame.
    pub fn step_color_blend(&mut self, perf_mode: bool, now: Instant) -> bool {
        if self.color_blend >= 1.0 {
            return false;
        }
        if perf_mode || self.from_colors.len() != self.target_colors.len() {
            self.color_blend = 1.0;
            self.last_color_step = None;
            self.colors.clone_from(&self.target_colors);
            return true;
        }
        let dt = self.last_color_step.map_or(1.0 / 60.0, |t| (now - t).as_secs_f32().min(0.05));
        self.color_blend = (self.color_blend + dt / self.color_duration.max(0.05)).min(1.0);
        let p = self.color_blend;
        let eased = 1.0 - (1.0 - p).powi(3);
        for ((dst, &a), &b) in self.colors.iter_mut().zip(&self.from_colors).zip(&self.target_colors) {
            *dst = blend_rgb(a, b, eased);
        }
        self.last_color_step = (self.color_blend < 1.0).then_some(now);
        true
    }

    pub fn is_color_blending(&self) -> bool {
        self.color_blend < 1.0
    }
}

fn compute_colors(graph: &Graph, color_positions: &[[f32; 3]], settings: &Settings) -> (Vec<[u8; 3]>, Vec<[u8; 3]>) {
    let palette = Palette::resolved(settings.theme, settings.accent);
    let stops = palette_stops(settings.color_palette, settings.theme, settings.accent);
    let cluster_colors: Vec<[u8; 3]> = graph
        .clusters
        .iter()
        .map(|c| cluster_palette_color(c.hue_slot, &stops, settings.color_palette, palette.is_light))
        .collect();
    let colors = match settings.color_mode {
        ColorMode::Spectrum => spectrum_colors(color_positions, &stops, palette.is_light),
        ColorMode::Cluster => cluster_node_colors(graph, color_positions, &cluster_colors, palette.is_light),
        ColorMode::Age => age_colors(graph, &stops),
        ColorMode::HubHeat => hub_heat_colors(graph, &stops),
        ColorMode::TimeOfDay => time_of_day_colors(graph, &stops),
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
    /// Per-node base sRGB color, matching the active color mode & palette.
    pub node_colors: Vec<[u8; 3]>,
    /// Per-cluster display color, matching the rendered nodes.
    pub cluster_colors: Vec<[u8; 3]>,
    pub visible_edges: usize,
}

/// Computes a node's smooth chronological birth progress (`0.0..=1.0`) and its animated 3D position
/// during Timeline Replay. Newly born memories glide out from their strongest earlier semantic
/// neighbor (or bloom gently outward from the structure center when seeding a new topic).
#[inline]
pub(crate) fn replay_node_motion(graph: &Graph, center: [f32; 3], i: usize, cutoff: f64, feather: f64) -> (f32, [f32; 3]) {
    let age = cutoff - graph.nodes[i].create_time;
    if age <= 0.0 {
        return (0.0, graph.nodes[i].position);
    }
    let pos = graph.nodes[i].position;
    if age >= feather {
        return (1.0, pos);
    }
    let raw = (age / feather.max(1e-6)).clamp(0.0, 1.0) as f32;
    // Quintic smootherstep for silky acceleration out of the parent and soft settle into the shape.
    let eased = raw * raw * raw * (raw * (raw * 6.0 - 15.0) + 10.0);
    let origin = if let Some(parent) = graph.replay_parent.get(i).copied().flatten() {
        let pp = graph.nodes[parent].position;
        // Start slightly along the vector from the older semantic parent so memories visibly bud outward.
        [pp[0] + (pos[0] - pp[0]) * 0.28, pp[1] + (pos[1] - pp[1]) * 0.28, pp[2] + (pos[2] - pp[2]) * 0.28]
    } else {
        // Seed node with no older neighbor blooms gently outward from inside the brain core.
        [
            center[0] + (pos[0] - center[0]) * 0.62,
            center[1] + (pos[1] - center[1]) * 0.62,
            center[2] + (pos[2] - center[2]) * 0.62,
        ]
    };
    let cur = [
        origin[0] + (pos[0] - origin[0]) * eased,
        origin[1] + (pos[1] - origin[1]) * eased,
        origin[2] + (pos[2] - origin[2]) * eased,
    ];
    (raw, cur)
}

/// Builds the static/filtered base edge buffer (uploaded ONLY when links, brightness, theme,
/// color mode, or static filters change — NEVER touched on hover/unhover/selection!).
pub fn build_base_edges(
    graph: &Graph,
    cache: &SceneCache,
    settings: &Settings,
    highlight: &Highlight,
    center: [f32; 3],
) -> (Vec<EdgeInstance>, usize) {
    let n = graph.nodes.len();
    let palette = Palette::resolved(settings.theme, settings.accent);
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

    let replay_nodes: Option<Vec<(f32, [f32; 3])>> = highlight.replay.map(|(cutoff, feather)| {
        (0..n).map(|i| replay_node_motion(graph, center, i, cutoff, feather)).collect()
    });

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

    let any_today_edge = highlight.highlight_today.is_some_and(|(lo, hi)| {
        graph.nodes.iter().any(|node| node.create_time >= lo && node.create_time < hi)
    });

    for e in visible_slice {
        let (a, b) = (e.a as usize, e.b as usize);
        if highlight.time_window.is_some() && (!time_active(a) || !time_active(b)) {
            continue;
        }

        let (pos_a, pos_b, birth_fade) = if let Some(ref rn) = replay_nodes {
            let (ba, pa) = rn[a];
            let (bb, pb) = rn[b];
            if ba <= 0.001 || bb <= 0.001 {
                continue;
            }
            let min_b = ba.min(bb);
            if min_b >= 0.999 {
                (pa, pb, 1.0f32)
            } else {
                // Grow the filament physically outward from the older memory toward the newly emerging one.
                let grow = 1.0 - (1.0 - min_b).powi(3);
                if graph.nodes[a].create_time <= graph.nodes[b].create_time {
                    let tip = [pa[0] + (pb[0] - pa[0]) * grow, pa[1] + (pb[1] - pa[1]) * grow, pa[2] + (pb[2] - pa[2]) * grow];
                    (pa, tip, grow)
                } else {
                    let tip = [pb[0] + (pa[0] - pb[0]) * grow, pb[1] + (pa[1] - pb[1]) * grow, pb[2] + (pa[2] - pb[2]) * grow];
                    (tip, pb, grow)
                }
            }
        } else {
            (graph.nodes[a].position, graph.nodes[b].position, 1.0)
        };

        drawn_edges += 1;
        let strength = ((e.similarity - cache.threshold) / range).clamp(0.0, 1.0);
        let seed = edge_pulse_seed(e.a, e.b);

        let (mut alpha_f, pulse_seed) = if has_static_filter {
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

        let touches_today = highlight.highlight_today.is_some_and(|(lo, hi)| {
            let ta = graph.nodes[a].create_time;
            let tb = graph.nodes[b].create_time;
            (ta >= lo && ta < hi) || (tb >= lo && tb < hi)
        });
        let mut width = 0.75 + 0.55 * strength;
        let mut ca = cache.colors[a];
        let mut cb = cache.colors[b];
        if touches_today && pulse_seed < 1.5 {
            alpha_f = (alpha_f * 1.75).clamp(0.32, 0.86);
            width = 1.15 + 0.62 * strength;
            let lift = |c: [u8; 3]| {
                let hi = highlight_rgb(c, palette.is_light);
                if palette.is_light { hi } else { blend_rgb(hi, [255, 253, 245], 0.25) }
            };
            ca = lift(ca);
            cb = lift(cb);
        } else if any_today_edge && pulse_seed < 1.5 {
            alpha_f *= 0.62;
        }

        let alpha = ((alpha_f * birth_fade).clamp(0.0, 1.0) * 255.0) as u8;
        edges.push(EdgeInstance {
            a: pos_a,
            b: pos_b,
            color_a: [ca[0], ca[1], ca[2], alpha],
            color_b: [cb[0], cb[1], cb[2], alpha],
            width,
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
    center: [f32; 3],
) -> Scene {
    let n = graph.nodes.len();
    let palette = Palette::resolved(settings.theme, settings.accent);
    let focus_rgb = highlight
        .focus
        .and_then(|i| cache.colors.get(i).copied())
        .map(|base| highlight_rgb(base, palette.is_light))
        .unwrap_or(palette.teal_rgb);

    let replay_nodes: Option<Vec<(f32, [f32; 3])>> = highlight.replay.map(|(cutoff, feather)| {
        (0..n).map(|i| replay_node_motion(graph, center, i, cutoff, feather)).collect()
    });
    let node_pos = |i: usize| -> [f32; 3] {
        replay_nodes.as_ref().map_or(graph.nodes[i].position, |rn| rn[i].1)
    };
    let replay_birth = |i: usize| -> f32 {
        replay_nodes.as_ref().map_or(1.0, |rn| rn[i].0)
    };

    let time_active = |i: usize| -> bool {
        if let Some(ref rn) = replay_nodes {
            return rn[i].0 > 0.001;
        }
        highlight.time_window.is_none_or(|(lo, hi)| {
            let t = graph.nodes[i].create_time;
            t >= lo && t <= hi
        })
    };

    let has_static_filter = highlight.search.is_some()
        || highlight.cluster.is_some()
        || highlight.time_window.is_some()
        || highlight.replay.is_some();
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
            let other_hi = highlight_rgb(cache.colors[other], palette.is_light);
            let other_tint = blend_rgb(focus_rgb, other_hi, 0.55);
            let seed = edge_pulse_seed(focus.min(other) as u32, focus.max(other) as u32);
            focus_edges.push(EdgeInstance {
                a: node_pos(focus),
                b: node_pos(other),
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
                return time_active(i);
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

    let is_today = |i: usize| -> bool {
        highlight.highlight_today.is_some_and(|(lo, hi)| {
            let t = graph.nodes[i].create_time;
            t >= lo && t < hi
        })
    };
    let any_today_lit =
        highlight.highlight_today.is_some() && (0..n).any(|i| is_today(i) && is_lit(i));

    let instance = |i: usize, alpha: u8, emphasis: f32, rad_scale: f32, rgb_override: Option<[u8; 3]>| {
        let birth = replay_birth(i);
        let base_rgb = rgb_override.unwrap_or(cache.colors[i]);
        let scaled_r = cache.radii[i] * rad_scale;
        if birth < 0.999 && replay_nodes.is_some() {
            // Smooth luminous emergence: scales from 0.25 -> subtle 1.32x spark overshoot -> 1.0x.
            let ease = 1.0 - (1.0 - birth).powi(3);
            let spark = (birth * PI).sin();
            let rad_mul = 0.25 + 0.75 * ease + 0.34 * spark;
            let hi = highlight_rgb(base_rgb, palette.is_light);
            let [r, g, b] = blend_rgb(base_rgb, hi, (spark * 0.75).clamp(0.0, 1.0));
            let a = (f32::from(alpha) * ease).round().clamp(0.0, 255.0) as u8;
            let emp = if emphasis < 0.0 { emphasis } else { emphasis.max(0.32 * spark) };
            NodeInstance { position: node_pos(i), radius: scaled_r * rad_mul, color: [r, g, b, a], emphasis: emp }
        } else {
            let [r, g, b] = base_rgb;
            NodeInstance { position: node_pos(i), radius: scaled_r, color: [r, g, b, alpha], emphasis }
        }
    };

    let mut nodes = Vec::with_capacity(n);
    for (i, &is_neighbor) in neighbor_of_focus.iter().enumerate() {
        if is_lit(i) && Some(i) != highlight.focus {
            let today = is_today(i);
            let emp = if today {
                1.5
            } else if is_neighbor {
                0.45
            } else if cache.is_hub[i] && (has_focus || !any_today_lit) {
                0.25
            } else {
                0.0
            };
            let (rad_scale, rgb_override) = if today {
                let hi = highlight_rgb(cache.colors[i], palette.is_light);
                let bright = if palette.is_light { hi } else { blend_rgb(hi, [255, 253, 245], 0.30) };
                (1.60, Some(bright))
            } else if any_today_lit && !has_focus {
                (1.0, Some(blend_rgb(cache.colors[i], palette.bg, 0.42)))
            } else {
                (1.0, None)
            };
            nodes.push(instance(i, 255, emp, rad_scale, rgb_override));
        }
    }
    if let Some(focus) = highlight.focus
        && time_active(focus)
    {
        let today = is_today(focus);
        let [r, g, b] = if today && !palette.is_light {
            blend_rgb(focus_rgb, [255, 253, 245], 0.30)
        } else {
            focus_rgb
        };
        nodes.push(NodeInstance {
            position: node_pos(focus),
            radius: cache.radii[focus] * if today { 1.60 } else { 1.45 },
            color: [r, g, b, 255],
            emphasis: if today { 1.5 } else { 1.0 },
        });
    }
    let solid = nodes.len() as u32;
    let dim_alpha = if palette.is_light { 58 } else { 38 };
    for (i, &is_static_lit) in static_lit.iter().enumerate() {
        if !is_lit(i) {
            // During Replay, hide unborn future nodes completely so the brain grows cleanly from empty space.
            if replay_nodes.is_some() && replay_birth(i) <= 0.001 {
                continue;
            }
            // Focus-only dimmed nodes (`is_static_lit == true`) get `-1.0` so the shader smoothly
            // fades them in/out with `dim_blend`; static-filter-dimmed nodes keep `0.0` (always dim).
            let emp = if has_focus && is_static_lit { -1.0 } else { 0.0 };
            nodes.push(instance(i, dim_alpha, emp, 1.0, None));
        }
    }

    Scene {
        nodes,
        solid,
        focus_edges,
        radii: cache.radii.clone(),
        node_colors: cache.colors.clone(),
        cluster_colors: cache.cluster_colors.clone(),
        visible_edges,
    }
}

/// Derives a vivid, luminous hover/focus highlight directly from a node's own hue in OKLCH:
/// lifts lightness & chroma on dark themes, deepens & saturates for crisp ink contrast on light themes.
pub fn highlight_rgb(base: [u8; 3], is_light: bool) -> [u8; 3] {
    let (l, c, h) = rgb_to_oklch(base);
    if is_light {
        let next_l = (l - 0.08).clamp(0.30, 0.54);
        let next_c = (c * 1.28).clamp(0.11, 0.24);
        oklch_to_rgb(next_l, next_c, h)
    } else {
        let next_l = (l + 0.11).clamp(0.76, 0.94);
        let next_c = (c * 1.22).clamp(0.11, 0.24);
        oklch_to_rgb(next_l, next_c, h)
    }
}

fn edge_pulse_seed(a: u32, b: u32) -> f32 {
    let mut x = a.wrapping_mul(0x9e37_79b1) ^ b.wrapping_mul(0x85eb_ca77);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    (x & 0x00ff_ffff) as f32 / 16_777_216.0
}

pub(crate) fn blend_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    [0, 1, 2].map(|k| (f32::from(a[k]) * (1.0 - t) + f32::from(b[k]) * t).round() as u8)
}

/// Returns the curated sRGB color stops for `color_palette`, adapted cleanly for light vs. dark themes.
pub fn palette_stops(color_palette: ColorPalette, theme_preset: ThemePreset, accent: AccentPreset) -> Vec<[u8; 3]> {
    let pal = Palette::resolved(theme_preset, accent);
    let light = pal.is_light;
    match color_palette {
        ColorPalette::ThemeMulti => theme::theme_multi_accents(theme_preset).to_vec(),
        ColorPalette::ThemeDual => vec![pal.teal_rgb, pal.amber_rgb],
        ColorPalette::Prismatic => {
            if light {
                vec![[14, 146, 132], [34, 108, 206], [122, 70, 204], [194, 54, 132], [208, 86, 56], [192, 132, 22]]
            } else {
                vec![[74, 218, 200], [98, 174, 250], [176, 134, 252], [242, 114, 184], [252, 138, 116], [248, 202, 108]]
            }
        }
        ColorPalette::Aurora => {
            if light {
                vec![[26, 152, 102], [22, 138, 174], [72, 88, 198], [146, 68, 194], [196, 66, 118]]
            } else {
                vec![[82, 224, 162], [88, 212, 240], [124, 142, 250], [198, 126, 246], [246, 126, 174]]
            }
        }
        ColorPalette::Nebula => {
            if light {
                vec![[64, 78, 192], [132, 58, 176], [194, 48, 82], [206, 98, 42], [188, 136, 24]]
            } else {
                vec![[112, 128, 246], [178, 106, 226], [238, 92, 128], [248, 146, 92], [250, 212, 122]]
            }
        }
        ColorPalette::Botanical => {
            if light {
                vec![[76, 136, 68], [34, 142, 108], [34, 132, 152], [182, 132, 34], [192, 84, 58]]
            } else {
                vec![[132, 206, 124], [92, 210, 168], [92, 198, 214], [232, 188, 104], [234, 130, 102]]
            }
        }
        ColorPalette::Cyber => {
            if light {
                vec![[12, 148, 168], [40, 92, 212], [120, 56, 206], [204, 44, 140], [198, 122, 24]]
            } else {
                vec![[68, 232, 244], [94, 148, 255], [172, 110, 255], [255, 102, 196], [255, 196, 96]]
            }
        }
    }
}

/// Smooth perceptual OKLCH interpolation between two sRGB colors with chroma preservation.
fn oklch_lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let (l0, c0, h0) = rgb_to_oklch(a);
    let (l1, c1, h1) = rgb_to_oklch(b);
    let mut dh = (h1 - h0).rem_euclid(TAU);
    if dh > PI {
        dh -= TAU;
    }
    let l = l0 + (l1 - l0) * t;
    let arch = 4.0 * t * (1.0 - t);
    let c_lin = c0 + (c1 - c0) * t;
    let c_min = c0.min(c1).max(0.08);
    let c = c_lin.max(c_min * (0.85 + 0.22 * arch));
    let h = h0 + dh * t;
    oklch_to_rgb(l, c, h)
}

/// Smoothly samples a multi-stop palette in OKLCH; when `cyclic` is true, wraps seamlessly
/// from the last stop back to the first stop with zero seam.
pub fn multi_stop_oklch(t: f32, stops: &[[u8; 3]], cyclic: bool) -> [u8; 3] {
    if stops.is_empty() {
        return [90, 209, 200];
    }
    if stops.len() == 1 {
        return stops[0];
    }
    if cyclic {
        let u = t.rem_euclid(1.0);
        let scaled = u * stops.len() as f32;
        let idx = (scaled.floor() as usize) % stops.len();
        let next = (idx + 1) % stops.len();
        oklch_lerp_rgb(stops[idx], stops[next], scaled.fract())
    } else {
        let u = t.clamp(0.0, 1.0);
        let spans = (stops.len() - 1) as f32;
        let scaled = u * spans;
        let idx = (scaled.floor() as usize).min(stops.len() - 2);
        let frac = (scaled - idx as f32).clamp(0.0, 1.0);
        oklch_lerp_rgb(stops[idx], stops[idx + 1], frac)
    }
}

/// Public helper so UI color legends match the 3D nodes across every mode and palette.
pub fn legend_color(
    mode: ColorMode,
    color_palette: ColorPalette,
    theme_preset: ThemePreset,
    accent: AccentPreset,
    t: f32,
) -> [u8; 3] {
    let stops = palette_stops(color_palette, theme_preset, accent);
    let is_light = Palette::of(theme_preset).is_light;
    match mode {
        ColorMode::Spectrum => multi_stop_oklch(t, &stops, true),
        ColorMode::Cluster => cluster_palette_color(t, &stops, color_palette, is_light),
        ColorMode::Age => multi_stop_oklch(t, &stops, false),
        ColorMode::HubHeat => multi_stop_oklch(t, &stops, false),
        ColorMode::TimeOfDay => multi_stop_oklch(t, &stops, true),
    }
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

/// True 3D angular + radial spectrum across the brain manifold: azimuth sweeps smoothly around
/// the active multi-stop OKLCH palette, while elevation and radial depth add sculptural shading.
fn spectrum_colors(positions: &[[f32; 3]], stops: &[[u8; 3]], is_light: bool) -> Vec<[u8; 3]> {
    if positions.is_empty() {
        return Vec::new();
    }
    let bounds = Bounds::of(positions);
    let r = bounds.radius.max(1e-3);
    let lut: [[u8; 3]; 256] = std::array::from_fn(|i| multi_stop_oklch(i as f32 / 255.0, stops, true));
    positions
        .iter()
        .map(|p| {
            let dx = (p[0] - bounds.center[0]) / r;
            let dy = (p[1] - bounds.center[1]) / r;
            let dz = (p[2] - bounds.center[2]) / r;
            let rad = (dx * dx + dy * dy + dz * dz).sqrt().clamp(0.0, 1.2);
            // Smooth cyclic azimuth with a gentle vertical & radial harmonic twist so distinct
            // 3D regions, lobes, and spiral arms each carry an unmistakable chromatic identity.
            let azimuth = dz.atan2(dx) / TAU + 0.5;
            let t = (azimuth + 0.10 * dy + 0.06 * rad).rem_euclid(1.0);
            let base = lut[((t * 255.0).round() as usize).min(255)];
            let depth_mod = 0.09 * dy + 0.07 * (0.55 - rad);
            let lift = if is_light { 1.0 - depth_mod } else { 1.0 + depth_mod };
            base.map(|ch| (f32::from(ch) * lift).clamp(0.0, 255.0).round() as u8)
        })
        .collect()
}

/// Distinct perceptual cluster color: uses the full 360° OKLCH wheel for `ThemeDual`, or
/// samples cyclically across the active multi-stop `ColorPalette`.
pub fn cluster_palette_color(slot: f32, stops: &[[u8; 3]], color_palette: ColorPalette, is_light: bool) -> [u8; 3] {
    if color_palette == ColorPalette::ThemeDual {
        let (l, c) = if is_light { (0.50, 0.145) } else { (0.80, 0.145) };
        let hue_deg = (165.0 + slot.fract() * 360.0) % 360.0;
        oklch_to_rgb(l, c, hue_deg.to_radians())
    } else {
        multi_stop_oklch(slot.fract(), stops, true)
    }
}

fn cluster_node_colors(
    graph: &Graph,
    positions: &[[f32; 3]],
    cluster_colors: &[[u8; 3]],
    is_light: bool,
) -> Vec<[u8; 3]> {
    if graph.nodes.is_empty() {
        return Vec::new();
    }
    let bounds = Bounds::of(positions);
    let max_h = positions
        .iter()
        .map(|p| (p[1] - bounds.center[1]).abs())
        .fold(1e-6f32, f32::max);
    let max_deg = (0..graph.nodes.len()).map(|i| graph.adjacency_of(i).len()).max().unwrap_or(1).max(1) as f32;
    positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let base = graph
                .node_cluster
                .get(i)
                .and_then(|&cid| cluster_colors.get(cid))
                .copied()
                .unwrap_or([90, 209, 200]);
            let dy = (p[1] - bounds.center[1]) / max_h;
            let deg_norm = (graph.adjacency_of(i).len() as f32 / max_deg).sqrt();
            let shade = 0.08 * dy + 0.06 * (deg_norm - 0.35);
            let lift = if is_light { 1.0 - shade } else { 1.0 + shade };
            base.map(|ch| (f32::from(ch) * lift).clamp(0.0, 255.0).round() as u8)
        })
        .collect()
}

/// Multi-stop chronological gradient from earliest conversations (`0.0`) to newest (`1.0`).
fn age_colors(graph: &Graph, stops: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let (min, max) = graph.time_span;
    let span = (max - min).max(1.0);
    let lut: [[u8; 3]; 256] = std::array::from_fn(|i| multi_stop_oklch(i as f32 / 255.0, stops, false));
    graph
        .nodes
        .iter()
        .map(|node| {
            let t = ((node.create_time - min) / span).clamp(0.0, 1.0) as f32;
            lut[(t * 255.0).round() as usize]
        })
        .collect()
}

/// Connectivity & Hub heat map: quiet niche conversations cool at stop 0, central dense hubs
/// burn bright at the hottest final stop.
fn hub_heat_colors(graph: &Graph, stops: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let n = graph.nodes.len();
    if n == 0 {
        return Vec::new();
    }
    let lut: [[u8; 3]; 256] = std::array::from_fn(|i| multi_stop_oklch(i as f32 / 255.0, stops, false));
    let degrees: Vec<usize> = (0..n).map(|i| graph.adjacency_of(i).len()).collect();
    let max_deg = degrees.iter().copied().max().unwrap_or(1).max(1) as f32;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| degrees[i]);
    let mut rank_t = vec![0.0f32; n];
    let denom = (n.saturating_sub(1)).max(1) as f32;
    for (rank, &idx) in order.iter().enumerate() {
        rank_t[idx] = rank as f32 / denom;
    }
    (0..n)
        .map(|i| {
            let rel = (degrees[i] as f32 / max_deg).sqrt();
            let t = (0.45 * rank_t[i] + 0.55 * rel).clamp(0.0, 1.0);
            lut[(t * 255.0).round() as usize]
        })
        .collect()
}

/// Cyclic 24-hour local-time coloring (00:00 midnight → 06:00 dawn → 12:00 midday → 18:00 dusk).
fn time_of_day_colors(graph: &Graph, stops: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let lut: [[u8; 3]; 256] = std::array::from_fn(|i| multi_stop_oklch(i as f32 / 255.0, stops, true));
    let offset = graph.local_utc_offset_secs as f64;
    graph
        .nodes
        .iter()
        .map(|node| {
            let local_sec = (node.create_time + offset).rem_euclid(86_400.0);
            let t = (local_sec / 86_400.0).clamp(0.0, 1.0) as f32;
            lut[((t * 255.0).round() as usize).min(255)]
        })
        .collect()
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
        let positions = graph.positions();
        let cache_ref = SceneCache::update(&mut cache, &graph, &positions, &settings);

        // Static time filter with NO hover focus: filtered-out nodes MUST have emphasis == 0.0 (never -1.0!)
        // so `dim_blend = 0.0` never pops them back to 100% opaque.
        let center = Bounds::of(&positions).center;
        let static_hl = Highlight {
            focus: None,
            search: None,
            cluster: None,
            time_window: Some((1000.0, 1250.0)),
            replay: None,
            highlight_today: None,
        };
        let (base_edges, visible) = build_base_edges(&graph, cache_ref, &settings, &static_hl, center);
        assert_eq!(visible, 2); // only c0-c1 and c1-c2 are inside 1000..=1250
        assert_eq!(base_edges.len(), 2);
        let static_scene = build_interactive_scene(&graph, cache_ref, &settings, &static_hl, visible, center);
        assert_eq!(static_scene.solid, 3);
        assert!(static_scene.focus_edges.is_empty());
        assert!(static_scene.nodes[3..].iter().all(|n| n.emphasis == 0.0));

        // Replay growth mode: mid-replay shows emerging nodes smoothly interpolating toward final positions
        // while hiding unborn future nodes.
        let replay_hl = Highlight {
            focus: None,
            search: None,
            cluster: None,
            time_window: None,
            replay: Some((1150.0, 100.0)),
            highlight_today: None,
        };
        let (replay_edges, replay_vis) = build_base_edges(&graph, cache_ref, &settings, &replay_hl, center);
        let replay_scene = build_interactive_scene(&graph, cache_ref, &settings, &replay_hl, replay_vis, center);
        assert_eq!(replay_scene.solid, 2); // c0 (1000) and c1 (1100) have emerged; c2..c5 are unborn
        assert_eq!(replay_scene.nodes.len(), 2);
        assert_eq!(replay_edges.len(), 1);
        assert!(replay_edges[0].b[0] < graph.nodes[1].position[0], "emerging edge stretches toward newly born node");

        // Today highlight: nodes inside the day window glow with beacon emphasis 1.5 and 1.6x radius.
        let today_hl = Highlight {
            focus: None,
            search: None,
            cluster: None,
            time_window: None,
            replay: None,
            highlight_today: Some((1450.0, 1600.0)),
        };
        let today_scene = build_interactive_scene(&graph, cache_ref, &settings, &today_hl, graph.edges.len(), center);
        assert_eq!(today_scene.nodes[5].emphasis, 1.5, "today's node c5 (t=1500) gets today beacon emphasis");
        assert!(today_scene.nodes[5].radius > cache_ref.radii[5] * 1.55);
        assert!(today_scene.nodes[0].emphasis < 0.5, "older node stays normal emphasis");

        // Focus hover with NO static filter: non-neighbor dimmed nodes get emphasis == -1.0
        // (smoothly animated by `dim_blend`) and `focus_edges` holds only edges touching focus.
        let focus_hl = Highlight {
            focus: Some(0),
            search: None,
            cluster: None,
            time_window: None,
            replay: None,
            highlight_today: None,
        };
        let focus_scene = build_interactive_scene(&graph, cache_ref, &settings, &focus_hl, graph.edges.len(), center);
        assert_eq!(focus_scene.focus_edges.len(), 2); // c0-c1 and c0-c3
        assert!(focus_scene.focus_edges.iter().all(|e| e.pulse_seed >= 10.0));
        let solid = focus_scene.solid as usize;
        assert!(focus_scene.nodes[solid..].iter().all(|n| n.emphasis == -1.0));

        // Every ColorMode × ColorPalette combination produces valid colors and multi-stop palettes
        // cover distinct hues across the manifold.
        for mode in ColorMode::ALL {
            for pal in ColorPalette::ALL {
                let s = Settings { color_mode: mode, color_palette: pal, ..settings.clone() };
                let c = SceneCache::update(&mut cache, &graph, &positions, &s);
                assert_eq!(c.colors.len(), graph.nodes.len());
                let sample_a = legend_color(mode, pal, s.theme, s.accent, 0.1);
                let sample_b = legend_color(mode, pal, s.theme, s.accent, 0.7);
                assert_ne!(sample_a, sample_b, "{mode:?} / {pal:?} legend should vary across range");
            }
        }
    }
}
