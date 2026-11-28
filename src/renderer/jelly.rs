//! Organic translucent metaball "jelly pools" wrapping semantic concepts or linked groups.
//!
//! Supports four swappable visualization modes (`JellyFilterMode`):
//! - `AllMerged`: wraps the exact `1..=max_concepts` Ward hierarchical concepts (`1` = one big
//!   jelly around everything, `2` = two macro-concepts, ..., `max` = all fine topics).
//! - `FocusOnly`: keeps the full map clean and blooms a jelly pool only for the hovered,
//!   selected, or topic/search-filtered group.
//! - `ActiveLinks`: wraps cohesive communities strictly over the Map tab's current `LINKS` slider.
//! - `ZoomAdaptive`: keeps the zoomed-out overview clean and fades pools in smoothly as you zoom in.

use std::collections::HashMap;
use std::ops::Range;

use glam::Vec3;

use super::gpu::{JellyClusterInstance, JellyLobeGpu};
use super::{
    Bounds, Camera, Highlight, SceneCache, blend_rgb, cluster_palette_color, palette_stops, replay_node_motion,
};
use crate::graph::Graph;
use crate::settings::{BrainStructure, ColorMode, JellyFilterMode, Settings};
use crate::ui::theme::Palette;

const MAX_LOBES_SMALL_COMP: usize = 20;
const MAX_LOBES_LARGE_COMP: usize = 44;
/// Wyvill cubic kernel `(1 - u^2)^3` crosses the shader threshold `0.28` at `u ≈ 0.588`,
/// so multiplying core enclosure radius by `1.70` makes the visible liquid membrane hug
/// right around each sub-lobe's member nodes while smoothly melting neighboring lobes together.
const LOBE_INFLUENCE_MUL: f32 = 1.70;

struct ComponentMeta {
    /// Stable anchor seed for organic wobble phase.
    anchor_seed: usize,
    /// Number of sub-lobes allocated for this group.
    lobe_count: usize,
    /// Starting flat index into the global lobe arrays.
    lobe_offset: usize,
    /// Perceptual golden-angle hue slot (`0..1`) for vivid non-muddy macro-pool tinting.
    hue_slot: f32,
}

/// Cached group membership and stable node-to-sublobe assignments.
struct JellyAssignments {
    node_count: usize,
    filter_mode: JellyFilterMode,
    merge_count: u32,
    visible_edges: usize,
    structure: BrainStructure,
    time_key: Option<(u64, u64)>,
    components: Vec<ComponentMeta>,
    total_lobes: usize,
    /// Group index per node, or `u32::MAX` for excluded/unlinked nodes.
    node_comp: Vec<u32>,
    /// Local sub-lobe index (`0..components[c].lobe_count`) per node, or `u8::MAX` if unassigned.
    node_lobe: Vec<u8>,
}

impl JellyAssignments {
    #[allow(clippy::too_many_arguments)]
    fn build(
        graph: &Graph,
        target_positions: &[[f32; 3]],
        visible_edges: usize,
        settings: &Settings,
        time_key: Option<(u64, u64)>,
        node_active: &impl Fn(usize) -> bool,
    ) -> Self {
        let n = graph.nodes.len();
        let filter_mode = settings.jelly_filter_mode;
        let merge_count = settings.concept_merge_count;
        let structure = settings.structure;

        if n == 0 || target_positions.len() < n {
            return Self::empty(n, filter_mode, merge_count, visible_edges, structure, time_key);
        }

        // Collect `(members, anchor_seed, hue_slot)` per group according to `filter_mode`.
        let raw_groups: Vec<(Vec<usize>, usize, f32)> = match filter_mode {
            JellyFilterMode::ActiveLinks => {
                build_active_link_groups(graph, visible_edges, merge_count as usize, node_active)
            }
            JellyFilterMode::AllMerged | JellyFilterMode::FocusOnly | JellyFilterMode::ZoomAdaptive => {
                build_merged_concept_groups(graph, target_positions, settings, node_active)
            }
        };

        if raw_groups.is_empty() {
            return Self::empty(n, filter_mode, merge_count, visible_edges, structure, time_key);
        }

        let mut node_comp = vec![u32::MAX; n];
        let mut node_lobe = vec![u8::MAX; n];
        let mut components = Vec::with_capacity(raw_groups.len());
        let mut total_lobes = 0usize;
        let single_unified = raw_groups.len() == 1 && filter_mode != JellyFilterMode::ActiveLinks;

        for (comp_id, (members, anchor_seed, hue_slot)) in raw_groups.into_iter().enumerate() {
            let m = members.len();
            if m == 0 {
                continue;
            }

            // Record every member's ownership for focus/hover matching, then trim peripheral
            // scatter outliers (> 72% spatial core) on larger multi-group clouds so each jelly
            // pool hugs its own dense territory instead of ballooning into concentric onion rings.
            for &idx in &members {
                node_comp[idx] = comp_id as u32;
            }
            let core_members: Vec<usize> = if !single_unified && m > 16 {
                trim_spatial_core(&members, target_positions)
            } else {
                members
            };
            let cm = core_members.len();

            let k = if cm <= 5 {
                cm
            } else if cm <= 64 {
                ((cm as f32).sqrt() * 1.4).round().clamp(5.0, MAX_LOBES_SMALL_COMP as f32) as usize
            } else {
                ((cm as f32).sqrt() * 1.05).round().clamp(14.0, MAX_LOBES_LARGE_COMP as f32) as usize
            };
            let k = k.min(cm);

            if k == cm {
                for (l, &idx) in core_members.iter().enumerate() {
                    node_lobe[idx] = l as u8;
                }
            } else {
                // Deterministic farthest-point seeding over the trimmed dense spatial core only.
                let mut mean = Vec3::ZERO;
                for &idx in &core_members {
                    mean += Vec3::from(target_positions[idx]);
                }
                mean /= cm as f32;

                let first = core_members
                    .iter()
                    .copied()
                    .min_by(|&a, &b| {
                        let da = Vec3::from(target_positions[a]).distance_squared(mean);
                        let db = Vec3::from(target_positions[b]).distance_squared(mean);
                        da.total_cmp(&db).then_with(|| a.cmp(&b))
                    })
                    .unwrap();

                let mut centers: Vec<Vec3> = Vec::with_capacity(k);
                centers.push(Vec3::from(target_positions[first]));
                let mut min_dist_sq = vec![f32::MAX; cm];
                for _ in 1..k {
                    let last = *centers.last().unwrap();
                    let mut best_pos = 0usize;
                    let mut best_d = -1.0f32;
                    for (mi, &idx) in core_members.iter().enumerate() {
                        let d = Vec3::from(target_positions[idx]).distance_squared(last);
                        if d < min_dist_sq[mi] {
                            min_dist_sq[mi] = d;
                        }
                        if min_dist_sq[mi] > best_d {
                            best_d = min_dist_sq[mi];
                            best_pos = mi;
                        }
                    }
                    centers.push(Vec3::from(target_positions[core_members[best_pos]]));
                }

                let iters = if cm > 400 { 2 } else { 3 };
                let mut assign = vec![0usize; cm];
                let mut sums = vec![Vec3::ZERO; k];
                let mut cnts = vec![0u32; k];
                for _ in 0..iters {
                    sums.fill(Vec3::ZERO);
                    cnts.fill(0);
                    for (mi, &idx) in core_members.iter().enumerate() {
                        let p = Vec3::from(target_positions[idx]);
                        let mut best_l = 0usize;
                        let mut best_d = f32::MAX;
                        for (l, &c) in centers.iter().enumerate() {
                            let d = p.distance_squared(c);
                            if d < best_d {
                                best_d = d;
                                best_l = l;
                            }
                        }
                        assign[mi] = best_l;
                        sums[best_l] += p;
                        cnts[best_l] += 1;
                    }
                    for l in 0..k {
                        if cnts[l] > 0 {
                            centers[l] = sums[l] / cnts[l] as f32;
                        }
                    }
                }

                for (&idx, &l) in core_members.iter().zip(&assign) {
                    node_lobe[idx] = l as u8;
                }
            }

            components.push(ComponentMeta {
                anchor_seed,
                lobe_count: k,
                lobe_offset: total_lobes,
                hue_slot,
            });
            total_lobes += k;
        }

        Self {
            node_count: n,
            filter_mode,
            merge_count,
            visible_edges,
            structure,
            time_key,
            components,
            total_lobes,
            node_comp,
            node_lobe,
        }
    }

    fn empty(
        node_count: usize,
        filter_mode: JellyFilterMode,
        merge_count: u32,
        visible_edges: usize,
        structure: BrainStructure,
        time_key: Option<(u64, u64)>,
    ) -> Self {
        Self {
            node_count,
            filter_mode,
            merge_count,
            visible_edges,
            structure,
            time_key,
            components: Vec::new(),
            total_lobes: 0,
            node_comp: vec![u32::MAX; node_count],
            node_lobe: vec![u8::MAX; node_count],
        }
    }
}

/// Keeps the densest spatial core (~70% closest to the componentwise median) of a larger
/// group so stray peripheral nodes scattered across the opposite side of a force cloud don't
/// stretch every jelly pool into overlapping full-brain onion rings.
fn trim_spatial_core(members: &[usize], positions: &[[f32; 3]]) -> Vec<usize> {
    let m = members.len();
    let mut xs = Vec::with_capacity(m);
    let mut ys = Vec::with_capacity(m);
    let mut zs = Vec::with_capacity(m);
    for &i in members {
        let p = positions[i];
        xs.push(p[0]);
        ys.push(p[1]);
        zs.push(p[2]);
    }
    let mid = m / 2;
    xs.select_nth_unstable_by(mid, f32::total_cmp);
    ys.select_nth_unstable_by(mid, f32::total_cmp);
    zs.select_nth_unstable_by(mid, f32::total_cmp);
    let med = Vec3::new(xs[mid], ys[mid], zs[mid]);

    let mut by_dist: Vec<(f32, usize)> = members
        .iter()
        .map(|&i| (Vec3::from(positions[i]).distance_squared(med), i))
        .collect();
    by_dist.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let keep = ((m as f32 * 0.70).round() as usize).clamp(10, m);
    by_dist.into_iter().take(keep).map(|(_, i)| i).collect()
}

fn build_merged_concept_groups(
    graph: &Graph,
    target_positions: &[[f32; 3]],
    settings: &Settings,
    node_active: &impl Fn(usize) -> bool,
) -> Vec<(Vec<usize>, usize, f32)> {
    let n = graph.nodes.len();
    if graph.hierarchy.is_empty() {
        let mut by_c: Vec<Vec<usize>> = vec![Vec::new(); graph.clusters.len()];
        for i in 0..n {
            if node_active(i)
                && let Some(&cid) = graph.node_cluster.get(i)
                && cid < by_c.len()
            {
                by_c[cid].push(i);
            }
        }
        return by_c
            .into_iter()
            .enumerate()
            .filter(|(_, m)| !m.is_empty())
            .map(|(cid, m)| {
                let hue = graph.clusters.get(cid).map_or(0.0, |c| c.hue_slot);
                (m, cid, hue)
            })
            .collect();
    }

    let cut = graph.hierarchy.cut(
        settings.concept_merge_count as usize,
        settings.merge_label_style,
        target_positions,
    );
    let g_len = cut.clusters.len();
    let mut by_g: Vec<Vec<usize>> = vec![Vec::new(); g_len];
    for (i, &gid) in cut.node_cluster.iter().enumerate() {
        if node_active(i) && gid < g_len {
            by_g[gid].push(i);
        }
    }
    by_g.into_iter()
        .enumerate()
        .filter(|(_, m)| !m.is_empty())
        .map(|(gid, m)| {
            let hue = cut.clusters[gid].hue_slot;
            let anchor = (hue * 1000.0).round() as usize;
            (m, anchor, hue)
        })
        .collect()
}

fn build_active_link_groups(
    graph: &Graph,
    visible_edges: usize,
    max_groups: usize,
    node_active: &impl Fn(usize) -> bool,
) -> Vec<(Vec<usize>, usize, f32)> {
    let n = graph.nodes.len();
    let edge_limit = visible_edges.min(graph.edges.len());
    if n < 2 || edge_limit == 0 {
        return Vec::new();
    }

    let visible_slice = &graph.edges[..edge_limit];
    let min_sim = visible_slice.last().map_or(0.0, |e| e.similarity);
    let max_sim = visible_slice.first().map_or(1.0, |e| e.similarity);
    let sim_range = (max_sim - min_sim).max(1e-6);

    let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    let mut degree = vec![0u32; n];
    for e in visible_slice {
        let (a, b) = (e.a as usize, e.b as usize);
        if a >= n || b >= n || !node_active(a) || !node_active(b) {
            continue;
        }
        let norm = ((e.similarity - min_sim) / sim_range).clamp(0.05, 1.0);
        let wt = norm * norm + 0.05;
        adj[a].push((b, wt));
        adj[b].push((a, wt));
        degree[a] += 1;
        degree[b] += 1;
    }

    let mut active_nodes: Vec<usize> = degree
        .iter()
        .enumerate()
        .filter_map(|(i, &deg)| (deg > 0).then_some(i))
        .collect();
    if active_nodes.len() < 2 {
        return Vec::new();
    }

    let mut labels: Vec<usize> = (0..n).collect();
    let mut scores: HashMap<usize, f32> = HashMap::new();
    for iter in 0..10usize {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(iter as u64 + 1);
        for i in (1..active_nodes.len()).rev() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = (seed >> 33) as usize % (i + 1);
            active_nodes.swap(i, j);
        }
        let mut changed = 0usize;
        for &u in &active_nodes {
            scores.clear();
            for &(v, wt) in &adj[u] {
                *scores.entry(labels[v]).or_insert(0.0) += wt;
            }
            if let Some((&best_label, _)) = scores.iter().max_by(|(la, wa), (lb, wb)| {
                wa.total_cmp(wb).then_with(|| lb.cmp(la))
            }) && best_label != labels[u]
            {
                labels[u] = best_label;
                changed += 1;
            }
        }
        if changed == 0 {
            break;
        }
    }

    let mut by_label: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, &deg) in degree.iter().enumerate() {
        if deg > 0 {
            by_label.entry(labels[i]).or_default().push(i);
        }
    }

    let mut groups: Vec<Vec<usize>> = by_label.into_values().filter(|g| g.len() >= 2).collect();
    groups.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
    let cap = max_groups.max(1);
    if groups.len() > cap {
        if cap == 1 {
            let merged: Vec<usize> = groups.into_iter().flatten().collect();
            groups = vec![merged];
        } else {
            // Keep the `cap` largest linked communities so 600 tiny 2-node specks don't turn
            // the 3D view into a hazy soup of overlapping circles.
            groups.truncate(cap);
        }
    }

    groups
        .into_iter()
        .map(|members| {
            let anchor = members
                .iter()
                .copied()
                .max_by(|&a, &b| degree[a].cmp(&degree[b]).then_with(|| b.cmp(&a)))
                .unwrap_or(0);
            let hue = graph
                .node_cluster
                .get(anchor)
                .and_then(|&cid| graph.clusters.get(cid))
                .map_or((anchor as f32 * 0.618_034).fract(), |c| c.hue_slot);
            (members, anchor, hue)
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct WorldLobe {
    pub center: [f32; 3],
    /// World-space metaball influence radius (boundary sits at `~radius / LOBE_INFLUENCE_MUL`).
    pub radius: f32,
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub struct WorldJellyIsland {
    pub lobes: Vec<WorldLobe>,
    /// Straight-alpha sRGB color `[r, g, b]` in `0..=1`.
    pub color: [f32; 3],
    /// Base opacity multiplier before global jelly opacity & fade-in blend.
    pub alpha_mul: f32,
    /// Deterministic wobble phase seed.
    pub phase: f32,
    /// `-1.0` = focus-dimmed, `0.0` = static, `1.0` = focused group.
    pub focus_mode: f32,
}

/// World-space jelly pool geometry for all active groups, rebuilt only when concepts, links,
/// positions, colors, or filters change (never on pure camera orbit/zoom).
#[derive(Default)]
pub struct WorldJelly {
    pub islands: Vec<WorldJellyIsland>,
}

/// Persistent cache holding stable sub-lobe assignments and the latest world-space pools.
#[derive(Default)]
pub struct JellyCache {
    assignments: Option<JellyAssignments>,
    pub world: WorldJelly,
}

impl JellyCache {
    pub fn invalidate(&mut self) {
        self.assignments = None;
        self.world.islands.clear();
    }

    pub fn rebuild(
        &mut self,
        graph: &Graph,
        target_positions: &[[f32; 3]],
        cache: &SceneCache,
        settings: &Settings,
        highlight: &Highlight,
        bounds: Bounds,
    ) {
        let n = graph.nodes.len();
        if n == 0 || (settings.jelly_filter_mode == JellyFilterMode::ActiveLinks && cache.visible_count == 0) {
            self.world.islands.clear();
            return;
        }

        let replay_nodes: Option<Vec<(f32, [f32; 3])>> = highlight.replay.map(|(cutoff, feather)| {
            (0..n).map(|i| replay_node_motion(graph, bounds.center, i, cutoff, feather)).collect()
        });
        let time_active = |i: usize| -> bool {
            if let Some(ref rn) = replay_nodes {
                return rn[i].0 > 0.001;
            }
            highlight.time_window.is_none_or(|(lo, hi)| {
                let t = graph.nodes[i].create_time;
                t >= lo && t <= hi
            })
        };

        let time_key = highlight.time_window.map(|(lo, hi)| (lo.to_bits(), hi.to_bits()));
        let need_assign = replay_nodes.is_some()
            || self.assignments.as_ref().is_none_or(|a| {
                a.node_count != n
                    || a.filter_mode != settings.jelly_filter_mode
                    || a.merge_count != settings.concept_merge_count
                    || (settings.jelly_filter_mode == JellyFilterMode::ActiveLinks
                        && a.visible_edges != cache.visible_count)
                    || a.structure != settings.structure
                    || a.time_key != time_key
            });
        if need_assign {
            self.assignments = Some(JellyAssignments::build(
                graph,
                target_positions,
                cache.visible_count,
                settings,
                time_key,
                &time_active,
            ));
        }
        let assign = self.assignments.as_ref().unwrap();
        let comp_len = assign.components.len();
        if comp_len == 0 || assign.total_lobes == 0 {
            self.world.islands.clear();
            return;
        }

        // In FocusOnly mode, keep the full map completely clean when nothing is hovered, selected,
        // or filtered.
        let focus_comp = highlight
            .focus
            .and_then(|fi| assign.node_comp.get(fi).copied())
            .filter(|&c| c != u32::MAX)
            .map(|c| c as usize);
        if settings.jelly_filter_mode == JellyFilterMode::FocusOnly
            && focus_comp.is_none()
            && highlight.cluster.is_none()
            && highlight.search.is_none()
        {
            self.world.islands.clear();
            return;
        }

        // Pass 1: accumulate per-lobe centroids & per-component color/filter stats in O(N).
        let mut lobe_pos_sum = vec![Vec3::ZERO; assign.total_lobes];
        let mut lobe_birth_sum = vec![0.0f32; assign.total_lobes];
        let mut lobe_count = vec![0u32; assign.total_lobes];

        let mut comp_rgb_sum = vec![[0.0f32; 3]; comp_len];
        let mut comp_active_cnt = vec![0u32; comp_len];
        let mut comp_match_cnt = vec![0u32; comp_len];
        let mut comp_cluster_hit = vec![0u32; comp_len];

        for i in 0..n {
            let cid_raw = assign.node_comp[i];
            if cid_raw == u32::MAX || !time_active(i) {
                continue;
            }
            let comp_id = cid_raw as usize;
            let local_lobe = assign.node_lobe[i];
            if local_lobe == u8::MAX {
                continue;
            }
            let (birth, pos_arr) = if let Some(ref rn) = replay_nodes {
                rn[i]
            } else {
                (1.0, graph.nodes[i].position)
            };
            let flat = assign.components[comp_id].lobe_offset + usize::from(local_lobe);
            lobe_pos_sum[flat] += Vec3::from(pos_arr);
            lobe_birth_sum[flat] += birth;
            lobe_count[flat] += 1;

            let col = cache.colors.get(i).copied().unwrap_or([90, 209, 200]);
            comp_rgb_sum[comp_id][0] += f32::from(col[0]);
            comp_rgb_sum[comp_id][1] += f32::from(col[1]);
            comp_rgb_sum[comp_id][2] += f32::from(col[2]);
            comp_active_cnt[comp_id] += 1;
            if highlight.search.is_some_and(|m| m.get(i).copied().unwrap_or(false)) {
                comp_match_cnt[comp_id] += 1;
            }
            if highlight.cluster.is_some_and(|c| graph.node_cluster.get(i) == Some(&c)) {
                comp_cluster_hit[comp_id] += 1;
            }
        }

        let mut lobe_center = vec![Vec3::ZERO; assign.total_lobes];
        for flat in 0..assign.total_lobes {
            if lobe_count[flat] > 0 {
                lobe_center[flat] = lobe_pos_sum[flat] / lobe_count[flat] as f32;
            }
        }

        // Pass 2: compute per-lobe RMS and max member distance for tight organic wrapping.
        let mut lobe_sq_sum = vec![0.0f32; assign.total_lobes];
        let mut lobe_max_d = vec![0.0f32; assign.total_lobes];
        for i in 0..n {
            let cid_raw = assign.node_comp[i];
            if cid_raw == u32::MAX || !time_active(i) {
                continue;
            }
            let comp_id = cid_raw as usize;
            let local_lobe = assign.node_lobe[i];
            if local_lobe == u8::MAX {
                continue;
            }
            let pos = if let Some(ref rn) = replay_nodes {
                Vec3::from(rn[i].1)
            } else {
                Vec3::from(graph.nodes[i].position)
            };
            let flat = assign.components[comp_id].lobe_offset + usize::from(local_lobe);
            let d2 = pos.distance_squared(lobe_center[flat]);
            lobe_sq_sum[flat] += d2;
            let d = d2.sqrt();
            if d > lobe_max_d[flat] {
                lobe_max_d[flat] = d;
            }
        }

        let palette = Palette::resolved(settings.theme, settings.accent);
        let stops = palette_stops(settings.color_palette, settings.theme, settings.accent);
        let unified_single = comp_len == 1 && settings.jelly_filter_mode != JellyFilterMode::ActiveLinks;
        let cushion = (bounds.radius * if unified_single { 0.048 } else { 0.015 }).max(0.24);
        let min_core_r = (bounds.radius * if unified_single { 0.075 } else { 0.024 }).max(0.32);
        let max_core_r = (bounds.radius * if unified_single { 0.45 } else { 0.16 }).max(min_core_r * 2.0);
        let bridge_max_d = (bounds.radius * 0.48).max(min_core_r * 6.0);

        // Inter-lobe visible edges (used in ActiveLinks mode so small linked groups bridge cleanly).
        let mut comp_lobe_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); comp_len];
        if settings.jelly_filter_mode == JellyFilterMode::ActiveLinks {
            let edge_limit = cache.visible_count.min(graph.edges.len());
            for e in &graph.edges[..edge_limit] {
                let (a, b) = (e.a as usize, e.b as usize);
                if a >= n || b >= n || !time_active(a) || !time_active(b) {
                    continue;
                }
                let ca = assign.node_comp[a];
                if ca == u32::MAX || ca != assign.node_comp[b] {
                    continue;
                }
                let cid = ca as usize;
                if assign.components[cid].lobe_count > 16 {
                    continue;
                }
                let la = usize::from(assign.node_lobe[a]);
                let lb = usize::from(assign.node_lobe[b]);
                if la == lb || la == usize::from(u8::MAX) || lb == usize::from(u8::MAX) {
                    continue;
                }
                let pair = (la.min(lb), la.max(lb));
                let list = &mut comp_lobe_edges[cid];
                if list.len() < 24 && !list.contains(&pair) {
                    list.push(pair);
                }
            }
        }

        let min_active = if settings.jelly_filter_mode == JellyFilterMode::ActiveLinks { 2 } else { 1 };
        self.world.islands.clear();
        for (comp_id, meta) in assign.components.iter().enumerate() {
            let active_total = comp_active_cnt[comp_id];
            if active_total < min_active {
                continue;
            }

            // FocusOnly mode: skip every group that isn't currently focused or filtered!
            if settings.jelly_filter_mode == JellyFilterMode::FocusOnly {
                let is_target = if highlight.cluster.is_some() {
                    comp_cluster_hit[comp_id] > 0
                } else if highlight.search.is_some() {
                    comp_match_cnt[comp_id] > 0
                } else {
                    focus_comp == Some(comp_id)
                };
                if !is_target {
                    continue;
                }
            }

            let k = meta.lobe_count;
            let offset = meta.lobe_offset;
            let mut raw_lobes: Vec<(WorldLobe, u32)> = Vec::with_capacity(k + comp_lobe_edges[comp_id].len());
            let mut local_to_raw = vec![usize::MAX; k];

            for (l, slot) in local_to_raw.iter_mut().enumerate() {
                let flat = offset + l;
                let cnt = lobe_count[flat];
                if cnt == 0 {
                    continue;
                }
                let avg_birth = (lobe_birth_sum[flat] / cnt as f32).clamp(0.0, 1.0);
                let rms = (lobe_sq_sum[flat] / cnt as f32).sqrt();
                let clamped_max = lobe_max_d[flat].min(rms.max(cushion) * 2.15);
                let mut core_r = (clamped_max.max(rms * 1.38) + cushion).clamp(min_core_r, max_core_r);
                let mut weight = 1.0f32;
                if replay_nodes.is_some() && avg_birth < 0.999 {
                    let ease = 1.0 - (1.0 - avg_birth).powi(3);
                    core_r *= 0.35 + 0.65 * ease;
                    weight = 0.25 + 0.75 * ease;
                }
                *slot = raw_lobes.len();
                raw_lobes.push((
                    WorldLobe {
                        center: lobe_center[flat].into(),
                        radius: core_r * LOBE_INFLUENCE_MUL,
                        weight,
                    },
                    cnt,
                ));
            }
            if raw_lobes.is_empty() {
                continue;
            }

            if !comp_lobe_edges[comp_id].is_empty() {
                let mut bridges = Vec::new();
                for &(la, lb) in &comp_lobe_edges[comp_id] {
                    let ra_idx = local_to_raw[la];
                    let rb_idx = local_to_raw[lb];
                    if ra_idx == usize::MAX || rb_idx == usize::MAX {
                        continue;
                    }
                    let pa = Vec3::from(raw_lobes[ra_idx].0.center);
                    let pb = Vec3::from(raw_lobes[rb_idx].0.center);
                    let ra = raw_lobes[ra_idx].0.radius;
                    let rb = raw_lobes[rb_idx].0.radius;
                    let dist = pa.distance(pb);
                    let touch_d = (ra + rb) * 0.56;
                    if dist > touch_d && dist <= bridge_max_d {
                        let mid = (pa + pb) * 0.5;
                        let bridge_core = (dist * 0.34).clamp(min_core_r * 0.82, max_core_r * 0.65);
                        let w = raw_lobes[ra_idx].0.weight.min(raw_lobes[rb_idx].0.weight) * 0.80;
                        bridges.push((
                            WorldLobe {
                                center: mid.into(),
                                radius: bridge_core * LOBE_INFLUENCE_MUL,
                                weight: w,
                            },
                            0u32,
                        ));
                    }
                }
                raw_lobes.extend(bridges);
            }

            // Pick a rich, non-muddy perceptual color:
            // - For K = 1 unified pool: use the active theme's luminous primary accent.
            // - For merged concept pools: prioritize the group's vivid perceptual palette hue
            //   (avoiding gray mud when averaging diverse sub-clusters!), gently harmonized with
            //   live node colors when not in Cluster color mode.
            let inv_c = 1.0 / active_total as f32;
            let mean_rgb = [
                (comp_rgb_sum[comp_id][0] * inv_c).round().clamp(0.0, 255.0) as u8,
                (comp_rgb_sum[comp_id][1] * inv_c).round().clamp(0.0, 255.0) as u8,
                (comp_rgb_sum[comp_id][2] * inv_c).round().clamp(0.0, 255.0) as u8,
            ];
            let slot_rgb = cluster_palette_color(meta.hue_slot, &stops, settings.color_palette, palette.is_light);
            let final_u8 = if unified_single {
                palette.teal_rgb
            } else if settings.jelly_filter_mode == JellyFilterMode::ActiveLinks {
                if settings.color_mode == ColorMode::Cluster {
                    mean_rgb
                } else {
                    blend_rgb(mean_rgb, slot_rgb, 0.34)
                }
            } else if settings.color_mode == ColorMode::Cluster {
                slot_rgb
            } else {
                blend_rgb(slot_rgb, mean_rgb, 0.42)
            };
            let color = [
                f32::from(final_u8[0]) / 255.0,
                f32::from(final_u8[1]) / 255.0,
                f32::from(final_u8[2]) / 255.0,
            ];

            let (alpha_mul, focus_mode) = if settings.jelly_filter_mode == JellyFilterMode::FocusOnly {
                if highlight.cluster.is_some() || highlight.search.is_some() {
                    (1.22, 0.0)
                } else {
                    // Blooms smoothly in sync with `FocusAnim` on hover/selection.
                    (1.15, 1.0)
                }
            } else if highlight.cluster.is_some() {
                let hits = comp_cluster_hit[comp_id];
                if hits > 0 {
                    let ratio = (hits as f32 / active_total as f32).sqrt();
                    (0.85 + 0.50 * ratio, 0.0)
                } else {
                    (0.14, 0.0)
                }
            } else if highlight.search.is_some() {
                let matched = comp_match_cnt[comp_id];
                if matched > 0 {
                    let ratio = (matched as f32 / active_total as f32).sqrt();
                    (0.82 + 0.45 * ratio, 0.0)
                } else {
                    (0.14, 0.0)
                }
            } else if highlight.focus.is_some() {
                if focus_comp == Some(comp_id) {
                    (1.0, 1.0)
                } else {
                    (1.0, -1.0)
                }
            } else {
                (1.0, 0.0)
            };

            let phase = (meta.anchor_seed as f32 * 2.399_963_2).rem_euclid(std::f32::consts::TAU);

            // At K = 1, keep ALL lobes together in 1 grand unified jelly pool without splitting!
            if unified_single {
                let lobes: Vec<WorldLobe> = raw_lobes.into_iter().map(|(l, _)| l).collect();
                self.world.islands.push(WorldJellyIsland { lobes, color, alpha_mul, phase, focus_mode });
                continue;
            }

            // Otherwise split spatially disconnected sub-islands so screen quads stay tight.
            let m_l = raw_lobes.len();
            let mut parent: Vec<usize> = (0..m_l).collect();
            let find = |parent: &mut [usize], mut x: usize| -> usize {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            };
            for a in 0..m_l {
                for b in (a + 1)..m_l {
                    let pa = Vec3::from(raw_lobes[a].0.center);
                    let pb = Vec3::from(raw_lobes[b].0.center);
                    let merge_d = (raw_lobes[a].0.radius + raw_lobes[b].0.radius) * 0.96;
                    if pa.distance_squared(pb) <= merge_d * merge_d {
                        let ra = find(&mut parent, a);
                        let rb = find(&mut parent, b);
                        if ra != rb {
                            parent[rb] = ra;
                        }
                    }
                }
            }

            let mut visited = vec![false; m_l];
            for i in 0..m_l {
                let root = find(&mut parent, i);
                if visited[root] {
                    continue;
                }
                visited[root] = true;
                let mut island_lobes = Vec::new();
                let mut island_nodes = 0u32;
                for (j, &(lobe, cnt)) in raw_lobes.iter().enumerate() {
                    if find(&mut parent, j) == root {
                        island_lobes.push(lobe);
                        island_nodes += cnt;
                    }
                }
                if island_lobes.is_empty() || island_nodes == 0 {
                    continue;
                }
                if active_total >= 12 && island_nodes < 2 {
                    continue;
                }
                self.world.islands.push(WorldJellyIsland {
                    lobes: island_lobes,
                    color,
                    alpha_mul,
                    phase,
                    focus_mode,
                });
            }
        }
    }
}

/// Per-pane camera + zoom state needed to project world jelly islands.
pub struct JellyView<'a> {
    pub camera: &'a Camera,
    pub viewport: [f32; 2],
    pub pixel_ratio: f32,
    /// `camera.distance / fit_distance` (`1.0` = full map fit, `< 0.5` = zoomed into a neighborhood).
    pub zoom_ratio: f32,
}

impl WorldJelly {
    /// Projects all world jelly islands into tight screen-space metaball quads and packed
    /// GPU lobes for a set of viewport panes, sorted back-to-front per pane.
    pub fn project_views(
        &self,
        views: &[JellyView<'_>],
        filter_mode: JellyFilterMode,
        opacity: f32,
        blend: f32,
    ) -> (Vec<JellyClusterInstance>, Vec<JellyLobeGpu>, Vec<Range<u32>>) {
        let global_alpha = (opacity.clamp(0.0, 2.5) * blend.clamp(0.0, 1.0)).clamp(0.0, 2.5);
        if self.islands.is_empty() || global_alpha <= 0.002 {
            return (Vec::new(), Vec::new(), vec![0..0; views.len()]);
        }

        let mut all_clusters = Vec::with_capacity(self.islands.len() * views.len());
        let mut all_lobes = Vec::with_capacity(self.islands.len() * 6 * views.len());
        let mut view_ranges = Vec::with_capacity(views.len());

        for view in views {
            let start_cluster = all_clusters.len() as u32;
            let zoom_mul = if filter_mode == JellyFilterMode::ZoomAdaptive {
                // Smoothly blooms pools as you zoom closer than 88% of full-fit distance.
                let t = ((0.88 - view.zoom_ratio) / (0.88 - 0.42)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            } else {
                1.0
            };
            let pane_alpha = global_alpha * zoom_mul;
            if pane_alpha <= 0.003 {
                view_ranges.push(start_cluster..start_cluster);
                continue;
            }

            let proj = view.camera.projector(view.viewport);
            let min_r_px = 14.0 * view.pixel_ratio;
            let max_r_px = view.viewport[0].max(view.viewport[1]) * 0.85;
            let aura_pad = 18.0 * view.pixel_ratio;

            let mut pane_items: Vec<(f32, JellyClusterInstance)> = Vec::with_capacity(self.islands.len());

            for island in &self.islands {
                let lobe_start = all_lobes.len() as u32;
                let mut min_x = f32::MAX;
                let mut min_y = f32::MAX;
                let mut max_x = f32::MIN;
                let mut max_y = f32::MIN;
                let mut depth_sum = 0.0f32;
                let mut r_sum = 0.0f32;
                let mut weight_sum = 0.0f32;

                for lobe in &island.lobes {
                    let Some((screen, eff_depth, raw_r_px, near_fade)) = proj.project_lobe(lobe.center, lobe.radius) else {
                        continue;
                    };
                    let r_px = raw_r_px.clamp(min_r_px, max_r_px);
                    let w = lobe.weight * near_fade;
                    if w <= 0.005 {
                        continue;
                    }
                    let reach = r_px + aura_pad;
                    min_x = min_x.min(screen[0] - reach);
                    min_y = min_y.min(screen[1] - reach);
                    max_x = max_x.max(screen[0] + reach);
                    max_y = max_y.max(screen[1] + reach);
                    depth_sum += eff_depth * w;
                    r_sum += r_px * w;
                    weight_sum += w;
                    all_lobes.push(JellyLobeGpu { data: [screen[0], screen[1], 1.0 / r_px.max(1.0), w] });
                }

                let lobe_count = all_lobes.len() as u32 - lobe_start;
                if lobe_count == 0 || weight_sum <= 1e-4 {
                    continue;
                }

                let bx0 = min_x.clamp(0.0, view.viewport[0]);
                let by0 = min_y.clamp(0.0, view.viewport[1]);
                let bx1 = max_x.clamp(0.0, view.viewport[0]);
                let by1 = max_y.clamp(0.0, view.viewport[1]);
                if bx1 - bx0 < 2.0 || by1 - by0 < 2.0 {
                    all_lobes.truncate(lobe_start as usize);
                    continue;
                }

                let avg_depth = depth_sum / weight_sum;
                let avg_r_px = r_sum / weight_sum;
                let inst = JellyClusterInstance {
                    bounds_px: [bx0, by0, bx1, by1],
                    color: [island.color[0], island.color[1], island.color[2], island.alpha_mul * pane_alpha],
                    meta: [lobe_start as f32, lobe_count as f32, avg_depth, avg_r_px],
                    style: [island.phase, island.focus_mode, 0.0, 0.0],
                };
                pane_items.push((avg_depth, inst));
            }

            // Back-to-front depth sort (farthest pools drawn first, closest pools on top).
            pane_items.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            for (_, inst) in pane_items {
                all_clusters.push(inst);
            }
            let end_cluster = all_clusters.len() as u32;
            view_ranges.push(start_cluster..end_cluster);
        }

        (all_clusters, all_lobes, view_ranges)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::database::sqlite;
    use crate::importer::parser::{Conversation, Message};

    #[test]
    fn jelly_pools_support_merged_counts_focus_only_zoom_adaptive_and_active_links() {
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
        for i in 0..10 {
            let conv = Conversation {
                id: format!("c{i}"),
                title: if i < 4 {
                    format!("Rust shaders {i}")
                } else if i < 8 {
                    format!("Sourdough bread {i}")
                } else {
                    format!("Extra note {i}")
                },
                create_time: 1000.0 + i as f64 * 100.0,
                update_time: 1000.0 + i as f64 * 100.0,
                messages: vec![Message { role: "user".into(), create_time: None, text: "hi".into() }],
            };
            sqlite::upsert_conversation(&conn, &conv, &[i as u8]).unwrap();
        }
        let pos: Vec<(&str, [f64; 3])> = vec![
            ("c0", [-1.3, 0.0, 0.0]),
            ("c1", [-0.9, 0.3, 0.2]),
            ("c2", [-1.5, -0.3, -0.2]),
            ("c3", [-1.1, 0.2, 0.3]),
            ("c4", [0.9, 0.0, -0.4]),
            ("c5", [1.3, 0.3, -0.2]),
            ("c6", [0.7, -0.4, -0.6]),
            ("c7", [1.2, 0.1, -0.3]),
            ("c8", [0.0, 5.0, 0.0]),
            ("c9", [0.4, 5.2, 0.1]),
        ];
        let edges = vec![
            ("c0", "c1", 0.95f32),
            ("c1", "c2", 0.94),
            ("c2", "c3", 0.93),
            ("c4", "c5", 0.92),
            ("c5", "c6", 0.91),
            ("c6", "c7", 0.90),
            ("c1", "c4", 0.85),
            ("c2", "c5", 0.85),
            ("c8", "c9", 0.82),
        ];
        sqlite::replace_graph(&mut conn, &edges, &pos).unwrap();

        let graph = Graph::load(&conn).unwrap();
        let positions = graph.positions();
        let bounds = Bounds::of(&positions);
        let hl_none = Highlight {
            focus: None,
            search: None,
            cluster: None,
            time_window: None,
            replay: None,
            highlight_today: None,
        };
        let mut scene_cache = None;
        let mut jelly = JellyCache::default();

        // 1. AllMerged at K = 1 merges everything into 1 unified pool.
        let one_settings = Settings {
            cluster_jelly: true,
            jelly_filter_mode: JellyFilterMode::AllMerged,
            concept_merge_count: 1,
            ..Settings::default()
        };
        let cache1 = SceneCache::update(&mut scene_cache, &graph, &positions, &one_settings);
        jelly.rebuild(&graph, &positions, cache1, &one_settings, &hl_none, bounds);
        assert_eq!(jelly.world.islands.len(), 1, "K=1 merges all concepts into 1 unified jelly");

        // 2. AllMerged at K = 2 splits cleanly into 2 pools.
        let two_settings = Settings { concept_merge_count: 2, ..one_settings.clone() };
        let cache2 = SceneCache::update(&mut scene_cache, &graph, &positions, &two_settings);
        jelly.rebuild(&graph, &positions, cache2, &two_settings, &hl_none, bounds);
        assert!(jelly.world.islands.len() >= 2, "K=2 splits into distinct pools");

        // 3. FocusOnly: 0 pools when idle, 1 pool when a node is hovered/selected!
        let focus_settings =
            Settings { jelly_filter_mode: JellyFilterMode::FocusOnly, concept_merge_count: 2, ..one_settings.clone() };
        let cache_f = SceneCache::update(&mut scene_cache, &graph, &positions, &focus_settings);
        jelly.rebuild(&graph, &positions, cache_f, &focus_settings, &hl_none, bounds);
        assert!(jelly.world.islands.is_empty(), "FocusOnly draws 0 pools when nothing is focused");
        let hl_focus = Highlight {
            focus: Some(0),
            search: None,
            cluster: None,
            time_window: None,
            replay: None,
            highlight_today: None,
        };
        jelly.rebuild(&graph, &positions, cache_f, &focus_settings, &hl_focus, bounds);
        assert!(!jelly.world.islands.is_empty(), "FocusOnly blooms pool around hovered/selected node");

        // 4. ZoomAdaptive: hidden when zoomed out (zoom_ratio = 1.0), visible when zoomed in (0.4)!
        let zoom_settings = Settings {
            jelly_filter_mode: JellyFilterMode::ZoomAdaptive,
            concept_merge_count: 1,
            ..one_settings.clone()
        };
        let cache_z = SceneCache::update(&mut scene_cache, &graph, &positions, &zoom_settings);
        jelly.rebuild(&graph, &positions, cache_z, &zoom_settings, &hl_none, bounds);
        let viewport = [1280.0, 720.0];
        let cam = Camera::fit(bounds, viewport, [0.0, 0.0], 0.2, 0.3);
        let (far_c, _, _) = jelly.world.project_views(
            &[JellyView { camera: &cam, viewport, pixel_ratio: 1.0, zoom_ratio: 1.0 }],
            JellyFilterMode::ZoomAdaptive,
            1.0,
            1.0,
        );
        let (near_c, _, _) = jelly.world.project_views(
            &[JellyView { camera: &cam, viewport, pixel_ratio: 1.0, zoom_ratio: 0.4 }],
            JellyFilterMode::ZoomAdaptive,
            1.0,
            1.0,
        );
        assert!(far_c.is_empty(), "ZoomAdaptive stays clean when zoomed out");
        assert_eq!(near_c.len(), 1, "ZoomAdaptive reveals pools when zoomed in");

        // 5. ActiveLinks strictly tracks the Map tab's link_share cutoff.
        let links_settings = Settings {
            jelly_filter_mode: JellyFilterMode::ActiveLinks,
            link_share: 0.05,
            ..one_settings
        };
        let cache_l = SceneCache::update(&mut scene_cache, &graph, &positions, &links_settings);
        assert_eq!(cache_l.visible_count, 1);
        jelly.rebuild(&graph, &positions, cache_l, &links_settings, &hl_none, bounds);
        assert_eq!(jelly.world.islands.len(), 1);
    }
}
