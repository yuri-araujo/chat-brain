//! Instant, non-destructive 3D geometric brain structure projections.
//!
//! Each structure derives its 3D coordinates directly from the loaded `Graph` (its persisted base
//! layout positions, detected semantic clusters, timestamps, and connectivity) in milliseconds,
//! normalized to the same world center and characteristic radius as the base layout so switching
//! shapes morphs gracefully in place.

use std::f32::consts::{PI, TAU};

use super::Graph;
use crate::renderer::Bounds;
use crate::settings::BrainStructure;

const GOLDEN_ANGLE: f32 = 2.399_963_2; // PI * (3 - sqrt(5))

/// Computes target 3D positions for every node under `structure`, scaled to match `graph.base_positions`.
pub fn generate(graph: &Graph, structure: BrainStructure) -> Vec<[f32; 3]> {
    let n = graph.nodes.len();
    if n == 0 {
        return Vec::new();
    }
    if structure == BrainStructure::Nebula {
        return graph.base_positions.clone();
    }

    let base_bounds = Bounds::of(&graph.base_positions);
    let target_r = base_bounds.radius.max(1.0);
    let raw = match structure {
        BrainStructure::Nebula => unreachable!(),
        BrainStructure::Cortex => generate_cortex(graph, base_bounds),
        BrainStructure::Globe => generate_globe(graph, base_bounds),
        BrainStructure::Galaxy => generate_galaxy(graph, base_bounds),
        BrainStructure::TimeHelix => generate_time_helix(graph, base_bounds),
        BrainStructure::Archipelago => generate_archipelago(graph, base_bounds),
        BrainStructure::Torus => generate_torus(graph, base_bounds),
    };
    normalize_to_bounds(raw, base_bounds.center, target_r)
}

/// Recenters `pts` around `target_center` and rescales its 98th-percentile radius to match `target_r`
/// so every structure occupies the same comfortable visual scale during live morphs.
fn normalize_to_bounds(mut pts: Vec<[f32; 3]>, target_center: [f32; 3], target_r: f32) -> Vec<[f32; 3]> {
    if pts.is_empty() {
        return pts;
    }
    let bounds = Bounds::of(&pts);
    let scale = if bounds.radius > 1e-4 { target_r / bounds.radius } else { 1.0 };
    for p in &mut pts {
        for k in 0..3 {
            let v = target_center[k] + (p[k] - bounds.center[k]) * scale;
            p[k] = if v.is_finite() { v } else { target_center[k] };
        }
    }
    pts
}

fn normalized_degrees(graph: &Graph) -> Vec<f32> {
    let n = graph.nodes.len();
    let max_deg = (0..n).map(|i| graph.adjacency_of(i).len()).max().unwrap_or(1).max(1) as f32;
    (0..n).map(|i| (graph.adjacency_of(i).len() as f32 / max_deg).sqrt().clamp(0.0, 1.0)).collect()
}

fn unit_dir(p: [f32; 3], center: [f32; 3], fallback_idx: usize) -> [f32; 3] {
    let dx = p[0] - center[0];
    let dy = p[1] - center[1];
    let dz = p[2] - center[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if len > 1e-5 {
        [dx / len, dy / len, dz / len]
    } else {
        fibonacci_sphere_dir(fallback_idx, fallback_idx + 17)
    }
}

fn fibonacci_sphere_dir(i: usize, total: usize) -> [f32; 3] {
    let n = total.max(1) as f32;
    let y = 1.0 - (2.0 * (i as f32 + 0.5)) / n;
    let r = (1.0 - y * y).max(0.0).sqrt();
    let theta = i as f32 * GOLDEN_ANGLE;
    let (s, c) = theta.sin_cos();
    [r * c, y, r * s]
}

fn hash_unit(idx: usize, salt: u32) -> f32 {
    let mut x = (idx as u32).wrapping_mul(0x9e37_79b1) ^ salt.wrapping_mul(0x85eb_ca77);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    (x & 0x00ff_ffff) as f32 / 16_777_216.0
}

/// Sculpted dual-hemisphere cerebral cortex:
/// - Longitudinal fissure separates left (`x < 0`) and right (`x > 0`) hemispheres.
/// - Elongated frontal (+z) → occipital (-z) silhouette with arched dorsal crown (+y),
///   lateral temporal-lobe swells, and subtle lower-rear cerebellar tuck.
/// - Multi-frequency gyri/sulci cortical folding ridges on the outer mantle, while high-degree
///   hubs form a luminous inner subcortical white-matter bridge core.
fn generate_cortex(graph: &Graph, bounds: Bounds) -> Vec<[f32; 3]> {
    let n = graph.nodes.len();
    let deg = normalized_degrees(graph);
    let r_base = bounds.radius.max(1e-3);

    // Compute each cluster's mean X in base_positions so Cortex hemisphere assignment is
    // 100% deterministic regardless of which structure we morphed from.
    let mut cluster_x_sum = vec![0.0f32; graph.clusters.len()];
    let mut cluster_cnt = vec![0usize; graph.clusters.len()];
    for (i, &p) in graph.base_positions.iter().enumerate() {
        if let Some(&cid) = graph.node_cluster.get(i)
            && cid < cluster_x_sum.len()
        {
            cluster_x_sum[cid] += p[0];
            cluster_cnt[cid] += 1;
        }
    }

    // Balance clusters cleanly across Left (-1) and Right (+1) hemispheres while keeping
    // clusters whose base centroid is already on one side biased to stay there.
    let mut cluster_side = vec![1.0f32; graph.clusters.len()];
    let mut left_count = 0usize;
    let mut right_count = 0usize;
    for c in &graph.clusters {
        let base_cx = if cluster_cnt[c.id] > 0 {
            cluster_x_sum[c.id] / cluster_cnt[c.id] as f32
        } else {
            bounds.center[0]
        };
        let base_dx = base_cx - bounds.center[0];
        let go_right = if (left_count as isize - right_count as isize).abs() > (n / 8).max(8) as isize {
            right_count <= left_count
        } else if base_dx.abs() > r_base * 0.04 {
            base_dx >= 0.0
        } else {
            right_count <= left_count
        };
        if go_right {
            cluster_side[c.id] = 1.0;
            right_count += c.size;
        } else {
            cluster_side[c.id] = -1.0;
            left_count += c.size;
        }
    }

    let mut out = Vec::with_capacity(n);
    for (i, &deg_i) in deg.iter().enumerate() {
        let p = graph.base_positions[i];
        let dir = unit_dir(p, bounds.center, i);
        let rad_norm = ((Vec3Arr::sub(p, bounds.center).len()) / r_base).clamp(0.0, 1.0);
        let side = graph
            .node_cluster
            .get(i)
            .and_then(|&cid| cluster_side.get(cid).copied())
            .unwrap_or_else(|| if dir[0] >= 0.0 { 1.0 } else { -1.0 });

        // Fold hemisphere x into positive lateral half [0.0..1.0], keeping vertical & front-back semantic axes.
        let mut lx = dir[0].abs();
        let mut ly = dir[1];
        let mut lz = dir[2];
        // Re-normalize on the half-sphere so lateral thickness stays full and organic.
        let hlen = (lx * lx + ly * ly + lz * lz).sqrt().max(1e-5);
        lx /= hlen;
        ly /= hlen;
        lz /= hlen;

        // Cortical depth: most nodes sit in the folded gray-matter cortex (0.72..1.0);
        // top hubs pull smoothly inward (0.46..0.75) like white-matter callosal & thalamic bridges.
        let hub_inward = deg_i * 0.34;
        let jitter = (hash_unit(i, 11) - 0.5) * 0.08;
        let shell = (0.76 + 0.24 * rad_norm.powf(0.65) - hub_inward + jitter).clamp(0.38, 1.05);

        // Gyri / sulci surface undulation along the cortical surface.
        let fold = (lz * 8.5 + ly * 4.2).sin() * (lx * 7.0 - lz * 3.5).cos()
            + 0.45 * (ly * 11.0 + lx * 6.0).sin();
        let gyri = 1.0 + 0.055 * fold * shell;

        // Anatomical ellipsoid envelope: elongated front-to-back (z), arched top (+y), flat/indented base (-y).
        let front_taper = 1.0 - 0.14 * lz.max(0.0).powi(2);
        let back_taper = 1.0 - 0.10 * (-lz).max(0.0).powi(2);
        let temporal_bulge = 1.0 + 0.20 * ((-ly).clamp(0.0, 1.0) * (1.0 - (lz * 1.4).abs().min(1.0)));

        let mut x = (0.075 + 0.72 * lx.powf(0.82)) * front_taper * back_taper * temporal_bulge * shell * gyri;
        // Indent longitudinal fissure softly near the dorsal midline.
        if lx < 0.22 {
            let medial = 1.0 - lx / 0.22;
            x += 0.04 * medial * (1.0 - shell * 0.35);
        }
        x *= side;

        let mut y = if ly >= 0.0 {
            // Arched parietal/frontal crown.
            0.86 * ly * (1.0 - 0.12 * lz * lz) * shell * gyri
        } else {
            // Flatter orbital base with slight temporal lobe dip and posterior cerebellum lobe.
            let cerebellum = if lz < -0.35 {
                let c = ((-lz - 0.35) / 0.65).clamp(0.0, 1.0);
                -0.18 * c * (-ly).sqrt()
            } else {
                0.0
            };
            (0.62 * ly + cerebellum) * shell * gyri
        };
        // Slight dorsal curve downward toward the frontal and occipital poles.
        y -= 0.14 * lz * lz * shell;

        let z = 1.24 * lz * (1.0 - 0.08 * ly.abs()) * shell * gyri;

        out.push([x, y, z]);
    }
    out
}

/// Hollow 3D semantic sphere: topics tile the outer globe cleanly with hubs pulled gently inward
/// so long-range semantic bridges arc across the crystal interior.
fn generate_globe(graph: &Graph, bounds: Bounds) -> Vec<[f32; 3]> {
    let n = graph.nodes.len();
    let deg = normalized_degrees(graph);
    let r_base = bounds.radius.max(1e-3);

    let mut out = Vec::with_capacity(n);
    for (i, &deg_i) in deg.iter().enumerate() {
        let p = graph.base_positions[i];
        let dir = unit_dir(p, bounds.center, i);
        let rad_norm = ((Vec3Arr::sub(p, bounds.center).len()) / r_base).clamp(0.0, 1.0);
        let jitter = (hash_unit(i, 23) - 0.5) * 0.05;
        // Outer shell around 0.92..1.04; major hubs dip inward to 0.66..0.84 for luminous internal arcs.
        let r = (0.94 + 0.08 * rad_norm - 0.24 * deg_i + jitter).clamp(0.58, 1.06);
        out.push([dir[0] * r, dir[1] * r, dir[2] * r]);
    }
    out
}

/// Logarithmic spiral galaxy: major topic clusters form luminous arms winding outward from a
/// dense glowing hub core.
fn generate_galaxy(graph: &Graph, bounds: Bounds) -> Vec<[f32; 3]> {
    let n = graph.nodes.len();
    let deg = normalized_degrees(graph);
    let r_base = bounds.radius.max(1e-3);
    let num_arms = graph.clusters.len().clamp(3, 6);

    let mut out = Vec::with_capacity(n);
    for (i, &deg_i) in deg.iter().enumerate() {
        let p = graph.base_positions[i];
        let dx = (p[0] - bounds.center[0]) / r_base;
        let dy = (p[1] - bounds.center[1]) / r_base;
        let dz = (p[2] - bounds.center[2]) / r_base;
        let rad_norm = (dx * dx + dy * dy + dz * dz).sqrt().clamp(0.0, 1.0);
        let cid = graph.node_cluster.get(i).copied().unwrap_or(0);

        // Top hubs pull toward the bright galactic core; other nodes spiral outward along their arm.
        let r = (0.08 + 0.94 * rad_norm.powf(0.80) * (1.0 - 0.42 * deg_i)).clamp(0.04, 1.15);
        let arm_idx = cid % num_arms;
        let arm_base = arm_idx as f32 * (TAU / num_arms as f32);
        // Trailing logarithmic-style winding (`-r`) so outer arms sweep naturally behind
        // clockwise orbital drift (`+yaw`) instead of leading forward.
        let local_angle = dz.atan2(dx) * 0.28;
        let scatter = (hash_unit(i, 37) - 0.5) * (0.38 + 0.26 * r);
        let theta = arm_base - r * 3.15 + local_angle + scatter;

        // Disk thickness: bulging luminous core tapering to a razor-crisp outer spiral disk.
        let bulge = 0.24 * (-r * 2.6).exp() + 0.045;
        let y = (dy * 0.65 + (hash_unit(i, 41) - 0.5) * 0.65) * bulge * 2.2;
        let (s, c) = theta.sin_cos();
        out.push([r * c, y, r * s]);
    }
    out
}

/// Chronological 3D helix: conversations unwind smoothly from oldest (bottom) to newest (top)
/// while radial angle and ribbon offset preserve semantic cluster neighborhoods.
fn generate_time_helix(graph: &Graph, bounds: Bounds) -> Vec<[f32; 3]> {
    let n = graph.nodes.len();
    let r_base = bounds.radius.max(1e-3);

    // Rank nodes chronologically so unevenly spaced chat history still forms an even, graceful helix.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        graph.nodes[a]
            .create_time
            .total_cmp(&graph.nodes[b].create_time)
            .then_with(|| a.cmp(&b))
    });
    let mut rank_t = vec![0.5f32; n];
    let denom = (n.saturating_sub(1)).max(1) as f32;
    for (pos, &idx) in order.iter().enumerate() {
        rank_t[idx] = pos as f32 / denom;
    }

    let (min_t, max_t) = graph.time_span;
    let span = (max_t - min_t).max(1.0);
    let turns = 3.75f32;

    let mut out = Vec::with_capacity(n);
    for (i, &rt) in rank_t.iter().enumerate() {
        let p = graph.base_positions[i];
        let dx = (p[0] - bounds.center[0]) / r_base;
        let dy = (p[1] - bounds.center[1]) / r_base;
        let dz = (p[2] - bounds.center[2]) / r_base;

        // Blend 65% chronological rank + 35% true linear timestamp so bursts stay airy and readable.
        let linear_t = ((graph.nodes[i].create_time - min_t) / span).clamp(0.0, 1.0) as f32;
        let t = 0.65 * rt + 0.35 * linear_t;

        let cid = graph.node_cluster.get(i).copied().unwrap_or(0);
        let cluster_phase = graph.clusters.get(cid).map_or(0.0, |c| c.hue_slot * TAU * 0.45);
        let semantic_ang = dz.atan2(dx) * 0.35;

        let theta = t * turns * TAU + cluster_phase + semantic_ang;
        let tube_r = 0.56 + 0.28 * (dx * dx + dz * dz).sqrt().clamp(0.0, 1.0) + (hash_unit(i, 53) - 0.5) * 0.12;
        let y = (t * 2.0 - 1.0) * 1.18 + dy * 0.09;
        let (s, c) = theta.sin_cos();
        out.push([tube_r * c, y, tube_r * s]);
    }
    out
}

/// Floating 3D topic islands: separates semantic communities onto well-spaced Fibonacci-sphere
/// archipelago coordinates while preserving each cluster's internal 3D semantic geometry.
fn generate_archipelago(graph: &Graph, bounds: Bounds) -> Vec<[f32; 3]> {
    let n = graph.nodes.len();
    let num_clusters = graph.clusters.len().max(1);
    let r_base = bounds.radius.max(1e-3);

    // Compute per-cluster base centroid and internal radius so each island packs cleanly.
    let mut c_sum = vec![[0.0f32; 3]; num_clusters];
    let mut c_cnt = vec![0usize; num_clusters];
    for (i, &p) in graph.base_positions.iter().enumerate() {
        let cid = graph.node_cluster.get(i).copied().unwrap_or(0).min(num_clusters - 1);
        for (dst, &val) in c_sum[cid].iter_mut().zip(&p) {
            *dst += val;
        }
        c_cnt[cid] += 1;
    }
    let c_mean: Vec<[f32; 3]> = c_sum
        .iter()
        .zip(&c_cnt)
        .map(|(s, &cnt)| {
            let inv = 1.0 / cnt.max(1) as f32;
            [s[0] * inv, s[1] * inv, s[2] * inv]
        })
        .collect();

    let mut c_spread = vec![1e-3f32; num_clusters];
    for i in 0..n {
        let cid = graph.node_cluster.get(i).copied().unwrap_or(0).min(num_clusters - 1);
        let d = Vec3Arr::sub(graph.base_positions[i], c_mean[cid]).len();
        c_spread[cid] = c_spread[cid].max(d);
    }

    // Place cluster island centers using a blend of their original semantic direction and
    // Fibonacci-sphere spacing so related islands stay roughly near each other without overlapping.
    let mut island_centers = vec![[0.0f32; 3]; num_clusters];
    for cid in 0..num_clusters {
        let fib = fibonacci_sphere_dir(cid, num_clusters);
        let sem = unit_dir(c_mean[cid], bounds.center, cid);
        let mut dir = [
            0.58 * fib[0] + 0.42 * sem[0],
            0.58 * fib[1] + 0.42 * sem[1],
            0.58 * fib[2] + 0.42 * sem[2],
        ];
        let dlen = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-5);
        for v in &mut dir {
            *v /= dlen;
        }
        // Largest topics sit slightly closer to the main shell; smaller satellites float further out.
        let size_frac = (c_cnt[cid] as f32 / n as f32).sqrt();
        let shell_r = 0.78 + 0.36 * (1.0 - size_frac).clamp(0.0, 1.0) + 0.08 * ((cid % 3) as f32 - 1.0);
        island_centers[cid] = [dir[0] * shell_r, dir[1] * shell_r, dir[2] * shell_r];
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let cid = graph.node_cluster.get(i).copied().unwrap_or(0).min(num_clusters - 1);
        let size_scale = (c_cnt[cid] as f32 / n as f32).cbrt().clamp(0.08, 0.30);
        let island_r = size_scale * 0.82;
        let inv_spread = 1.0 / c_spread[cid].max(r_base * 0.02);
        let local = [
            (graph.base_positions[i][0] - c_mean[cid][0]) * inv_spread * island_r,
            (graph.base_positions[i][1] - c_mean[cid][1]) * inv_spread * island_r,
            (graph.base_positions[i][2] - c_mean[cid][2]) * inv_spread * island_r,
        ];
        let ic = island_centers[cid];
        out.push([ic[0] + local[0], ic[1] + local[1], ic[2] + local[2]]);
    }
    out
}

/// Sculpted 3D neural torus: wraps semantic azimuth continuously around the major ring while
/// vertical elevation and cluster structure wrap around the minor tube cross-section.
fn generate_torus(graph: &Graph, bounds: Bounds) -> Vec<[f32; 3]> {
    let n = graph.nodes.len();
    let deg = normalized_degrees(graph);
    let r_base = bounds.radius.max(1e-3);
    let major_r = 0.78f32;
    let minor_r = 0.34f32;

    let mut out = Vec::with_capacity(n);
    for (i, &deg_i) in deg.iter().enumerate() {
        let p = graph.base_positions[i];
        let dx = (p[0] - bounds.center[0]) / r_base;
        let dy = (p[1] - bounds.center[1]) / r_base;
        let dz = (p[2] - bounds.center[2]) / r_base;
        let rad = (dx * dx + dy * dy + dz * dz).sqrt().clamp(0.0, 1.0);

        let u = dz.atan2(dx);
        let v = (dy.clamp(-1.0, 1.0) * PI) + (rad - 0.5) * 1.6 + (hash_unit(i, 71) - 0.5) * 0.35;
        let tube = minor_r * (0.58 + 0.46 * rad - 0.20 * deg_i).clamp(0.28, 1.10);

        let (su, cu) = u.sin_cos();
        let (sv, cv) = v.sin_cos();
        let ring = major_r + tube * cv;
        out.push([ring * cu, tube * sv, ring * su]);
    }
    out
}

struct Vec3Arr([f32; 3]);

impl Vec3Arr {
    fn sub(a: [f32; 3], b: [f32; 3]) -> Self {
        Self([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
    }

    fn len(self) -> f32 {
        (self.0[0] * self.0[0] + self.0[1] * self.0[1] + self.0[2] * self.0[2]).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::database::sqlite;
    use crate::importer::parser::{Conversation, Message};

    fn sample_graph() -> Graph {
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
        let mut pos = Vec::new();
        for i in 0..24 {
            let conv = Conversation {
                id: format!("c{i}"),
                title: format!("Topic {} chat {i}", i % 4),
                create_time: 1_700_000_000.0 + i as f64 * 86_400.0,
                update_time: 1_700_000_000.0 + i as f64 * 86_400.0,
                messages: vec![Message { role: "user".into(), create_time: None, text: "hello".into() }],
            };
            sqlite::upsert_conversation(&conn, &conv, &[i as u8]).unwrap();
            let ang = i as f64 * 0.5;
            pos.push((format!("c{i}"), [ang.cos() * 10.0, (i as f64 - 12.0) * 0.8, ang.sin() * 10.0]));
        }
        let pos_refs: Vec<(&str, [f64; 3])> = pos.iter().map(|(id, p)| (id.as_str(), *p)).collect();
        let mut edges = Vec::new();
        for i in 0..23 {
            edges.push((format!("c{i}"), format!("c{}", i + 1), 0.92f32));
        }
        let edge_refs: Vec<(&str, &str, f32)> = edges.iter().map(|(a, b, s)| (a.as_str(), b.as_str(), *s)).collect();
        sqlite::replace_graph(&mut conn, &edge_refs, &pos_refs).unwrap();
        Graph::load(&conn).unwrap()
    }

    #[test]
    fn all_brain_structures_produce_finite_normalized_coordinates() {
        let graph = sample_graph();
        let base_bounds = Bounds::of(&graph.base_positions);
        for structure in BrainStructure::ALL {
            let pts = generate(&graph, structure);
            assert_eq!(pts.len(), graph.nodes.len(), "{structure:?} length mismatch");
            for p in &pts {
                assert!(p.iter().all(|v| v.is_finite()), "{structure:?} non-finite coord {p:?}");
            }
            let b = Bounds::of(&pts);
            assert!(
                (b.radius - base_bounds.radius).abs() < base_bounds.radius * 0.15,
                "{structure:?} radius {} drifted from base {}",
                b.radius,
                base_bounds.radius
            );
        }
    }
}
