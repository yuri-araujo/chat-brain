//! Force-directed layout in three dimensions over the candidate edges. Existing positions
//! are kept fixed during incremental updates so the graph stays stable between imports.
//!
//! Forces follow ForceAtlas2: nodes repel with `mass_i * mass_j / distance` (mass grows
//! with weighted degree, which spreads hubs apart), springs pull with `weight * distance`,
//! and a weak constant gravity keeps disconnected groups in view. Repulsion uses a
//! Barnes–Hut octree, so each iteration costs O(n log n).

use rayon::prelude::*;

pub type Point = [f64; 3];

pub struct Spring {
    pub a: usize,
    pub b: usize,
    /// In `0..=1`.
    pub weight: f64,
}

const ITERATIONS: usize = 400;
const REPULSION: f64 = 1.0;
const GRAVITY: f64 = 0.05;
/// Barnes–Hut accuracy: a cell is approximated when `size / distance < THETA`.
const THETA: f64 = 0.9;
/// Typical distance between neighbours; seeds initial placement and step sizes.
const SPACING: f64 = 1.0;

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn length(v: Point) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Radius of a ball holding `n` nodes at roughly [`SPACING`] apart.
fn spread(n: usize) -> f64 {
    SPACING * (n.max(1) as f64).cbrt() * 1.5
}

/// Positions for every node using standard balanced ForceAtlas2. `fixed[i] = Some(p)` pins
/// node `i` at `p`; the rest are placed near their pinned neighbours and then relaxed.
pub fn layout(fixed: &[Option<Point>], springs: &[Spring]) -> Vec<Point> {
    layout_with(fixed, springs, false)
}

/// Positions for every node. When `linlog` is true, uses high-tension LinLog-style logarithmic
/// spring attraction and stronger hub repulsion to pull semantic communities into crisp knots
/// joined by long axonal filaments.
pub fn layout_with(fixed: &[Option<Point>], springs: &[Spring], linlog: bool) -> Vec<Point> {
    let n = fixed.len();
    let movable: Vec<bool> = fixed.iter().map(Option::is_none).collect();
    let movable_indices: Vec<usize> = (0..n).filter(|&i| movable[i]).collect();
    if movable_indices.is_empty() {
        return fixed.iter().map(|p| p.unwrap()).collect();
    }

    let rep_scale = if linlog { 1.65 } else { REPULSION };
    let grav_scale = if linlog { 0.032 } else { GRAVITY };
    let spring_scale = if linlog { 2.4 } else { 1.0 };

    let mut mass = vec![1.0; n];
    for spring in springs {
        mass[spring.a] += spring.weight;
        mass[spring.b] += spring.weight;
    }
    let mut positions = initial_positions(fixed, springs);
    let radius = spread(n);

    // Only springs touching at least one movable node can move any body.
    let active_springs: Vec<Spring> = springs
        .iter()
        .filter(|s| movable[s.a] || movable[s.b])
        .map(|s| Spring { a: s.a, b: s.b, weight: s.weight })
        .collect();

    // Fast incremental path: when a small batch of new nodes is added onto an already-pinned
    // graph, build the Barnes-Hut octree of pinned nodes ONCE and compute exact pairwise repulsion
    // among the few movable nodes. Avoids 400 full-graph octree rebuilds (~100x faster).
    if movable_indices.len() <= 128 && movable_indices.len() < n {
        let mut pinned_positions = Vec::with_capacity(n - movable_indices.len());
        let mut pinned_mass = Vec::with_capacity(n - movable_indices.len());
        for i in 0..n {
            if !movable[i] {
                pinned_positions.push(positions[i]);
                pinned_mass.push(mass[i]);
            }
        }
        let pinned_tree = Octree::build(&pinned_positions, &pinned_mass);
        let mut forces = vec![[0.0; 3]; n];
        for iteration in 0..ITERATIONS {
            for &i in &movable_indices {
                let p = positions[i];
                let mi = mass[i];
                let mut rep = pinned_tree.repulsion_at(p, mi, &pinned_positions, &pinned_mass, rep_scale);
                let strength = rep_scale * mi;
                for &j in &movable_indices {
                    if j == i {
                        continue;
                    }
                    let d = sub(p, positions[j]);
                    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 1e-9 * SPACING;
                    let mj = mass[j];
                    for k in 0..3 {
                        rep[k] += d[k] * strength * mj / d2;
                    }
                }
                let pull = grav_scale * mi / length(p).max(1e-9);
                forces[i] = [0, 1, 2].map(|k| rep[k] - p[k] * pull);
            }
            for &Spring { a, b, weight } in &active_springs {
                let d = sub(positions[b], positions[a]);
                let coeff = spring_coeff(d, weight, linlog, spring_scale);
                if movable[a] {
                    for k in 0..3 {
                        forces[a][k] += coeff * d[k];
                    }
                }
                if movable[b] {
                    for k in 0..3 {
                        forces[b][k] -= coeff * d[k];
                    }
                }
            }
            let max_step = 0.1 * radius * (1.0 - iteration as f64 / ITERATIONS as f64) + 1e-3 * SPACING;
            for &i in &movable_indices {
                let f = forces[i].map(|f| f / mass[i]);
                let size = length(f);
                if size > 0.0 {
                    let scale = size.min(max_step) / size;
                    for k in 0..3 {
                        positions[i][k] += f[k] * scale;
                    }
                }
            }
        }
        return positions;
    }

    let mut forces = vec![[0.0; 3]; n];
    for iteration in 0..ITERATIONS {
        let tree = Octree::build(&positions, &mass);
        forces.par_iter_mut().enumerate().filter(|(i, _)| movable[*i]).for_each(|(i, force)| {
            let p = positions[i];
            let repulsion = tree.repulsion(i, &positions, &mass, rep_scale);
            let pull = grav_scale * mass[i] / length(p).max(1e-9);
            *force = [0, 1, 2].map(|k| repulsion[k] - p[k] * pull);
        });
        for &Spring { a, b, weight } in &active_springs {
            let d = sub(positions[b], positions[a]);
            let coeff = spring_coeff(d, weight, linlog, spring_scale);
            for k in 0..3 {
                forces[a][k] += coeff * d[k];
                forces[b][k] -= coeff * d[k];
            }
        }

        // Linear cooling: large moves early to untangle, small ones late to settle.
        let max_step = 0.1 * radius * (1.0 - iteration as f64 / ITERATIONS as f64) + 1e-3 * SPACING;
        for &i in &movable_indices {
            let f = forces[i].map(|f| f / mass[i]);
            let size = length(f);
            if size > 0.0 {
                let scale = size.min(max_step) / size;
                for k in 0..3 {
                    positions[i][k] += f[k] * scale;
                }
            }
        }
    }
    positions
}

#[inline]
fn spring_coeff(d: Point, weight: f64, linlog: bool, spring_scale: f64) -> f64 {
    if !linlog {
        return weight * spring_scale;
    }
    let dist = length(d).max(1e-6);
    // High-tension LinLog: strong local cohesion (`weight^1.35`) with logarithmic long-range pull
    // so dense communities form compact ganglia separated by long axonal bridges.
    spring_scale * weight.powf(1.35) * (1.0 + dist).ln() / dist
}

/// Projects high-dimensional conversation embeddings directly onto their top 3 Principal Components
/// via parallel power iteration with Gram-Schmidt deflation, scaled to match `spread(n)`.
pub fn pca_3d(vectors: &[&[f32]]) -> Vec<Point> {
    let n = vectors.len();
    if n == 0 {
        return Vec::new();
    }
    let dim = vectors[0].len();
    if dim == 0 || n == 1 {
        return vec![[0.0; 3]; n];
    }

    let mut mean = vec![0.0f64; dim];
    for v in vectors {
        for (m, &x) in mean.iter_mut().zip(v.iter()) {
            *m += f64::from(x);
        }
    }
    let inv_n = 1.0 / n as f64;
    for m in &mut mean {
        *m *= inv_n;
    }

    // Center vectors once so every power-iteration step is a clean parallel dot + saxpy.
    let centered: Vec<Vec<f64>> = vectors
        .par_iter()
        .map(|v| v.iter().zip(&mean).map(|(&x, &m)| f64::from(x) - m).collect())
        .collect();

    let mut rng = SplitMix64(0x2026_03ca);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(3);
    for _comp in 0..3 {
        let mut q: Vec<f64> = (0..dim).map(|_| rng.next_f64() - 0.5).collect();
        orthonormalize(&mut q, &basis);
        for _ in 0..28 {
            // Multiply by covariance matrix X^T X: w = sum_i (x_i · q) * x_i
            let mut w = centered
                .par_iter()
                .fold(
                    || vec![0.0f64; dim],
                    |mut acc, row| {
                        let proj: f64 = row.iter().zip(&q).map(|(a, b)| a * b).sum();
                        for (dst, &val) in acc.iter_mut().zip(row) {
                            *dst += proj * val;
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0f64; dim],
                    |mut a, b| {
                        for (dst, src) in a.iter_mut().zip(b) {
                            *dst += src;
                        }
                        a
                    },
                );
            if !orthonormalize(&mut w, &basis) {
                break;
            }
            q = w;
        }
        basis.push(q);
    }

    let mut pts: Vec<Point> = centered
        .par_iter()
        .enumerate()
        .map(|(i, row)| {
            let mut p = [0.0f64; 3];
            for k in 0..3 {
                p[k] = row.iter().zip(&basis[k]).map(|(a, b)| a * b).sum();
            }
            // Tiny deterministic micro-offset so identical embeddings never collide on one pixel.
            let mut r = SplitMix64(0x9e37_79b9_7f4a_7c15 ^ i as u64);
            for coord in &mut p {
                *coord += (r.next_f64() - 0.5) * 1e-4;
            }
            p
        })
        .collect();

    // Scale to match the ForceAtlas2 characteristic spread so camera framing & zoom stay consistent.
    let target_r = spread(n) * 3.2;
    let rms = (pts.iter().map(|p| p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sum::<f64>() / n as f64).sqrt();
    if rms > 1e-9 {
        let scale = target_r / rms;
        for p in &mut pts {
            for coord in p {
                *coord *= scale;
            }
        }
    }
    pts
}

fn orthonormalize(v: &mut [f64], basis: &[Vec<f64>]) -> bool {
    for b in basis {
        let proj: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
        for (x, &y) in v.iter_mut().zip(b) {
            *x -= proj * y;
        }
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        return false;
    }
    for x in v.iter_mut() {
        *x /= norm;
    }
    true
}

/// Pinned nodes stay put; a new node starts at the weighted mean of its pinned
/// neighbours, or at a random point in a ball sized for the graph if it has none.
fn initial_positions(fixed: &[Option<Point>], springs: &[Spring]) -> Vec<Point> {
    let n = fixed.len();
    let mut anchor = vec![[0.0; 4]; n]; // weighted x, y, z, total weight
    for &Spring { a, b, weight } in springs {
        for (node, other) in [(a, b), (b, a)] {
            if let (None, Some(p)) = (fixed[node], fixed[other]) {
                for k in 0..3 {
                    anchor[node][k] += weight * p[k];
                }
                anchor[node][3] += weight;
            }
        }
    }
    let mut rng = SplitMix64(0x5eed);
    let radius = spread(n);
    (0..n)
        .map(|i| {
            if let Some(p) = fixed[i] {
                return p;
            }
            let [x, y, z, w] = anchor[i];
            let (center, reach) = if w > 0.0 { ([x / w, y / w, z / w], SPACING) } else { ([0.0; 3], radius) };
            let offset = rng.in_unit_ball();
            [0, 1, 2].map(|k| center[k] + reach * offset[k])
        })
        .collect()
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn in_unit_ball(&mut self) -> Point {
        loop {
            let p = [0; 3].map(|_| 2.0 * self.next_f64() - 1.0);
            if length(p) <= 1.0 {
                return p;
            }
        }
    }
}

const NO_CHILD: u32 = u32::MAX;
const LEAF_BODIES: usize = 4;
const MAX_DEPTH: u32 = 24;

struct Cell {
    center_of_mass: Point,
    mass: f64,
    size: f64,
    children: [u32; 8],
    /// Range in `Octree::order` holding this cell's bodies.
    bodies: (u32, u32),
}

struct Octree {
    cells: Vec<Cell>,
    order: Vec<u32>,
}

impl Octree {
    fn build(positions: &[Point], mass: &[f64]) -> Self {
        let (mut min, mut max) = ([f64::MAX; 3], [f64::MIN; 3]);
        for p in positions {
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        let size = (0..3).map(|k| max[k] - min[k]).fold(1e-9, f64::max);
        let mut tree = Self { cells: Vec::new(), order: (0..positions.len() as u32).collect() };
        tree.build_cell(positions, mass, 0, positions.len(), min, size, 0);
        tree
    }

    #[allow(clippy::too_many_arguments)]
    fn build_cell(
        &mut self,
        positions: &[Point],
        mass: &[f64],
        start: usize,
        end: usize,
        origin: Point,
        size: f64,
        depth: u32,
    ) -> u32 {
        let mut total = 0.0;
        let mut weighted = [0.0; 3];
        for &i in &self.order[start..end] {
            let m = mass[i as usize];
            total += m;
            for k in 0..3 {
                weighted[k] += m * positions[i as usize][k];
            }
        }
        let index = self.cells.len() as u32;
        self.cells.push(Cell {
            center_of_mass: weighted.map(|w| w / total),
            mass: total,
            size,
            children: [NO_CHILD; 8],
            bodies: (start as u32, end as u32),
        });
        if end - start <= LEAF_BODIES || depth >= MAX_DEPTH {
            return index;
        }

        let half = size / 2.0;
        let mid = origin.map(|o| o + half);
        let octant = |i: &u32| {
            let p = positions[*i as usize];
            usize::from(p[0] >= mid[0]) | usize::from(p[1] >= mid[1]) << 1 | usize::from(p[2] >= mid[2]) << 2
        };
        self.order[start..end].sort_unstable_by_key(octant);
        let mut first = start;
        for q in 0..8 {
            let last = first + self.order[first..end].partition_point(|i| octant(i) == q);
            if last > first {
                let child_origin = [0, 1, 2].map(|k| origin[k] + half * ((q >> k) & 1) as f64);
                let child = self.build_cell(positions, mass, first, last, child_origin, half, depth + 1);
                self.cells[index as usize].children[q] = child;
            }
            first = last;
        }
        index
    }

    fn repulsion(&self, body: usize, positions: &[Point], mass: &[f64], rep_scale: f64) -> Point {
        self.repulsion_inner(Some(body), positions[body], mass[body], positions, mass, rep_scale)
    }

    fn repulsion_at(&self, p: Point, body_mass: f64, positions: &[Point], mass: &[f64], rep_scale: f64) -> Point {
        self.repulsion_inner(None, p, body_mass, positions, mass, rep_scale)
    }

    fn repulsion_inner(
        &self,
        skip_body: Option<usize>,
        p: Point,
        body_mass: f64,
        positions: &[Point],
        mass: &[f64],
        rep_scale: f64,
    ) -> Point {
        let strength = rep_scale * body_mass;
        let mut force = [0.0; 3];
        let mut push = |d: Point, m: f64| {
            // |F| = strength * m / |d| along the unit vector, i.e. d * strength * m / |d|².
            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 1e-9 * SPACING;
            for k in 0..3 {
                force[k] += d[k] * strength * m / d2;
            }
        };
        // Max depth is 24 and at most 7 extra siblings are pushed per level, so 256 never overflows.
        let mut stack = [0u32; 256];
        let mut top = 1usize;
        while top > 0 {
            top -= 1;
            let cell = &self.cells[stack[top] as usize];
            let d = sub(p, cell.center_of_mass);
            if cell.children == [NO_CHILD; 8] {
                for &other in &self.order[cell.bodies.0 as usize..cell.bodies.1 as usize] {
                    let other = other as usize;
                    if Some(other) != skip_body {
                        push(sub(p, positions[other]), mass[other]);
                    }
                }
            } else if cell.size * cell.size < THETA * THETA * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) {
                push(d, cell.mass);
            } else {
                for &c in &cell.children {
                    if c != NO_CHILD && top < stack.len() {
                        stack[top] = c;
                        top += 1;
                    }
                }
            }
        }
        force
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clique(nodes: std::ops::Range<usize>) -> Vec<Spring> {
        nodes
            .clone()
            .flat_map(|a| (a + 1..nodes.end).map(move |b| Spring { a, b, weight: 1.0 }))
            .collect()
    }

    fn distance(p: Point, q: Point) -> f64 {
        length(sub(p, q))
    }

    fn centroid(points: &[Point]) -> Point {
        let n = points.len() as f64;
        [0, 1, 2].map(|k| points.iter().map(|p| p[k]).sum::<f64>() / n)
    }

    #[test]
    fn separates_unconnected_clusters_in_all_three_dimensions() {
        // Two dense groups joined by one weak edge.
        let mut springs = clique(0..8);
        springs.extend(clique(8..16));
        springs.push(Spring { a: 0, b: 8, weight: 0.05 });
        let positions = layout(&[None; 16], &springs);

        let (left, right) = positions.split_at(8);
        let (cl, cr) = (centroid(left), centroid(right));
        let spread = left.iter().map(|&p| distance(p, cl)).chain(right.iter().map(|&p| distance(p, cr))).fold(0.0, f64::max);
        assert!(distance(cl, cr) > 2.0 * spread, "gap {} vs spread {spread}", distance(cl, cr));
        let depth = positions.iter().map(|p| p[2]).fold(f64::MIN, f64::max) - positions.iter().map(|p| p[2]).fold(f64::MAX, f64::min);
        assert!(depth > 0.5, "the layout uses the third axis, got depth {depth}");
    }

    #[test]
    fn keeps_pinned_nodes_and_places_new_node_by_its_neighbour() {
        let mut fixed = vec![Some([-10.0, 0.0, 2.0]), Some([10.0, 0.0, -2.0]), None];
        let springs = [Spring { a: 0, b: 2, weight: 1.0 }];
        let positions = layout(&fixed, &springs);
        assert_eq!(positions[0], [-10.0, 0.0, 2.0]);
        assert_eq!(positions[1], [10.0, 0.0, -2.0]);
        assert!(distance(positions[2], positions[0]) < distance(positions[2], positions[1]));

        fixed[2] = Some(positions[2]);
        assert_eq!(layout(&fixed, &springs), positions, "fully pinned input is returned as is");
    }

    #[test]
    fn linlog_separates_clusters_and_pca_projects_embeddings_in_3d() {
        let mut springs = clique(0..8);
        springs.extend(clique(8..16));
        springs.push(Spring { a: 0, b: 8, weight: 0.05 });
        let linlog = layout_with(&[None; 16], &springs, true);
        let (left, right) = linlog.split_at(8);
        assert!(distance(centroid(left), centroid(right)) > 1.0);

        let vecs = [
            vec![1.0, 0.1, 0.0, 0.0],
            vec![0.95, 0.15, 0.02, 0.0],
            vec![0.0, 1.0, 0.1, 0.0],
            vec![0.05, 0.96, 0.08, 0.0],
            vec![0.0, 0.0, 1.0, 0.1],
            vec![0.02, 0.04, 0.94, 0.15],
        ];
        let refs: Vec<&[f32]> = vecs.iter().map(Vec::as_slice).collect();
        let projected = pca_3d(&refs);
        assert_eq!(projected.len(), 6);
        assert!(projected.iter().all(|p| p.iter().all(|v| v.is_finite())));
        assert!(distance(projected[0], projected[1]) < distance(projected[0], projected[2]));
        assert!(distance(projected[2], projected[3]) < distance(projected[2], projected[4]));
    }
}
