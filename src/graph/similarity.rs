//! Cosine similarity between conversations and top-K candidate edge selection.
//!
//! A conversation's vector is the token-weighted mean of its segment vectors. For each
//! conversation the closest [`PREFILTER`] by that mean are re-scored as a blend of the
//! mean similarity and the best segment-to-segment match, so a long chat sharing one
//! topic with another still links to it. The top [`NEIGHBORS`] per conversation are kept.

use rayon::prelude::*;

/// Candidate edges kept per conversation; the UI threshold filters within these.
pub const NEIGHBORS: usize = 30;
const PREFILTER: usize = 2 * NEIGHBORS;
const MEAN_WEIGHT: f32 = 0.5;

pub struct ConversationVectors {
    centroid: Vec<f32>,
    /// Segment vectors, concatenated.
    segments: Vec<f32>,
}

impl ConversationVectors {
    /// `segments` yields `(tokens, normalized vector)`; all vectors share one dimension.
    pub fn new(segments: impl IntoIterator<Item = (usize, Vec<f32>)>) -> Self {
        let mut centroid: Vec<f32> = Vec::new();
        let mut all = Vec::new();
        for (tokens, vector) in segments {
            if centroid.is_empty() {
                centroid.resize(vector.len(), 0.0);
            }
            let weight = tokens.max(1) as f32;
            centroid.iter_mut().zip(&vector).for_each(|(c, x)| *c += weight * x);
            all.extend(vector);
        }
        let norm = dot(&centroid, &centroid).sqrt();
        if norm > 0.0 {
            centroid.iter_mut().for_each(|c| *c /= norm);
        }
        Self { centroid, segments: all }
    }

    /// Token-weighted, L2-normalized conversation embedding centroid.
    pub fn centroid(&self) -> &[f32] {
        &self.centroid
    }

    fn best_segment_match(&self, other: &Self) -> f32 {
        let dim = self.centroid.len();
        if dim == 0 || other.centroid.len() != dim || self.segments.is_empty() || other.segments.is_empty() {
            return 0.0;
        }
        self.segments
            .chunks_exact(dim)
            .flat_map(|a| other.segments.chunks_exact(dim).map(move |b| dot(a, b)))
            .fold(f32::MIN, f32::max)
    }
}

/// An undirected edge between conversation indices, `a < b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub similarity: f32,
}

/// Computes the top [`NEIGHBORS`] candidate edges originating from conversation `i`.
fn top_neighbors_for(nodes: &[ConversationVectors], i: usize) -> Vec<Edge> {
    let node = &nodes[i];
    let mut closest: Vec<(f32, usize)> = (0..nodes.len())
        .filter(|&j| j != i)
        .map(|j| (dot(&node.centroid, &nodes[j].centroid), j))
        .collect();
    if closest.len() > PREFILTER {
        closest.select_nth_unstable_by(PREFILTER, |x, y| y.0.total_cmp(&x.0));
        closest.truncate(PREFILTER);
    }
    let mut scored: Vec<(f32, usize)> = closest
        .into_iter()
        .map(|(mean, j)| {
            let best = node.best_segment_match(&nodes[j]);
            (MEAN_WEIGHT * mean + (1.0 - MEAN_WEIGHT) * best, j)
        })
        .collect();
    scored.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
    scored.truncate(NEIGHBORS);
    scored
        .into_iter()
        .map(|(similarity, j)| Edge { a: i.min(j), b: i.max(j), similarity })
        .collect()
}

/// Union of every conversation's top [`NEIGHBORS`], deduplicated and sorted by `(a, b)`.
/// Scores are symmetric, so a pair chosen from both ends carries the same similarity.
pub fn candidate_edges(nodes: &[ConversationVectors]) -> Vec<Edge> {
    let mut edges: Vec<Edge> = (0..nodes.len())
        .into_par_iter()
        .flat_map_iter(|i| top_neighbors_for(nodes, i))
        .collect();
    edges.sort_unstable_by_key(|e| (e.a, e.b));
    edges.dedup_by_key(|e| (e.a, e.b));
    edges
}

/// Incremental `O(targets.len() * N)` candidate edge selection for only the changed/new `targets`.
pub fn candidate_edges_for(nodes: &[ConversationVectors], targets: &[usize]) -> Vec<Edge> {
    let mut edges: Vec<Edge> = if targets.len() <= 1 {
        targets.iter().flat_map(|&i| top_neighbors_for(nodes, i)).collect()
    } else {
        targets.par_iter().flat_map_iter(|&i| top_neighbors_for(nodes, i)).collect()
    };
    edges.sort_unstable_by_key(|e| (e.a, e.b));
    edges.dedup_by_key(|e| (e.a, e.b));
    edges
}

/// Dot product with eight independent accumulators so the compiler can vectorize it.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let (a_chunks, b_chunks) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = a_chunks.remainder().iter().zip(b_chunks.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in a_chunks.zip(b_chunks) {
        for k in 0..8 {
            lanes[k] += x[k] * y[k];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(v: &[f32]) -> Vec<f32> {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / norm).collect()
    }

    #[test]
    fn multi_topic_conversation_links_through_its_matching_segment() {
        let (astro, audio, cats) = (unit(&[1., 0., 0.]), unit(&[0., 1., 0.]), unit(&[0., 0., 1.]));
        let nodes = [
            // Mostly astronomy with a short audio digression.
            ConversationVectors::new([(300, astro.clone()), (100, audio.clone())]),
            ConversationVectors::new([(100, audio.clone())]),
            ConversationVectors::new([(100, cats)]),
        ];
        let edges = candidate_edges(&nodes);
        assert!(edges.windows(2).all(|w| (w[0].a, w[0].b) < (w[1].a, w[1].b)));
        assert!(edges.iter().all(|e| e.a < e.b));

        let score = |a, b| edges.iter().find(|e| (e.a, e.b) == (a, b)).unwrap().similarity;
        let mean = 1.0 / 10f32.sqrt(); // centroid (3, 1, 0) / √10 against (0, 1, 0)
        assert!((score(0, 1) - (0.5 * mean + 0.5)).abs() < 1e-5);
        assert!(score(0, 1) > score(0, 2) && score(0, 1) > score(1, 2));
    }

    #[test]
    fn dot_matches_naive_sum_with_remainder() {
        let a: Vec<f32> = (0..13).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..13).map(|i| (13 - i) as f32).collect();
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert_eq!(dot(&a, &b), naive);
    }
}
