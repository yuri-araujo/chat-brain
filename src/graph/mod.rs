//! Semantic graph construction, precomputed at import time, plus runtime clustering and
//! fast O(degree) adjacency lookup.

pub mod cluster;
pub mod layout;
pub mod similarity;

use std::collections::HashMap;

use anyhow::Result;
use rusqlite::Connection;

use crate::database::sqlite;
use cluster::Cluster;
use layout::Spring;
use similarity::ConversationVectors;

pub struct GraphStats {
    pub nodes: usize,
    pub edges: usize,
    /// Nodes without a stored position that the layout placed.
    pub placed: usize,
}

/// Recomputes candidate edges from the stored embeddings and lays out conversations that
/// have no position yet, leaving existing positions untouched.
pub fn rebuild(conn: &mut Connection) -> Result<GraphStats> {
    let segments = sqlite::embedded_segments(conn)?;
    let groups: Vec<_> = segments.chunk_by(|a, b| a.conversation_id == b.conversation_id).collect();
    let ids: Vec<&str> = groups.iter().map(|g| g[0].conversation_id.as_str()).collect();
    let vectors: Vec<ConversationVectors> = groups
        .iter()
        .map(|g| ConversationVectors::new(g.iter().map(|s| (s.tokens, s.embedding.clone()))))
        .collect();
    let edges = similarity::candidate_edges(&vectors);
    drop(vectors);

    // e5 similarities cluster in a narrow band, so spring strength uses each edge's place
    // within the observed range, squared so the strongest links dominate the layout.
    let (low, high) = edges
        .iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), e| (lo.min(e.similarity), hi.max(e.similarity)));
    let springs: Vec<Spring> = edges
        .iter()
        .map(|e| {
            let relative = if high > low { f64::from((e.similarity - low) / (high - low)) } else { 1.0 };
            Spring { a: e.a, b: e.b, weight: relative * relative }
        })
        .collect();

    let stored = sqlite::positions(conn)?;
    let fixed: Vec<Option<[f64; 3]>> = ids.iter().map(|id| stored.get(*id).copied()).collect();
    let placed = fixed.iter().filter(|p| p.is_none()).count();
    let positions = layout::layout(&fixed, &springs);

    let edge_rows: Vec<(&str, &str, f32)> = edges.iter().map(|e| (ids[e.a], ids[e.b], e.similarity)).collect();
    let position_rows: Vec<(&str, [f64; 3])> = ids.iter().copied().zip(positions).collect();
    sqlite::replace_graph(conn, &edge_rows, &position_rows)?;
    Ok(GraphStats { nodes: ids.len(), edges: edges.len(), placed })
}

/// Clears all stored coordinates and computes a fresh 3D layout from scratch.
pub fn relayout(conn: &mut Connection) -> Result<GraphStats> {
    sqlite::clear_positions(conn)?;
    rebuild(conn)
}

pub struct Node {
    pub id: String,
    pub title: String,
    pub create_time: f64,
    pub update_time: f64,
    pub position: [f32; 3],
}

pub struct GraphEdge {
    pub a: u32,
    pub b: u32,
    pub similarity: f32,
}

/// The laid-out graph as the viewer needs it.
pub struct Graph {
    pub nodes: Vec<Node>,
    pub edges: Vec<GraphEdge>,
    /// Detected semantic clusters, largest first.
    pub clusters: Vec<Cluster>,
    /// Index into `clusters` for each node.
    pub node_cluster: Vec<usize>,
    /// Map from conversation id to node index.
    id_index: HashMap<String, usize>,
    /// Adjacency list per node, sorted by similarity descending.
    adjacency: Vec<Vec<(usize, f32)>>,
    /// Candidate-edge similarities, ascending; maps the UI's percentile to a threshold.
    sorted_similarities: Vec<f32>,
    /// Earliest and latest `create_time` across all nodes.
    pub time_span: (f64, f64),
}

impl Graph {
    pub fn load(conn: &Connection) -> Result<Self> {
        let nodes: Vec<Node> = sqlite::graph_nodes(conn)?
            .into_iter()
            .map(|row| Node {
                id: row.id,
                title: row.title,
                create_time: row.create_time,
                update_time: row.update_time,
                position: row.position.map(|v| v as f32),
            })
            .collect();
        let id_index: HashMap<String, usize> =
            nodes.iter().enumerate().map(|(i, n)| (n.id.clone(), i)).collect();
        let mut edges: Vec<GraphEdge> = sqlite::graph_edges(conn)?
            .into_iter()
            .filter_map(|(source, target, similarity)| {
                let a = *id_index.get(&source)? as u32;
                let b = *id_index.get(&target)? as u32;
                Some(GraphEdge { a, b, similarity })
            })
            .collect();
        // Sort descending by similarity once at load so any threshold cutoff is an O(log E)
        // contiguous prefix slice (`&edges[..visible_edge_count(threshold)]`) with zero allocations.
        edges.sort_unstable_by(|x, y| y.similarity.total_cmp(&x.similarity));
        let sorted_similarities: Vec<f32> = edges.iter().rev().map(|e| e.similarity).collect();

        let mut adjacency: Vec<Vec<(usize, f32)>> = vec![Vec::new(); nodes.len()];
        for e in &edges {
            let (a, b) = (e.a as usize, e.b as usize);
            adjacency[a].push((b, e.similarity));
            adjacency[b].push((a, e.similarity));
        }
        for list in &mut adjacency {
            list.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
        }

        let (clusters, node_cluster) = cluster::detect(&nodes, &edges, &sorted_similarities);

        let time_span = if nodes.is_empty() {
            (0.0, 0.0)
        } else {
            nodes
                .iter()
                .fold((f64::MAX, f64::MIN), |(lo, hi), n| (lo.min(n.create_time), hi.max(n.create_time)))
        };

        Ok(Self { nodes, edges, clusters, node_cluster, id_index, adjacency, sorted_similarities, time_span })
    }

    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.id_index.get(id).copied()
    }

    /// Similarity below which a `hidden` fraction (`0..=1`) of the candidate edges falls.
    pub fn threshold_for(&self, hidden: f32) -> f32 {
        match self.sorted_similarities.len() {
            0 => 0.0,
            n => self.sorted_similarities[((hidden.clamp(0.0, 1.0) * n as f32) as usize).min(n - 1)],
        }
    }

    pub fn max_similarity(&self) -> f32 {
        self.sorted_similarities.last().copied().unwrap_or(1.0)
    }

    /// Number of leading edges in `self.edges` (sorted descending) with `similarity >= threshold`, in O(log E).
    pub fn visible_edge_count(&self, threshold: f32) -> usize {
        self.edges.partition_point(|e| e.similarity >= threshold)
    }

    pub fn positions(&self) -> Vec<[f32; 3]> {
        self.nodes.iter().map(|n| n.position).collect()
    }

    /// The `limit` most similar conversations to `node`, strongest first (O(1) slice copy).
    pub fn neighbors(&self, node: usize, limit: usize) -> Vec<(usize, f32)> {
        self.adjacency
            .get(node)
            .map(|list| list.iter().copied().take(limit).collect())
            .unwrap_or_default()
    }

    /// Similarity between two nodes if a candidate edge joins them.
    pub fn similarity_between(&self, a: usize, b: usize) -> Option<f32> {
        self.adjacency.get(a)?.iter().find(|&&(other, _)| other == b).map(|&(_, sim)| sim)
    }

    /// All candidate neighbors of `node` (sorted strongest first).
    pub fn adjacency_of(&self, node: usize) -> &[(usize, f32)] {
        self.adjacency.get(node).map(Vec::as_slice).unwrap_or(&[])
    }
}
