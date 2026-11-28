//! Semantic graph construction, precomputed at import time, plus runtime clustering and
//! fast O(degree) adjacency lookup.

pub mod cluster;
pub mod hierarchy;
pub mod insights;
pub mod layout;
pub mod similarity;
pub mod structure;

use std::collections::HashMap;

use anyhow::Result;
use rusqlite::Connection;

use crate::database::sqlite;
use crate::settings::{LayoutEngine, MergeScope, Settings};
use cluster::Cluster;
use hierarchy::ConceptHierarchy;
use insights::BrainInsights;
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
    rebuild_with(conn, LayoutEngine::ForceAtlas2)
}

/// Recomputes candidate edges and lays out unplaced conversations using `engine`.
pub fn rebuild_with(conn: &mut Connection, engine: LayoutEngine) -> Result<GraphStats> {
    let segments = sqlite::embedded_segments(conn)?;
    let groups: Vec<_> = segments.chunk_by(|a, b| a.conversation_id == b.conversation_id).collect();
    let ids: Vec<&str> = groups.iter().map(|g| g[0].conversation_id.as_str()).collect();
    let vectors: Vec<ConversationVectors> = groups
        .iter()
        .map(|g| ConversationVectors::new(g.iter().map(|s| (s.tokens, s.embedding.clone()))))
        .collect();
    let edges = similarity::candidate_edges(&vectors);

    let stored = sqlite::positions(conn)?;
    let fixed: Vec<Option<[f64; 3]>> = ids.iter().map(|id| stored.get(*id).copied()).collect();
    let placed = fixed.iter().filter(|p| p.is_none()).count();

    let positions = match engine {
        LayoutEngine::EmbeddingPca => {
            let centroids: Vec<&[f32]> = vectors.iter().map(ConversationVectors::centroid).collect();
            let projected = layout::pca_3d(&centroids);
            drop(vectors);
            // Respect any already-pinned positions if doing a partial rebuild.
            fixed.iter().zip(projected).map(|(f, p)| f.unwrap_or(p)).collect()
        }
        LayoutEngine::ForceAtlas2 | LayoutEngine::LinLogWeb => {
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
            layout::layout_with(&fixed, &springs, engine == LayoutEngine::LinLogWeb)
        }
    };

    let edge_rows: Vec<(&str, &str, f32)> = edges.iter().map(|e| (ids[e.a], ids[e.b], e.similarity)).collect();
    let position_rows: Vec<(&str, [f64; 3])> = ids.iter().copied().zip(positions).collect();
    sqlite::replace_graph(conn, &edge_rows, &position_rows)?;
    Ok(GraphStats { nodes: ids.len(), edges: edges.len(), placed })
}

/// Clears all stored coordinates and computes a fresh 3D layout from scratch.
pub fn relayout(conn: &mut Connection) -> Result<GraphStats> {
    relayout_with(conn, LayoutEngine::ForceAtlas2)
}

/// Clears all stored coordinates and computes a fresh 3D layout using `engine`.
pub fn relayout_with(conn: &mut Connection, engine: LayoutEngine) -> Result<GraphStats> {
    sqlite::clear_positions(conn)?;
    rebuild_with(conn, engine)
}

/// Fast incremental `O(k · N)` update for a small batch of newly added or edited conversations.
/// Only scores `changed_ids` (plus any unplaced conversations) against the corpus, patches
/// only their edges in SQLite, and relaxes only unplaced nodes against a static pinned octree.
/// Falls back automatically to full [`rebuild`] when the database has no edges yet or many
/// conversations changed at once.
pub fn update_incremental(conn: &mut Connection, changed_ids: &[String]) -> Result<GraphStats> {
    let existing_edges_count = sqlite::edge_count(conn)?;
    if existing_edges_count == 0 {
        return rebuild(conn);
    }

    let segments = sqlite::embedded_segments(conn)?;
    let groups: Vec<_> = segments.chunk_by(|a, b| a.conversation_id == b.conversation_id).collect();
    let ids: Vec<&str> = groups.iter().map(|g| g[0].conversation_id.as_str()).collect();
    let id_to_idx: HashMap<&str, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let stored = sqlite::positions(conn)?;

    let changed_set: std::collections::HashSet<&str> = changed_ids.iter().map(String::as_str).collect();
    let dirty: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| changed_set.contains(**id) || !stored.contains_key(**id))
        .map(|(i, _)| i)
        .collect();

    if dirty.is_empty() {
        sqlite::patch_graph(conn, &[], &[], &[])?;
        return Ok(GraphStats { nodes: ids.len(), edges: existing_edges_count, placed: 0 });
    }
    if dirty.len() > 250 || dirty.len() * 4 >= ids.len() {
        return rebuild(conn);
    }

    let vectors: Vec<ConversationVectors> = groups
        .iter()
        .map(|g| ConversationVectors::new(g.iter().map(|s| (s.tokens, s.embedding.clone()))))
        .collect();
    let patched_edges = similarity::candidate_edges_for(&vectors, &dirty);
    drop(vectors);

    let dirty_id_strs: Vec<&str> = dirty.iter().map(|&i| ids[i]).collect();
    let patched_edge_rows: Vec<(&str, &str, f32)> =
        patched_edges.iter().map(|e| (ids[e.a], ids[e.b], e.similarity)).collect();

    let fixed: Vec<Option<[f64; 3]>> = ids.iter().map(|id| stored.get(*id).copied()).collect();
    let unplaced_indices: Vec<usize> = dirty.iter().copied().filter(|&i| fixed[i].is_none()).collect();

    let new_positions: Vec<(&str, [f64; 3])> = if unplaced_indices.is_empty() {
        Vec::new()
    } else {
        let dirty_mask: Vec<bool> = (0..ids.len()).map(|i| dirty.binary_search(&i).is_ok()).collect();
        let mut combined_edges: Vec<similarity::Edge> = sqlite::graph_edges(conn)?
            .into_iter()
            .filter_map(|(s, t, sim)| {
                let a = *id_to_idx.get(s.as_str())?;
                let b = *id_to_idx.get(t.as_str())?;
                if dirty_mask[a] || dirty_mask[b] {
                    None
                } else {
                    Some(similarity::Edge { a: a.min(b), b: a.max(b), similarity: sim })
                }
            })
            .collect();
        combined_edges.extend(patched_edges.iter().copied());

        let (low, high) = combined_edges
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), e| (lo.min(e.similarity), hi.max(e.similarity)));
        let springs: Vec<Spring> = combined_edges
            .iter()
            .map(|e| {
                let relative = if high > low { f64::from((e.similarity - low) / (high - low)) } else { 1.0 };
                Spring { a: e.a, b: e.b, weight: relative * relative }
            })
            .collect();
        let positions = layout::layout(&fixed, &springs);
        unplaced_indices.iter().map(|&i| (ids[i], positions[i])).collect()
    };

    let placed = new_positions.len();
    sqlite::patch_graph(conn, &dirty_id_strs, &patched_edge_rows, &new_positions)?;
    Ok(GraphStats { nodes: ids.len(), edges: sqlite::edge_count(conn)?, placed })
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
    /// Original persisted 3D coordinates from SQLite (foundation for live structure morphing).
    pub base_positions: Vec<[f32; 3]>,
    pub edges: Vec<GraphEdge>,
    /// Active displayed semantic clusters (mirrors either `base_clusters` or the active
    /// hierarchical concept cut depending on `Settings::merge_scope`).
    pub clusters: Vec<Cluster>,
    /// Index into `clusters` for each node.
    pub node_cluster: Vec<usize>,
    /// Optional constituent sub-topic names merged into each displayed cluster (for tooltips).
    pub cluster_subtopics: Vec<Vec<String>>,
    /// Original fine-grained semantic communities detected at load time.
    pub base_clusters: Vec<Cluster>,
    /// Original base cluster index per node.
    pub base_node_cluster: Vec<usize>,
    /// Ward hierarchical concept merge tree (`1..=max_concepts`).
    pub hierarchy: ConceptHierarchy,
    /// Map from conversation id to node index.
    id_index: HashMap<String, usize>,
    /// Adjacency list per node, sorted by similarity descending.
    adjacency: Vec<Vec<(usize, f32)>>,
    /// Strongest semantically related earlier conversation per node, used by Timeline Replay
    /// so newly emerging memories physically branch out from the older thoughts that preceded them.
    pub replay_parent: Vec<Option<usize>>,
    /// Candidate-edge similarities, ascending; maps the UI's percentile to a threshold.
    sorted_similarities: Vec<f32>,
    /// Earliest and latest `create_time` across all nodes.
    pub time_span: (f64, f64),
    /// Local timezone offset in seconds (cached at load for Time-of-Day coloring).
    pub local_utc_offset_secs: i64,
    /// Precomputed temporal, volumetric, and topological statistics for the Insights HUD.
    pub insights: BrainInsights,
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
        let base_positions: Vec<[f32; 3]> = nodes.iter().map(|n| n.position).collect();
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

        // For each node, pick its strongest earlier semantic neighbor as its Replay growth parent.
        let replay_parent: Vec<Option<usize>> = (0..nodes.len())
            .map(|i| {
                let t_i = nodes[i].create_time;
                adjacency[i]
                    .iter()
                    .find(|&&(other, _)| nodes[other].create_time < t_i)
                    .map(|&(other, _)| other)
            })
            .collect();

        let (base_clusters, base_node_cluster) = cluster::detect(&nodes, &edges, &sorted_similarities);

        // Load normalized per-conversation embedding centroids for Ward hierarchical concept merging.
        let mut conv_embeddings: Vec<Option<Vec<f32>>> = vec![None; nodes.len()];
        if let Ok(segments) = sqlite::embedded_segments(conn) {
            for group in segments.chunk_by(|a, b| a.conversation_id == b.conversation_id) {
                if let Some(&idx) = id_index.get(group[0].conversation_id.as_str()) {
                    let cv = ConversationVectors::new(group.iter().map(|s| (s.tokens, s.embedding.clone())));
                    conv_embeddings[idx] = Some(cv.centroid().to_vec());
                }
            }
        }
        let cached_protos = hierarchy::load_cached_prototypes(conn);
        let hierarchy = ConceptHierarchy::build(
            &nodes,
            &base_clusters,
            &base_node_cluster,
            &conv_embeddings,
            cached_protos.as_deref(),
        );
        let clusters = base_clusters.clone();
        let node_cluster = base_node_cluster.clone();
        let cluster_subtopics = vec![Vec::new(); clusters.len()];

        let time_span = if nodes.is_empty() {
            (0.0, 0.0)
        } else {
            nodes
                .iter()
                .fold((f64::MAX, f64::MIN), |(lo, hi), n| (lo.min(n.create_time), hi.max(n.create_time)))
        };

        let msg_agg = sqlite::message_aggregate(conn)?;
        let local_offset = sqlite::local_utc_offset_secs(conn);
        let insights = BrainInsights::compute(&nodes, &edges, &adjacency, &id_index, &msg_agg, local_offset);

        Ok(Self {
            nodes,
            base_positions,
            edges,
            clusters,
            node_cluster,
            cluster_subtopics,
            base_clusters,
            base_node_cluster,
            hierarchy,
            id_index,
            adjacency,
            replay_parent,
            sorted_similarities,
            time_span,
            local_utc_offset_secs: local_offset,
            insights,
        })
    }

    /// Synchronizes `self.clusters`, `self.node_cluster`, and `self.cluster_subtopics` with the
    /// active concept-merge settings (`MergeScope::PoolsAndTopics` vs `MergeScope::PoolsOnly`).
    pub fn sync_merge_view(&mut self, settings: &Settings) {
        let positions: Vec<[f32; 3]> = self.nodes.iter().map(|n| n.position).collect();
        match settings.merge_scope {
            MergeScope::PoolsAndTopics if !self.hierarchy.is_empty() => {
                let cut = self.hierarchy.cut(
                    settings.concept_merge_count as usize,
                    settings.merge_label_style,
                    &positions,
                );
                self.clusters = cut.clusters;
                self.node_cluster = cut.node_cluster;
                self.cluster_subtopics = cut.subtopics;
            }
            _ => {
                self.clusters = self.base_clusters.clone();
                self.node_cluster = self.base_node_cluster.clone();
                self.cluster_subtopics = vec![Vec::new(); self.clusters.len()];
                self.refresh_cluster_centroids(&positions);
            }
        }
    }

    fn refresh_cluster_centroids(&mut self, positions: &[[f32; 3]]) {
        if self.clusters.is_empty() {
            return;
        }
        let mut sums = vec![[0.0f32; 3]; self.clusters.len()];
        let mut counts = vec![0usize; self.clusters.len()];
        for (i, &p) in positions.iter().enumerate() {
            if let Some(&cid) = self.node_cluster.get(i)
                && cid < sums.len()
            {
                for k in 0..3 {
                    sums[cid][k] += p[k];
                }
                counts[cid] += 1;
            }
        }
        for (c, (sum, cnt)) in self.clusters.iter_mut().zip(sums.into_iter().zip(counts)) {
            if cnt > 0 {
                let inv = 1.0 / cnt as f32;
                c.centroid = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            }
        }
    }

    /// Updates displayed node coordinates (e.g. during live brain structure morphing) and
    /// refreshes every cluster's 3D centroid so floating badges and FocusCluster stay locked on.
    pub fn apply_positions(&mut self, positions: &[[f32; 3]]) {
        if positions.len() != self.nodes.len() {
            return;
        }
        for (node, &p) in self.nodes.iter_mut().zip(positions) {
            node.position = p;
        }
        self.refresh_cluster_centroids(positions);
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

    #[cfg(test)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::importer::chunker::Chunk;
    use crate::importer::parser::{Conversation, Message};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn insert_embedded(conn: &Connection, id: &str, vec: &[f32]) {
        let conv = Conversation {
            id: id.into(),
            title: id.into(),
            create_time: 1000.0,
            update_time: 1000.0,
            messages: vec![Message { role: "user".into(), create_time: Some(1000.0), text: id.into() }],
        };
        sqlite::upsert_conversation(conn, &conv, id.as_bytes()).unwrap();
        sqlite::insert_segments(conn, id, &[Chunk { text: id.into(), tokens: 10 }]).unwrap();
        let pending = sqlite::PendingSegment { conversation_id: id.into(), seq: 0, text: id.into() };
        sqlite::store_embedding(conn, &pending, vec).unwrap();
    }

    #[test]
    fn incremental_update_places_new_node_and_preserves_pinned_positions() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("chat_brain_inc_graph_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("test.db");
        let mut conn = sqlite::open(&db_path).unwrap();

        // Initial 6 pinned nodes in two clusters.
        for i in 0..3 {
            insert_embedded(&conn, &format!("a{i}"), &[1.0, 0.0, 0.0, 0.0]);
        }
        for i in 0..3 {
            insert_embedded(&conn, &format!("b{i}"), &[0.0, 1.0, 0.0, 0.0]);
        }
        let initial = rebuild(&mut conn).unwrap();
        assert_eq!(initial.nodes, 6);
        let before_pos = sqlite::positions(&conn).unwrap();

        // Add 1 new conversation close to cluster A and run incremental update.
        insert_embedded(&conn, "a_new", &[0.98, 0.2, 0.0, 0.0]);
        let stats = update_incremental(&mut conn, &["a_new".to_owned()]).unwrap();
        assert_eq!(stats.nodes, 7);
        assert_eq!(stats.placed, 1);

        let after_pos = sqlite::positions(&conn).unwrap();
        assert!(after_pos.contains_key("a_new"));
        for (id, pos) in &before_pos {
            assert_eq!(after_pos.get(id), Some(pos), "pinned node {id} moved during incremental update");
        }
        assert!(!sqlite::graph_is_stale(&conn).unwrap());

        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
