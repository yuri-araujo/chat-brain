//! Lightweight community detection and automatic topic naming over the similarity graph.
//!
//! Uses deterministic weighted Label Propagation over the strongest links to group
//! semantically related conversations into clusters, then extracts concise multilingual
//! TF-IDF labels from each cluster's titles so zoomed-out views read like a map of topics.

use std::collections::{HashMap, HashSet};

use super::{GraphEdge, Node};

/// A detected semantic community of conversations.
#[derive(Clone, Debug)]
pub struct Cluster {
    pub id: usize,
    pub label: String,
    pub centroid: [f32; 3],
    pub size: usize,
    /// Stable hue slot (`0..1`) assigned across clusters for perceptually distinct colors.
    pub hue_slot: f32,
}

const MAX_ITERATIONS: usize = 25;
/// Top fraction of candidate edges used to form communities (keeps clusters crisp).
const EDGE_SHARE: f32 = 0.22;

/// Detects communities and labels them. Returns `(clusters sorted largest-first, cluster id per node)`.
pub fn detect(nodes: &[Node], edges: &[GraphEdge], sorted_similarities: &[f32]) -> (Vec<Cluster>, Vec<usize>) {
    let n = nodes.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let threshold = match sorted_similarities.len() {
        0 => 0.0,
        len => {
            let idx = (((1.0 - EDGE_SHARE) * len as f32) as usize).min(len - 1);
            sorted_similarities[idx]
        }
    };
    let max_sim = sorted_similarities.last().copied().unwrap_or(1.0);
    let range = (max_sim - threshold).max(1e-6);

    let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    for e in edges {
        if e.similarity < threshold {
            continue;
        }
        let w = ((e.similarity - threshold) / range).clamp(0.05, 1.0);
        let weight = w * w + 0.05;
        let (a, b) = (e.a as usize, e.b as usize);
        adj[a].push((b, weight));
        adj[b].push((a, weight));
    }

    // Weighted label propagation with deterministic pseudo-random visitation order.
    let mut labels: Vec<usize> = (0..n).collect();
    let mut order: Vec<usize> = (0..n).collect();
    let mut scores: HashMap<usize, f32> = HashMap::new();

    for iter in 0..MAX_ITERATIONS {
        // Deterministic Fisher-Yates shuffle per iteration so propagation isn't order-biased.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(iter as u64 + 1);
        for i in (1..n).rev() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = (seed >> 33) as usize % (i + 1);
            order.swap(i, j);
        }

        let mut changed = 0usize;
        for &u in &order {
            if adj[u].is_empty() {
                continue;
            }
            scores.clear();
            for &(v, w) in &adj[u] {
                *scores.entry(labels[v]).or_insert(0.0) += w;
            }
            // Pick highest total weight; tie-break deterministically by smaller label id.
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

    // Group members by label, then merge tiny fragments (<= 2 nodes) into their strongest
    // neighboring larger cluster so the map isn't cluttered with dozens of micro-clusters.
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &l in &labels {
        *counts.entry(l).or_insert(0) += 1;
    }
    let min_cluster = (n / 120).clamp(3, 6);
    for u in 0..n {
        if counts[&labels[u]] >= min_cluster || adj[u].is_empty() {
            continue;
        }
        if let Some((_, best)) = adj[u]
            .iter()
            .filter(|&&(v, _)| counts[&labels[v]] >= min_cluster)
            .map(|&(v, w)| (w, labels[v]))
            .max_by(|a, b| a.0.total_cmp(&b.0))
        {
            let old = labels[u];
            if let Some(c) = counts.get_mut(&old) {
                *c = c.saturating_sub(1);
            }
            *counts.entry(best).or_insert(0) += 1;
            labels[u] = best;
        }
    }

    // Collect members per surviving label, sorted largest first.
    let mut by_label: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, &l) in labels.iter().enumerate() {
        by_label.entry(l).or_default().push(i);
    }
    let mut groups: Vec<Vec<usize>> = by_label.into_values().collect();
    groups.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));

    // Compute document frequency of title terms across all conversations for TF-IDF naming.
    let mut doc_freq: HashMap<String, usize> = HashMap::new();
    let node_terms: Vec<Vec<String>> = nodes.iter().map(|node| title_terms(&node.title)).collect();
    for terms in &node_terms {
        let unique: HashSet<&str> = terms.iter().map(String::as_str).collect();
        for t in unique {
            *doc_freq.entry(t.to_owned()).or_insert(0) += 1;
        }
    }
    let total_docs = (n as f32).max(1.0);

    // Golden-angle hue spacing ensures neighboring rank clusters get well-separated hues.
    const GOLDEN_RATIO_CONJUGATE: f32 = 0.618_034;

    let mut node_cluster = vec![0usize; n];
    let mut clusters = Vec::with_capacity(groups.len());
    for (id, members) in groups.into_iter().enumerate() {
        let mut centroid = [0.0f32; 3];
        let mut term_freq: HashMap<&str, usize> = HashMap::new();
        for &i in &members {
            node_cluster[i] = id;
            for (c, &p) in centroid.iter_mut().zip(&nodes[i].position) {
                *c += p;
            }
            for term in &node_terms[i] {
                *term_freq.entry(term.as_str()).or_insert(0) += 1;
            }
        }
        let inv = 1.0 / members.len() as f32;
        for c in &mut centroid {
            *c *= inv;
        }

        let label = pick_cluster_label(&term_freq, &doc_freq, total_docs, &members, nodes);
        let hue_slot = (id as f32 * GOLDEN_RATIO_CONJUGATE).fract();
        clusters.push(Cluster { id, label, centroid, size: members.len(), hue_slot });
    }

    (clusters, node_cluster)
}

fn pick_cluster_label(
    term_freq: &HashMap<&str, usize>,
    doc_freq: &HashMap<String, usize>,
    total_docs: f32,
    members: &[usize],
    nodes: &[Node],
) -> String {
    let mut scored: Vec<(&str, f32)> = term_freq
        .iter()
        .filter(|&(_, &tf)| tf >= 2 || members.len() <= 3)
        .map(|(&term, &tf)| {
            let df = doc_freq.get(term).copied().unwrap_or(1) as f32;
            let idf = ((total_docs + 1.0) / (df + 1.0)).ln() + 1.0;
            (term, (tf as f32) * idf)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    let mut chosen: Vec<String> = Vec::new();
    let mut chosen_raw: Vec<&str> = Vec::new();
    for (term, _) in scored {
        // Avoid near-duplicate stems like "cat" + "cats" or "shader" + "shaders" (case-insensitive).
        if chosen_raw.iter().any(|&c| c.starts_with(term) || term.starts_with(c)) {
            continue;
        }
        chosen_raw.push(term);
        chosen.push(title_case(term));
        if chosen.len() == 2 {
            break;
        }
    }

    if !chosen.is_empty() {
        return chosen.join(" · ");
    }
    // Fallback to the first non-empty conversation title in the cluster.
    members
        .iter()
        .map(|&i| nodes[i].title.trim())
        .find(|t| !t.is_empty())
        .map(|t| t.chars().take(24).collect())
        .unwrap_or_else(|| "Misc".to_owned())
}

pub(crate) fn title_terms(title: &str) -> Vec<String> {
    title
        .split(|c: char| !c.is_alphanumeric() && c != '+' && c != '#')
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .filter(|w| w.chars().count() >= 3 && !w.chars().all(|c| c.is_ascii_digit()) && !is_stopword(w))
        .collect()
}

pub(crate) fn title_case(word: &str) -> String {
    // Keep common short acronyms uppercase if purely ASCII (e.g. sql, api, css, gpu, llm).
    if matches!(
        word,
        "api" | "sql" | "css" | "html" | "gpu" | "cpu" | "llm" | "llms" | "rag" | "cli" | "git" | "ssh" | "dns" | "tcp" | "udp" | "http" | "json" | "onnx" | "wgpu" | "egui" | "ui" | "ux" | "ai" | "ml" | "cv" | "3d" | "2d" | "os" | "win32" | "aws" | "gcp" | "ios" | "jwt" | "npm" | "tsx" | "gpt" | "csp" | "ds2" | "ds3" | "rpg" | "fps" | "vr"
    ) {
        return word.to_uppercase();
    }
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        // English common & chat-title filler
        "the" | "and" | "for" | "with" | "from" | "that" | "this" | "into" | "about" | "your" | "what"
            | "when" | "where" | "which" | "while" | "how" | "why" | "can" | "could" | "would" | "should"
            | "help" | "question" | "request" | "issue" | "error" | "fix" | "fixing" | "new" | "chat"
            | "conversation" | "untitled" | "using" | "make" | "create" | "build" | "guide" | "tips"
            | "ideas" | "explanation" | "explain" | "explained" | "summary" | "overview" | "review" | "check" | "setup"
            | "comparison" | "compare" | "best" | "good" | "better" | "way" | "ways" | "get" | "getting" | "use"
            | "not" | "are" | "was" | "were" | "have" | "has" | "had" | "does" | "did" | "will" | "out" | "off"
            | "over" | "under" | "difference" | "meaning" | "list" | "info" | "details" | "simple" | "quick"
            | "need" | "want" | "find" | "work" | "working" | "problem" | "problems" | "update" | "change"
            // Portuguese / Spanish common stopwords (multilingual-e5-small)
            | "para" | "com" | "sem" | "por" | "que" | "uma" | "uns" | "umas" | "dos" | "das" | "nos"
            | "nas" | "como" | "sobre" | "mais" | "muito" | "entre" | "pelo" | "pela" | "isso" | "este"
            | "esta" | "esse" | "essa" | "ajuda" | "duvida" | "dúvida" | "criar" | "fazer" | "erro"
            | "comparar" | "comparação" | "comparacao" | "explicação" | "explicacao" | "explicar"
            | "diferença" | "diferenca" | "melhor" | "melhores" | "qual" | "quais" | "onde" | "quando"
            | "porque" | "pode" | "posso" | "quero" | "preciso" | "entender" | "resumo" | "dicas"
            | "análise" | "analise" | "significado" | "traduzir" | "tradução" | "traducao" | "bom" | "boa"
            | "los" | "las" | "del" | "con" | "sin" | "pero" | "ayuda" | "hacer"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: &str, title: &str, pos: [f32; 3]) -> Node {
        Node { id: id.into(), title: title.into(), create_time: 0.0, update_time: 0.0, position: pos }
    }

    #[test]
    fn separates_two_communities_and_extracts_distinct_labels() {
        let nodes = vec![
            node("a0", "Rust borrow checker", [-5.0, 0.0, 0.0]),
            node("a1", "Rust async tokio", [-4.8, 0.2, 0.0]),
            node("a2", "Rust wgpu pipeline", [-5.2, -0.1, 0.0]),
            node("a3", "Rust cargo workspace", [-4.9, 0.1, 0.2]),
            node("b0", "Sourdough bread hydration", [5.0, 0.0, 0.0]),
            node("b1", "Sourdough starter feeding", [5.2, 0.1, 0.0]),
            node("b2", "Sourdough crust baking", [4.8, -0.2, 0.0]),
            node("b3", "Sourdough flour ratios", [5.1, 0.0, -0.1]),
        ];
        let mut edges = Vec::new();
        for base in [0u32, 4] {
            for i in 0..4 {
                for j in (i + 1)..4 {
                    edges.push(GraphEdge { a: base + i, b: base + j, similarity: 0.92 });
                }
            }
        }
        edges.push(GraphEdge { a: 0, b: 4, similarity: 0.50 });
        let mut sims: Vec<f32> = edges.iter().map(|e| e.similarity).collect();
        sims.sort_unstable_by(f32::total_cmp);

        let (clusters, map) = detect(&nodes, &edges, &sims);
        assert_eq!(clusters.len(), 2);
        assert!(map[0..4].iter().all(|&c| c == map[0]));
        assert!(map[4..8].iter().all(|&c| c == map[4]));
        assert_ne!(map[0], map[4]);
        let labels: Vec<&str> = clusters.iter().map(|c| c.label.as_str()).collect();
        assert!(labels.iter().any(|l| l.contains("Rust")), "got {labels:?}");
        assert!(labels.iter().any(|l| l.contains("Sourdough")), "got {labels:?}");
    }
}
