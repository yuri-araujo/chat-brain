//! Hierarchical agglomerative concept clustering (Ward dendrogram) over conversation
//! embeddings, enabling an instant `1..=max` concept-merge slider with sensible multi-level
//! labels (Auto Umbrella + Keywords blend, Broad Umbrella concepts, or TF-IDF Keywords).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::Result;
use rusqlite::Connection;

use super::cluster::{Cluster, title_case, title_terms};
use super::Node;
use crate::database::sqlite;
use crate::importer::embeddings::{DIM, Embedder, load_tokenizer};
use crate::settings::MergeLabelStyle;

/// Maximum fine leaf topics in the merge slider (`1..=leaf_count`).
pub const MAX_CONCEPT_LEAVES: usize = 64;
const PROTOTYPE_META_KEY: &str = "concept_prototypes_v1";
const GOLDEN_RATIO_CONJUGATE: f32 = 0.618_034;

/// Curated broad semantic umbrella concepts: `(display_label, e5_description, fallback_keywords)`.
const CONCEPT_PROTOTYPES: &[(&str, &str, &[&str])] = &[
    (
        "AI & LLMs",
        "artificial intelligence large language models ChatGPT Claude prompts agents fine tuning transformers tokens",
        &["gpt", "llm", "llms", "claude", "openai", "prompt", "agent", "model", "ai", "ollama", "token", "rag"],
    ),
    (
        "AI Art & Diffusion",
        "Stable Diffusion ComfyUI LoRA checkpoints image generation ControlNet Danbooru prompts upscaling",
        &["comfyui", "lora", "diffusion", "danbooru", "checkpoint", "controlnet", "flux", "sdxl", "img2img"],
    ),
    (
        "Roleplay & Characters",
        "SillyTavern character cards roleplay dialogue persona lorebook fictional characters storytellers",
        &["sillytavern", "tavern", "character", "persona", "lorebook", "roleplay", "kuro", "rp", "char"],
    ),
    (
        "Web & Frontend",
        "React TypeScript JavaScript CSS HTML Next.js Vite Tailwind web development UI components browser",
        &["react", "css", "html", "tailwind", "nextjs", "vite", "typescript", "javascript", "dom", "frontend", "web"],
    ),
    (
        "Mobile & Apps",
        "React Native Expo Android iOS Gradle APK Flutter mobile app development build emulator",
        &["expo", "android", "gradle", "ios", "apk", "mobile", "flutter", "react-native", "emulator"],
    ),
    (
        "Systems & Rust",
        "Rust Cargo C++ systems programming memory safety compilers wgpu shaders GPU rendering performance",
        &["rust", "cargo", "wgpu", "shader", "shaders", "egui", "cpp", "win32", "memory", "compiler", "gpu"],
    ),
    (
        "Backend & APIs",
        "Python Node.js backend REST API GraphQL authentication servers SQLite PostgreSQL databases queries",
        &["api", "sql", "sqlite", "postgres", "backend", "server", "python", "node", "query", "auth", "http", "json"],
    ),
    (
        "DevOps & Git",
        "Git branches commits merge pull requests GitHub Docker Linux shell scripts SSH deployment CI",
        &["git", "branch", "commit", "github", "docker", "linux", "ssh", "bash", "powershell", "deploy", "version"],
    ),
    (
        "Visual Art & Drawing",
        "Clip Studio Paint digital painting illustration drawing brushes anatomy perspective sketching art",
        &["csp", "clip", "brush", "drawing", "painting", "sketch", "illustration", "art", "anatomy", "lineart", "color"],
    ),
    (
        "UI & Visual Design",
        "graphic design typography color palettes layout branding animation motion graphics Figma UX",
        &["design", "ui", "ux", "figma", "font", "typography", "palette", "layout", "icon", "logo", "theme"],
    ),
    (
        "3D & Game Dev",
        "Blender 3D modeling Unity Unreal Godot game development meshes textures lighting rendering",
        &["blender", "unity", "godot", "unreal", "3d", "mesh", "texture", "rigging", "game", "webgl"],
    ),
    (
        "Gaming",
        "video games Dark Souls Elden Ring RPG builds boss guides walkthroughs Steam mods gaming",
        &["ds2", "ds3", "souls", "elden", "rpg", "game", "gaming", "boss", "build", "steam", "mod", "quest"],
    ),
    (
        "Hardware & PC",
        "PC hardware CPU GPU RAM SSD motherboard monitors overclocking cooling laptops electronics",
        &["cpu", "gpu", "ram", "ssd", "monitor", "pc", "nvidia", "amd", "intel", "laptop", "hardware", "bios"],
    ),
    (
        "Creative Writing",
        "fiction creative writing worldbuilding novels poetry plots dialogue scripts storytelling",
        &["story", "novel", "plot", "worldbuilding", "writing", "script", "poem", "dialogue", "lore", "chapter"],
    ),
    (
        "Anime & Entertainment",
        "anime manga movies television shows cinema reviews recommendations pop culture",
        &["anime", "manga", "movie", "film", "series", "episode", "show", "cinema", "netflix"],
    ),
    (
        "Music & Audio",
        "music production songs guitar piano audio mixing synthesizers headphones sound design",
        &["music", "audio", "song", "guitar", "piano", "synth", "sound", "mixing", "spotify", "headphone"],
    ),
    (
        "Cooking & Food",
        "cooking recipes baking ingredients sauces meals nutrition coffee kitchen culinária receitas",
        &["recipe", "receita", "panqueca", "molho", "chocolate", "bread", "sourdough", "coffee", "cooking", "food", "bolo"],
    ),
    (
        "Science & Astronomy",
        "physics astronomy space telescopes biology chemistry neuroscience scientific research nature",
        &["telescópio", "telescope", "space", "physics", "quantum", "biology", "chemistry", "science", "astronomy"],
    ),
    (
        "Math & Logic",
        "mathematics calculus linear algebra statistics probability geometry algorithms proofs",
        &["math", "algebra", "calculus", "matrix", "vector", "statistics", "probability", "algorithm", "geometry"],
    ),
    (
        "Health & Fitness",
        "health workout exercise sleep nutrition posture medicine ergonomics wellbeing saúde treino",
        &["health", "saúde", "saude", "workout", "treino", "sleep", "sono", "diet", "gym", "muscle", "vitamina"],
    ),
    (
        "Finance & Career",
        "personal finance investing taxes salary career resume interviews business freelancing negócios",
        &["finance", "invest", "salary", "resume", "interview", "career", "business", "tax", "imposto", "dinheiro", "banco"],
    ),
    (
        "Travel & Outdoors",
        "travel trips hiking trails maps geography cities flights hotels nature trilha viagem",
        &["travel", "viagem", "trilha", "hiking", "map", "city", "flight", "hotel", "brasil", "praia"],
    ),
    (
        "Language & Study",
        "language learning English Portuguese Japanese grammar vocabulary translation studying",
        &["english", "inglês", "ingles", "japanese", "português", "grammar", "vocab", "study", "estudo", "curso"],
    ),
    (
        "Philosophy & Culture",
        "philosophy history psychology society ethics religion literature ideas debate cultura história",
        &["philosophy", "filosofia", "history", "história", "historia", "psychology", "psicologia", "ethics", "society"],
    ),
    (
        "Everyday & Reference",
        "daily life shopping household advice troubleshooting products local services Brasil cotidiano",
        &["brasil", "casa", "compra", "produto", "serviço", "servico", "rotina", "daily", "shopping", "home"],
    ),
];

/// One node in the Ward binary concept merge tree (`0..leaf_count` are leaves;
/// `leaf_count..2*leaf_count - 1` are internal merge nodes in exact merge order).
#[derive(Clone, Debug)]
struct HierarchyNode {
    left: Option<usize>,
    right: Option<usize>,
    size: usize,
    embedding: Vec<f32>,
    tfidf_terms: Vec<String>,
    sub_topics: Vec<String>,
    umbrella_idx: usize,
    hue_slot: f32,
}

/// Complete hierarchical concept merge tree for a [`super::Graph`].
#[derive(Clone, Debug, Default)]
pub struct ConceptHierarchy {
    leaf_count: usize,
    /// Leaf index (`0..leaf_count`) for every graph node `0..n`.
    node_leaf: Vec<u16>,
    nodes: Vec<HierarchyNode>,
    /// True once real `multilingual-e5-small` prototype vectors have been applied.
    pub prototypes_ready: bool,
}

/// Result of slicing the hierarchy to exactly `k` merged concepts.
pub struct HierarchyCut {
    pub clusters: Vec<Cluster>,
    pub node_cluster: Vec<usize>,
    pub subtopics: Vec<Vec<String>>,
}

impl ConceptHierarchy {
    /// Maximum number of fine concepts exposed by the slider (`>= 1` when graph is non-empty).
    pub fn max_concepts(&self) -> usize {
        self.leaf_count.max(usize::from(!self.node_leaf.is_empty()))
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Builds the balanced semantic leaves and full Ward merge tree from the graph's
    /// conversations, base clusters, and stored embeddings (falling back to 3D positions
    /// if embeddings are absent, e.g. in lightweight unit tests).
    pub fn build(
        nodes: &[Node],
        base_clusters: &[Cluster],
        base_node_cluster: &[usize],
        embeddings: &[Option<Vec<f32>>],
        cached_prototypes: Option<&[Vec<f32>]>,
    ) -> Self {
        let n = nodes.len();
        if n == 0 {
            return Self::default();
        }
        let dim = embeddings.iter().flatten().next().map_or(0, Vec::len);
        let vec_of = |i: usize| -> Vec<f32> {
            if dim > 0 {
                if let Some(Some(v)) = embeddings.get(i)
                    && v.len() == dim
                {
                    return v.clone();
                }
                vec![0.0; dim]
            } else {
                let p = nodes[i].position;
                normalize_vec(&[p[0], p[1], p[2]])
            }
        };
        let eff_dim = if dim > 0 { dim } else { 3 };

        // Step 1: Collect base clusters, split any giant clusters (> n / 12) via fast 2-means
        // so the merge tree can progressively divide big topics instead of stalling on one monolith.
        let mut raw_groups: Vec<Vec<usize>> = vec![Vec::new(); base_clusters.len().max(1)];
        for i in 0..n {
            let cid = base_node_cluster.get(i).copied().unwrap_or(0);
            if cid < raw_groups.len() {
                raw_groups[cid].push(i);
            } else {
                raw_groups[0].push(i);
            }
        }
        raw_groups.retain(|g| !g.is_empty());

        let min_leaf_size = if n >= 200 { 8 } else if n >= 30 { 3 } else { 1 };
        let max_leaf_size = (n / 12).max(24);

        let mut leaves: Vec<Vec<usize>> = Vec::new();
        let mut orphans: Vec<usize> = Vec::new();
        for g in raw_groups {
            if g.len() < min_leaf_size {
                orphans.extend(g);
            } else if g.len() > max_leaf_size && n >= 48 {
                split_large_group(g, max_leaf_size, eff_dim, &vec_of, &mut leaves);
            } else {
                leaves.push(g);
            }
        }
        if leaves.is_empty() {
            leaves.push((0..n).collect());
            orphans.clear();
        }

        // Compute normalized centroid for every initial leaf, then fold tiny orphan fragments into
        // their highest-cosine semantic leaf so K = 1 covers 100% of conversations cleanly.
        let mut leaf_sums: Vec<Vec<f32>> = leaves
            .iter()
            .map(|members| {
                let mut acc = vec![0.0f32; eff_dim];
                for &i in members {
                    let v = vec_of(i);
                    for (dst, &x) in acc.iter_mut().zip(&v) {
                        *dst += x;
                    }
                }
                acc
            })
            .collect();
        let mut leaf_units: Vec<Vec<f32>> = leaf_sums.iter().map(|s| normalize_vec(s)).collect();

        for idx in orphans {
            let v = vec_of(idx);
            let best = leaf_units
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| dot(a, &v).total_cmp(&dot(b, &v)).then_with(|| ib.cmp(ia)))
                .map_or(0, |(i, _)| i);
            leaves[best].push(idx);
            for (dst, &x) in leaf_sums[best].iter_mut().zip(&v) {
                *dst += x;
            }
        }
        for (unit, sum) in leaf_units.iter_mut().zip(&leaf_sums) {
            *unit = normalize_vec(sum);
        }

        // Cap leaves to `MAX_CONCEPT_LEAVES` via Ward pre-merges so the slider stays crisp (`<= 64`).
        let target_max = MAX_CONCEPT_LEAVES.min(n.max(1));
        while leaves.len() > target_max {
            let Some((a, b)) = best_ward_pair(&leaves, &leaf_units) else {
                break;
            };
            let removed_members = leaves.swap_remove(b);
            let removed_sum = leaf_sums.swap_remove(b);
            leaf_units.swap_remove(b);
            let target_a = if a == leaves.len() { b } else { a };
            leaves[target_a].extend(removed_members);
            for (dst, &x) in leaf_sums[target_a].iter_mut().zip(&removed_sum) {
                *dst += x;
            }
            leaf_units[target_a] = normalize_vec(&leaf_sums[target_a]);
        }

        // Sort final leaves largest-first for deterministic golden-angle hues.
        let mut leaf_order: Vec<usize> = (0..leaves.len()).collect();
        leaf_order.sort_unstable_by(|&a, &b| leaves[b].len().cmp(&leaves[a].len()).then_with(|| leaves[a][0].cmp(&leaves[b][0])));
        let leaves: Vec<Vec<usize>> = leaf_order.iter().map(|&i| std::mem::take(&mut leaves[i])).collect();
        let leaf_sums: Vec<Vec<f32>> = leaf_order.iter().map(|&i| std::mem::take(&mut leaf_sums[i])).collect();
        let leaf_units: Vec<Vec<f32>> = leaf_order.iter().map(|&i| std::mem::take(&mut leaf_units[i])).collect();

        let leaf_count = leaves.len();
        let mut node_leaf = vec![0u16; n];
        for (l_idx, members) in leaves.iter().enumerate() {
            for &i in members {
                node_leaf[i] = l_idx as u16;
            }
        }

        // Precompute document frequencies across all conversation titles for crisp TF-IDF naming.
        let node_terms: Vec<Vec<String>> = nodes.iter().map(|node| title_terms(&node.title)).collect();
        let mut doc_freq: HashMap<&str, usize> = HashMap::new();
        for terms in &node_terms {
            let unique: HashSet<&str> = terms.iter().map(String::as_str).collect();
            for t in unique {
                *doc_freq.entry(t).or_insert(0) += 1;
            }
        }
        let total_docs = (n as f32).max(1.0);

        // Build leaf `HierarchyNode`s (`0..leaf_count`).
        let mut tree_nodes: Vec<HierarchyNode> = Vec::with_capacity(leaf_count * 2);
        let mut active: Vec<usize> = Vec::with_capacity(leaf_count);
        let mut active_members: Vec<Vec<usize>> = Vec::with_capacity(leaf_count * 2);
        let mut active_sums: Vec<Vec<f32>> = Vec::with_capacity(leaf_count * 2);

        for (l_idx, members) in leaves.into_iter().enumerate() {
            let tfidf = extract_tfidf_terms(&members, &node_terms, &doc_freq, total_docs, nodes);
            let emb = if dim > 0 { leaf_units[l_idx].clone() } else { Vec::new() };
            let umbrella_idx = pick_umbrella(&emb, &tfidf, cached_prototypes);
            let label_str = format_tfidf(&tfidf, 2);
            tree_nodes.push(HierarchyNode {
                left: None,
                right: None,
                size: members.len(),
                embedding: emb,
                tfidf_terms: tfidf,
                sub_topics: vec![label_str],
                umbrella_idx,
                hue_slot: (l_idx as f32 * GOLDEN_RATIO_CONJUGATE).fract(),
            });
            active.push(l_idx);
            active_members.push(members);
            active_sums.push(leaf_sums[l_idx].clone());
        }

        // Step 2: Ward hierarchical agglomerative merges from `leaf_count` down to `1`.
        let mut active_units: Vec<Vec<f32>> = active_sums.iter().map(|s| normalize_vec(s)).collect();
        while active.len() > 1 {
            let mut best = (0usize, 1usize);
            let mut best_cost = f32::MAX;
            for (a, &na_id) in active.iter().enumerate() {
                let na = tree_nodes[na_id].size as f32;
                for (b, &nb_id) in active.iter().enumerate().skip(a + 1) {
                    let nb = tree_nodes[nb_id].size as f32;
                    let sim = dot(&active_units[na_id], &active_units[nb_id]).clamp(-1.0, 1.0);
                    let cost = (1.0 - sim) * (na * nb) / (na + nb);
                    if cost < best_cost {
                        best_cost = cost;
                        best = (a, b);
                    }
                }
            }
            let (ai, bi) = best;
            let id_b = active.swap_remove(bi);
            let id_a = active[if ai == active.len() { bi } else { ai }];
            let slot_a = if ai == active.len() { bi } else { ai };

            let mut merged_members = Vec::with_capacity(active_members[id_a].len() + active_members[id_b].len());
            merged_members.extend_from_slice(&active_members[id_a]);
            merged_members.extend_from_slice(&active_members[id_b]);

            let mut merged_sum = vec![0.0f32; eff_dim];
            for d in 0..eff_dim {
                merged_sum[d] = active_sums[id_a][d] + active_sums[id_b][d];
            }
            let merged_unit = normalize_vec(&merged_sum);
            let tfidf = extract_tfidf_terms(&merged_members, &node_terms, &doc_freq, total_docs, nodes);
            let emb = if dim > 0 { merged_unit.clone() } else { Vec::new() };
            let umbrella_idx = pick_umbrella(&emb, &tfidf, cached_prototypes);

            // Preserve top constituent sub-topics (larger child first) for hover tooltips.
            let (big, small) = if tree_nodes[id_a].size >= tree_nodes[id_b].size {
                (id_a, id_b)
            } else {
                (id_b, id_a)
            };
            let mut sub_topics = Vec::with_capacity(4);
            for s in tree_nodes[big].sub_topics.iter().chain(&tree_nodes[small].sub_topics) {
                if !sub_topics.contains(s) {
                    sub_topics.push(s.clone());
                    if sub_topics.len() == 4 {
                        break;
                    }
                }
            }

            let new_id = tree_nodes.len();
            // Inherit the larger child's hue slot so merging keeps colors visually steady!
            let hue_slot = tree_nodes[big].hue_slot;
            tree_nodes.push(HierarchyNode {
                left: Some(id_a),
                right: Some(id_b),
                size: merged_members.len(),
                embedding: emb,
                tfidf_terms: tfidf,
                sub_topics,
                umbrella_idx,
                hue_slot,
            });
            active[slot_a] = new_id;
            active_members.push(merged_members);
            active_sums.push(merged_sum);
            active_units.push(merged_unit);
        }

        Self {
            leaf_count,
            node_leaf,
            nodes: tree_nodes,
            prototypes_ready: cached_prototypes.is_some(),
        }
    }

    /// Updates umbrella category labels across every node in the tree once `multilingual-e5-small`
    /// prototype embeddings are computed and cached.
    pub fn apply_prototypes(&mut self, proto_vecs: &[Vec<f32>]) {
        if proto_vecs.len() != CONCEPT_PROTOTYPES.len() {
            return;
        }
        for node in &mut self.nodes {
            node.umbrella_idx = pick_umbrella(&node.embedding, &node.tfidf_terms, Some(proto_vecs));
        }
        self.prototypes_ready = true;
    }

    /// Slices the merge tree at exactly `k` merged concept groups (`1..=max_concepts`) in O(N).
    pub fn cut(&self, k: usize, style: MergeLabelStyle, positions: &[[f32; 3]]) -> HierarchyCut {
        let n = self.node_leaf.len();
        if n == 0 || self.nodes.is_empty() || self.leaf_count == 0 {
            return HierarchyCut { clusters: Vec::new(), node_cluster: Vec::new(), subtopics: Vec::new() };
        }
        let target_k = k.clamp(1, self.leaf_count);
        let merges_to_apply = self.leaf_count - target_k;
        let max_active_id = self.leaf_count + merges_to_apply;

        // Roots of the forest after the first `merges_to_apply` Ward merges are the nodes in
        // `0..max_active_id` that have NOT been merged into a parent within `leaf_count..max_active_id`.
        let mut is_merged = vec![false; max_active_id];
        for id in self.leaf_count..max_active_id {
            if let Some(l) = self.nodes[id].left {
                is_merged[l] = true;
            }
            if let Some(r) = self.nodes[id].right {
                is_merged[r] = true;
            }
        }
        let mut root_ids: Vec<usize> = (0..max_active_id).filter(|&id| !is_merged[id]).collect();
        root_ids.sort_unstable_by(|&a, &b| self.nodes[b].size.cmp(&self.nodes[a].size).then_with(|| a.cmp(&b)));

        // Map every leaf `0..leaf_count` to its owning group index `0..root_ids.len()`.
        let mut leaf_to_group = vec![0usize; self.leaf_count];
        let mut stack = Vec::new();
        for (group_idx, &root) in root_ids.iter().enumerate() {
            stack.clear();
            stack.push(root);
            while let Some(cur) = stack.pop() {
                if cur < self.leaf_count {
                    leaf_to_group[cur] = group_idx;
                } else {
                    if let Some(l) = self.nodes[cur].left {
                        stack.push(l);
                    }
                    if let Some(r) = self.nodes[cur].right {
                        stack.push(r);
                    }
                }
            }
        }

        let g_count = root_ids.len();
        let mut node_cluster = vec![0usize; n];
        let mut sums = vec![[0.0f32; 3]; g_count];
        let mut counts = vec![0usize; g_count];
        for i in 0..n {
            let g = leaf_to_group[usize::from(self.node_leaf[i])];
            node_cluster[i] = g;
            if let Some(p) = positions.get(i) {
                for c in 0..3 {
                    sums[g][c] += p[c];
                }
                counts[g] += 1;
            }
        }

        // Count duplicate umbrella categories in this cut so Umbrella / Blend mode automatically
        // disambiguates sibling groups sharing a broad category (e.g. `AI & LLMs · ComfyUI`).
        let mut umbrella_freq: HashMap<usize, usize> = HashMap::new();
        for &rid in &root_ids {
            *umbrella_freq.entry(self.nodes[rid].umbrella_idx).or_insert(0) += 1;
        }

        let mut clusters = Vec::with_capacity(g_count);
        let mut subtopics = Vec::with_capacity(g_count);
        for (gid, &rid) in root_ids.iter().enumerate() {
            let h = &self.nodes[rid];
            let centroid = if counts[gid] > 0 {
                let inv = 1.0 / counts[gid] as f32;
                [sums[gid][0] * inv, sums[gid][1] * inv, sums[gid][2] * inv]
            } else {
                [0.0; 3]
            };
            let dup_umbrella = umbrella_freq.get(&h.umbrella_idx).copied().unwrap_or(0) > 1;
            let label = format_merged_label(h, g_count, style, dup_umbrella);
            clusters.push(Cluster {
                id: gid,
                label,
                centroid,
                size: h.size,
                hue_slot: h.hue_slot,
            });
            subtopics.push(h.sub_topics.clone());
        }

        HierarchyCut { clusters, node_cluster, subtopics }
    }
}

fn format_merged_label(node: &HierarchyNode, cut_k: usize, style: MergeLabelStyle, dup_umbrella: bool) -> String {
    if cut_k <= 1 {
        return "All Concepts".to_owned();
    }
    let umbrella = CONCEPT_PROTOTYPES.get(node.umbrella_idx).map_or("General", |p| p.0);
    let top_kw = node.tfidf_terms.first().map(String::as_str);
    match style {
        MergeLabelStyle::TfIdf => format_tfidf(&node.tfidf_terms, if cut_k <= 6 { 3 } else { 2 }),
        MergeLabelStyle::Umbrella => {
            if dup_umbrella && let Some(kw) = top_kw {
                format!("{umbrella} · {kw}")
            } else {
                umbrella.to_owned()
            }
        }
        MergeLabelStyle::Blend => {
            if cut_k <= 8 {
                if dup_umbrella && let Some(kw) = top_kw {
                    format!("{umbrella} · {kw}")
                } else {
                    umbrella.to_owned()
                }
            } else {
                format_tfidf(&node.tfidf_terms, 2)
            }
        }
    }
}

fn format_tfidf(terms: &[String], max_terms: usize) -> String {
    if terms.is_empty() {
        "General".to_owned()
    } else {
        terms.iter().take(max_terms).cloned().collect::<Vec<_>>().join(" · ")
    }
}

fn extract_tfidf_terms(
    members: &[usize],
    node_terms: &[Vec<String>],
    doc_freq: &HashMap<&str, usize>,
    total_docs: f32,
    nodes: &[Node],
) -> Vec<String> {
    let mut term_freq: HashMap<&str, usize> = HashMap::new();
    for &i in members {
        for term in &node_terms[i] {
            *term_freq.entry(term.as_str()).or_insert(0) += 1;
        }
    }
    let min_tf = if members.len() <= 4 { 1 } else { 2 };
    let mut scored: Vec<(&str, f32)> = term_freq
        .iter()
        .filter(|&(_, &tf)| tf >= min_tf)
        .map(|(&term, &tf)| {
            let df = doc_freq.get(term).copied().unwrap_or(1) as f32;
            let idf = ((total_docs + 1.0) / (df + 1.0)).ln() + 1.0;
            (term, (tf as f32) * idf)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    let mut chosen = Vec::new();
    let mut chosen_raw: Vec<&str> = Vec::new();
    for (term, _) in scored {
        if chosen_raw.iter().any(|&c| c.starts_with(term) || term.starts_with(c)) {
            continue;
        }
        chosen_raw.push(term);
        chosen.push(title_case(term));
        if chosen.len() == 4 {
            break;
        }
    }
    if chosen.is_empty()
        && let Some(fallback) = members
            .iter()
            .map(|&i| nodes[i].title.trim())
            .find(|t| !t.is_empty())
    {
        chosen.push(fallback.chars().take(22).collect());
    }
    chosen
}

fn pick_umbrella(embedding: &[f32], tfidf_terms: &[String], proto_vecs: Option<&[Vec<f32>]>) -> usize {
    if let Some(protos) = proto_vecs
        && !embedding.is_empty()
        && protos.len() == CONCEPT_PROTOTYPES.len()
    {
        return protos
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| dot(a, embedding).total_cmp(&dot(b, embedding)).then_with(|| ib.cmp(ia)))
            .map_or(CONCEPT_PROTOTYPES.len() - 1, |(i, _)| i);
    }
    // Instant zero-model fallback: match top TF-IDF terms against each prototype's keyword hints.
    let lower: Vec<String> = tfidf_terms.iter().map(|t| t.to_lowercase()).collect();
    let mut best_idx = CONCEPT_PROTOTYPES.len() - 1;
    let mut best_hits = 0usize;
    for (idx, &(_, _, hints)) in CONCEPT_PROTOTYPES.iter().enumerate() {
        let mut hits = 0usize;
        for term in &lower {
            if hints.iter().any(|&h| h == term || term.contains(h) || h.contains(term.as_str())) {
                hits += 1;
            }
        }
        if hits > best_hits {
            best_hits = hits;
            best_idx = idx;
        }
    }
    best_idx
}

/// Recursively splits an oversized cluster via deterministic 2-means over its embeddings so no
/// single leaf dominates the top of the hierarchy.
fn split_large_group(
    group: Vec<usize>,
    max_size: usize,
    dim: usize,
    vec_of: &impl Fn(usize) -> Vec<f32>,
    out: &mut Vec<Vec<usize>>,
) {
    if group.len() <= max_size {
        out.push(group);
        return;
    }
    let vecs: Vec<Vec<f32>> = group.iter().map(|&i| vec_of(i)).collect();
    let mut mean = vec![0.0f32; dim];
    for v in &vecs {
        for (dst, &x) in mean.iter_mut().zip(v) {
            *dst += x;
        }
    }
    let unit_mean = normalize_vec(&mean);
    // Seed A = farthest from mean, Seed B = farthest from A.
    let seed_a = vecs
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| dot(a, &unit_mean).total_cmp(&dot(b, &unit_mean)))
        .map_or(0, |(i, _)| i);
    let mut ca = vecs[seed_a].clone();
    let seed_b = vecs
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| dot(a, &ca).total_cmp(&dot(b, &ca)))
        .map_or(1 % vecs.len(), |(i, _)| i);
    let mut cb = vecs[seed_b].clone();

    let mut side = vec![false; group.len()];
    for _ in 0..4 {
        let mut sa = vec![0.0f32; dim];
        let mut sb = vec![0.0f32; dim];
        let mut na = 0usize;
        let mut nb = 0usize;
        for (idx, v) in vecs.iter().enumerate() {
            if dot(v, &ca) >= dot(v, &cb) {
                side[idx] = false;
                for (dst, &x) in sa.iter_mut().zip(v) {
                    *dst += x;
                }
                na += 1;
            } else {
                side[idx] = true;
                for (dst, &x) in sb.iter_mut().zip(v) {
                    *dst += x;
                }
                nb += 1;
            }
        }
        if na == 0 || nb == 0 {
            out.push(group);
            return;
        }
        ca = normalize_vec(&sa);
        cb = normalize_vec(&sb);
    }
    let mut ga = Vec::new();
    let mut gb = Vec::new();
    for (&node_idx, &is_b) in group.iter().zip(&side) {
        if is_b {
            gb.push(node_idx);
        } else {
            ga.push(node_idx);
        }
    }
    if ga.is_empty() || gb.is_empty() {
        out.push(if ga.is_empty() { gb } else { ga });
    } else {
        split_large_group(ga, max_size, dim, vec_of, out);
        split_large_group(gb, max_size, dim, vec_of, out);
    }
}

fn best_ward_pair(leaves: &[Vec<usize>], units: &[Vec<f32>]) -> Option<(usize, usize)> {
    if leaves.len() < 2 {
        return None;
    }
    let mut best = (0, 1);
    let mut best_cost = f32::MAX;
    for a in 0..leaves.len() {
        let na = leaves[a].len() as f32;
        for b in (a + 1)..leaves.len() {
            let nb = leaves[b].len() as f32;
            let sim = dot(&units[a], &units[b]).clamp(-1.0, 1.0);
            let cost = (1.0 - sim) * (na * nb) / (na + nb);
            if cost < best_cost {
                best_cost = cost;
                best = (a, b);
            }
        }
    }
    Some(best)
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn normalize_vec(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        v.iter().map(|x| x / norm).collect()
    } else {
        v.to_vec()
    }
}

/// Loads cached `multilingual-e5-small` prototype vectors from SQLite `meta` in `< 1 ms`.
pub fn load_cached_prototypes(conn: &Connection) -> Option<Vec<Vec<f32>>> {
    let raw = sqlite::read_meta(conn, PROTOTYPE_META_KEY).ok()??;
    decode_prototypes(&raw)
}

/// Embeds all curated umbrella concept prototypes once with the local ONNX model and persists
/// them to SQLite `meta` so future launches load in `< 1 ms` with zero ONNX overhead.
pub fn embed_and_cache_prototypes(db_path: &Path, model_dir: &Path) -> Result<Vec<Vec<f32>>> {
    let tokenizer = load_tokenizer(model_dir)?;
    let mut embedder = Embedder::load(model_dir, tokenizer)?;
    let texts: Vec<&str> = CONCEPT_PROTOTYPES.iter().map(|p| p.1).collect();
    let flat = embedder.embed(&texts)?;
    let vecs: Vec<Vec<f32>> = flat.chunks_exact(DIM).map(normalize_vec).collect();
    if vecs.len() == CONCEPT_PROTOTYPES.len()
        && let Ok(conn) = sqlite::open(db_path)
    {
        let encoded = encode_prototypes(&vecs);
        let _ = sqlite::write_meta(&conn, PROTOTYPE_META_KEY, &encoded);
    }
    Ok(vecs)
}

fn encode_prototypes(vecs: &[Vec<f32>]) -> String {
    let mut out = String::with_capacity(vecs.len() * DIM * 8);
    for v in vecs {
        for &f in v {
            for b in f.to_le_bytes() {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
        }
    }
    out
}

fn decode_prototypes(hex: &str) -> Option<Vec<Vec<f32>>> {
    let expected_bytes = CONCEPT_PROTOTYPES.len() * DIM * 4;
    let bytes_hex = hex.as_bytes();
    if bytes_hex.len() != expected_bytes * 2 {
        return None;
    }
    let hex_val = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut floats = Vec::with_capacity(CONCEPT_PROTOTYPES.len() * DIM);
    for chunk in bytes_hex.chunks_exact(8) {
        let mut raw = [0u8; 4];
        for (i, pair) in chunk.chunks_exact(2).enumerate() {
            raw[i] = (hex_val(pair[0])? << 4) | hex_val(pair[1])?;
        }
        floats.push(f32::from_le_bytes(raw));
    }
    Some(floats.chunks_exact(DIM).map(<[f32]>::to_vec).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: &str, title: &str, pos: [f32; 3]) -> Node {
        Node { id: id.into(), title: title.into(), create_time: 0.0, update_time: 0.0, position: pos }
    }

    #[test]
    fn ward_hierarchy_merges_smoothly_from_max_down_to_one_with_distinct_labels() {
        let nodes = vec![
            node("a0", "React hooks state", [-5.0, 0.0, 0.0]),
            node("a1", "React CSS layout", [-4.8, 0.2, 0.0]),
            node("a2", "React Vite build", [-5.1, -0.1, 0.1]),
            node("b0", "Rust wgpu shaders", [0.0, 5.0, 0.0]),
            node("b1", "Rust cargo clippy", [0.2, 4.9, 0.1]),
            node("b2", "Rust borrow checker", [-0.1, 5.2, -0.1]),
            node("c0", "Sourdough bread recipe", [5.0, 0.0, 0.0]),
            node("c1", "Sourdough starter flour", [5.2, 0.1, 0.0]),
            node("c2", "Chocolate cake recipe", [4.9, -0.2, 0.1]),
        ];
        let base_clusters = vec![
            Cluster { id: 0, label: "React".into(), centroid: [-5.0, 0.0, 0.0], size: 3, hue_slot: 0.0 },
            Cluster { id: 1, label: "Rust".into(), centroid: [0.0, 5.0, 0.0], size: 3, hue_slot: 0.3 },
            Cluster { id: 2, label: "Recipe".into(), centroid: [5.0, 0.0, 0.0], size: 3, hue_slot: 0.6 },
        ];
        let base_map = vec![0, 0, 0, 1, 1, 1, 2, 2, 2];
        // Synthetic embeddings: React (dim 0) and Rust (dim 0+1) are closer to each other than to Recipes (dim 2).
        let embs: Vec<Option<Vec<f32>>> = vec![
            Some(normalize_vec(&[0.92, 0.38, 0.0, 0.0])),
            Some(normalize_vec(&[0.94, 0.34, 0.0, 0.0])),
            Some(normalize_vec(&[0.90, 0.42, 0.0, 0.0])),
            Some(normalize_vec(&[0.55, 0.83, 0.0, 0.0])),
            Some(normalize_vec(&[0.52, 0.85, 0.0, 0.0])),
            Some(normalize_vec(&[0.58, 0.81, 0.0, 0.0])),
            Some(normalize_vec(&[0.0, 0.0, 0.98, 0.15])),
            Some(normalize_vec(&[0.0, 0.0, 0.96, 0.25])),
            Some(normalize_vec(&[0.0, 0.0, 0.99, 0.10])),
        ];
        let positions: Vec<[f32; 3]> = nodes.iter().map(|n| n.position).collect();

        let hier = ConceptHierarchy::build(&nodes, &base_clusters, &base_map, &embs, None);
        assert_eq!(hier.max_concepts(), 3);

        // K = 3: all 3 fine concepts stay distinct.
        let cut3 = hier.cut(3, MergeLabelStyle::TfIdf, &positions);
        assert_eq!(cut3.clusters.len(), 3);
        assert_eq!(cut3.node_cluster.len(), 9);

        // K = 2: React & Rust merge first (tech), leaving Sourdough/Recipe separate!
        let cut2 = hier.cut(2, MergeLabelStyle::Blend, &positions);
        assert_eq!(cut2.clusters.len(), 2);
        assert_eq!(cut2.node_cluster[0], cut2.node_cluster[3], "React & Rust should merge before Recipes");
        assert_ne!(cut2.node_cluster[0], cut2.node_cluster[6], "Recipes should stay separate at K=2");
        assert_ne!(cut2.clusters[0].label, cut2.clusters[1].label);

        // K = 1: everything merges into 1 unified concept covering all 9 nodes.
        let cut1 = hier.cut(1, MergeLabelStyle::Umbrella, &positions);
        assert_eq!(cut1.clusters.len(), 1);
        assert_eq!(cut1.clusters[0].size, 9);
        assert_eq!(cut1.clusters[0].label, "All Concepts");
        assert!(cut1.node_cluster.iter().all(|&c| c == 0));

        // Prototype hex round-trip check.
        let dummy: Vec<Vec<f32>> = (0..CONCEPT_PROTOTYPES.len()).map(|i| vec![i as f32 * 0.01; DIM]).collect();
        let decoded = decode_prototypes(&encode_prototypes(&dummy)).unwrap();
        assert_eq!(decoded, dummy);
    }
}
