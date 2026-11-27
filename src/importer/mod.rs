//! Import pipeline: ChatGPT export → parsed conversations → segment embeddings.
//! The embedding model is loaded only here, never while the wallpaper runs.

pub mod chunker;
pub mod embeddings;
pub mod parser;

use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::Connection;

use crate::database::sqlite::{self, Upsert};
use embeddings::Embedder;
use parser::Conversation;

#[derive(Default)]
pub struct ImportStats {
    pub inserted: usize,
    pub updated: usize,
    pub unchanged: usize,
    /// Conversations with no visible text, e.g. only images or abandoned drafts.
    pub empty: usize,
    pub missing_id: usize,
}

/// Imports an export into the database in one transaction. Re-importing a newer export
/// rewrites only conversations whose text changed, keeping their layout positions.
pub fn import(conn: &mut Connection, path: &Path) -> Result<ImportStats> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let tx = conn.transaction()?;
    let mut stats = ImportStats::default();
    let missing_id = parser::parse_export(file, |conversation| {
        if conversation.messages.is_empty() {
            stats.empty += 1;
            return Ok(());
        }
        let hash = content_hash(&conversation);
        match sqlite::upsert_conversation(&tx, &conversation, hash.as_bytes())? {
            Upsert::Inserted => stats.inserted += 1,
            Upsert::Updated => stats.updated += 1,
            Upsert::Unchanged => stats.unchanged += 1,
        }
        Ok(())
    })
    .with_context(|| format!("importing {}", path.display()))?;
    stats.missing_id = missing_id;
    tx.commit()?;
    Ok(stats)
}

/// Hash of everything that feeds the embeddings; timestamps are excluded so that
/// metadata-only changes don't trigger re-embedding.
fn content_hash(conversation: &Conversation) -> blake3::Hash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(conversation.title.as_bytes());
    for message in &conversation.messages {
        hasher.update(b"\0");
        hasher.update(message.role.as_bytes());
        hasher.update(b"\0");
        hasher.update(message.text.as_bytes());
    }
    hasher.finalize()
}

pub struct EmbedStats {
    /// The model or chunking changed, so every conversation was re-chunked.
    pub reset: bool,
    pub chunked_conversations: usize,
    pub embedded_segments: usize,
}

/// Chunks conversations that have no segments yet, then embeds every segment lacking a
/// vector. Each batch commits on its own, so an interrupted run resumes where it stopped.
/// The ONNX model is loaded only when something needs embedding.
pub fn embed_pending(
    conn: &mut Connection,
    model_dir: &Path,
    mut progress: impl FnMut(usize, usize),
) -> Result<EmbedStats> {
    let tokenizer = embeddings::load_tokenizer(model_dir)?;

    let tx = conn.transaction()?;
    let config = format!("{}; chunking v{}", embeddings::MODEL_ID, chunker::CHUNKING_VERSION);
    let reset = sqlite::sync_embedding_config(&tx, &config)?;
    let pending = sqlite::unsegmented_conversations(&tx)?;
    for (id, title) in &pending {
        let messages = sqlite::messages(&tx, id)?;
        let chunks = chunker::chunk(title, &messages, &tokenizer)
            .with_context(|| format!("chunking conversation {id}"))?;
        sqlite::insert_segments(&tx, id, &chunks)?;
    }
    if !pending.is_empty() {
        sqlite::mark_graph_stale(&tx)?;
    }
    tx.commit()?;

    let segments = sqlite::unembedded_segments(conn)?;
    if !segments.is_empty() {
        let mut embedder = Embedder::load(model_dir, tokenizer)?;
        for (done, batch) in segments.chunks(embeddings::BATCH_SIZE).enumerate() {
            let texts: Vec<&str> = batch.iter().map(|s| s.text.as_str()).collect();
            let vectors = embedder.embed(&texts)?;
            let tx = conn.transaction()?;
            for (segment, vector) in batch.iter().zip(vectors.chunks_exact(embeddings::DIM)) {
                sqlite::store_embedding(&tx, segment, vector)?;
            }
            tx.commit()?;
            progress((done * embeddings::BATCH_SIZE + batch.len()).min(segments.len()), segments.len());
        }
    }

    Ok(EmbedStats { reset, chunked_conversations: pending.len(), embedded_segments: segments.len() })
}
