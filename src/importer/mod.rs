//! Import pipeline: ChatGPT export → parsed conversations → segment embeddings.
//! The embedding model is loaded only here, never while the wallpaper runs.

pub mod chunker;
pub mod embeddings;
pub mod parser;

use std::fs::{self, File};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rusqlite::Connection;

use crate::database::sqlite::{self, Upsert};
use embeddings::Embedder;
use parser::Conversation;

#[derive(Default)]
pub struct ImportStats {
    pub files: usize,
    pub inserted: usize,
    pub updated: usize,
    pub unchanged: usize,
    /// Conversations with no visible text, e.g. only images or abandoned drafts.
    pub empty: usize,
    pub missing_id: usize,
}

/// Resolves a single export `.json` file or an export directory containing `conversations.json`
/// and/or split chunks (`conversations-000.json`, `conversations-001.json`, …) sorted in order.
pub fn collect_export_files(path: &Path) -> Result<Vec<PathBuf>> {
    if !path.is_dir() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut matched: Vec<(Option<u64>, PathBuf)> = Vec::new();
    for entry in fs::read_dir(path).with_context(|| format!("reading folder {}", path.display()))? {
        let entry = entry?;
        let file_path = entry.path();
        if !file_path.is_file() {
            continue;
        }
        let Some(name) = file_path.file_name().and_then(|n| n.to_str()) else { continue };
        if let Some(order) = conversation_file_order(name) {
            matched.push((order, file_path));
        }
    }
    if matched.is_empty() {
        bail!(
            "no `conversations.json` or `conversations-NNN.json` files found in {}",
            path.display()
        );
    }
    matched.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    Ok(matched.into_iter().map(|(_, p)| p).collect())
}

/// Returns `Some(order)` for `conversations.json` (`None`) and `conversations-<digits>.json`
/// (`Some(n)`), ignoring unrelated files such as `user.json`, `ads.json`, or `*.dat`.
fn conversation_file_order(name: &str) -> Option<Option<u64>> {
    let lower = name.to_ascii_lowercase();
    if lower == "conversations.json" {
        return Some(None);
    }
    let rest = lower.strip_prefix("conversations-")?.strip_suffix(".json")?;
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        return Some(Some(rest.parse::<u64>().ok()?));
    }
    None
}

/// Imports a single export file or an export folder into the database in one transaction.
/// Re-importing a newer export rewrites only conversations whose text changed, keeping layout positions.
#[allow(dead_code)]
pub fn import(conn: &mut Connection, path: &Path) -> Result<ImportStats> {
    import_with_progress(conn, path, |_, _, _| {})
}

/// Imports the bundled first-run sample dataset and marks it as replaceable on the user's first real import.
pub fn import_sample_seed(conn: &mut Connection, path: &Path) -> Result<ImportStats> {
    let stats = import_with_progress(conn, path, |_, _, _| {})?;
    if stats.inserted + stats.updated > 0 {
        sqlite::set_sample_seed(conn, true)?;
    }
    Ok(stats)
}

/// Same as [`import`], reporting `(file_index_1based, total_files, file_name)` as each file is parsed.
pub fn import_with_progress(
    conn: &mut Connection,
    path: &Path,
    mut progress: impl FnMut(usize, usize, &str),
) -> Result<ImportStats> {
    let files = collect_export_files(path)?;
    let total = files.len();
    let tx = conn.transaction()?;
    let mut clear_sample = sqlite::is_sample_seed(&tx)?;
    let mut stats = ImportStats { files: total, ..Default::default() };

    for (idx, file_path) in files.iter().enumerate() {
        let label = file_path.file_name().and_then(|n| n.to_str()).unwrap_or("conversations.json");
        progress(idx + 1, total, label);
        let file = File::open(file_path).with_context(|| format!("opening {}", file_path.display()))?;
        let missing_id = parser::parse_export(file, |conversation| {
            if conversation.messages.is_empty() {
                stats.empty += 1;
                return Ok(());
            }
            if clear_sample {
                sqlite::clear_conversations(&tx)?;
                clear_sample = false;
            }
            let hash = content_hash(&conversation);
            match sqlite::upsert_conversation(&tx, &conversation, hash.as_bytes())? {
                Upsert::Inserted => stats.inserted += 1,
                Upsert::Updated => stats.updated += 1,
                Upsert::Unchanged => stats.unchanged += 1,
            }
            Ok(())
        })
        .with_context(|| format!("importing {}", file_path.display()))?;
        stats.missing_id += missing_id;
    }

    tx.commit()?;
    Ok(stats)
}

/// Upserts a batch of already-parsed conversations (e.g. from the local browser sync endpoint)
/// in a single transaction, skipping unchanged chats via `blake3`.
/// Returns `(ImportStats, changed_conversation_ids)`.
pub fn upsert_conversations(conn: &mut Connection, conversations: &[Conversation]) -> Result<(ImportStats, Vec<String>)> {
    let tx = conn.transaction()?;
    let mut clear_sample = sqlite::is_sample_seed(&tx)?;
    let mut stats = ImportStats::default();
    let mut changed_ids = Vec::new();
    for conversation in conversations {
        if conversation.messages.is_empty() {
            stats.empty += 1;
            continue;
        }
        if clear_sample {
            sqlite::clear_conversations(&tx)?;
            clear_sample = false;
        }
        let hash = content_hash(conversation);
        match sqlite::upsert_conversation(&tx, conversation, hash.as_bytes())? {
            Upsert::Inserted => {
                stats.inserted += 1;
                changed_ids.push(conversation.id.clone());
            }
            Upsert::Updated => {
                stats.updated += 1;
                changed_ids.push(conversation.id.clone());
            }
            Upsert::Unchanged => stats.unchanged += 1,
        }
    }
    tx.commit()?;
    Ok((stats, changed_ids))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_entry(id: &str, title: &str, text: &str) -> String {
        format!(
            r#"[{{"id":"{id}","title":"{title}","create_time":1700000000,"update_time":1700000000,"current_node":"m1","mapping":{{"m1":{{"parent":null,"message":{{"author":{{"role":"user"}},"content":{{"content_type":"text","parts":["{text}"]}}}}}}}}}}]"#
        )
    }

    #[test]
    fn collects_and_imports_split_export_folder_ignoring_non_conversation_files() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("chat_brain_split_import_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        // Write split conversation chunks out of order + unrelated ChatGPT export files.
        fs::write(dir.join("conversations-010.json"), sample_entry("c10", "Ten", "hello ten")).unwrap();
        fs::write(dir.join("conversations-000.json"), sample_entry("c0", "Zero", "hello zero")).unwrap();
        fs::write(dir.join("conversations-001.json"), sample_entry("c1", "One", "hello one")).unwrap();
        fs::write(dir.join("user.json"), r#"{"id":"u1"}"#).unwrap();
        fs::write(dir.join("ads.json"), r#"[]"#).unwrap();
        fs::write(dir.join("conversation_summaries.json"), r#"{}"#).unwrap();
        fs::write(dir.join("export_manifest.json"), r#"{}"#).unwrap();
        fs::write(dir.join("file_abc123.dat"), b"binary attachment").unwrap();
        fs::write(dir.join("index.html"), "<html></html>").unwrap();

        let files = collect_export_files(&dir).unwrap();
        let names: Vec<&str> = files.iter().map(|p| p.file_name().unwrap().to_str().unwrap()).collect();
        assert_eq!(names, vec!["conversations-000.json", "conversations-001.json", "conversations-010.json"]);

        let db_path = dir.join("test.db");
        let mut conn = sqlite::open(&db_path).unwrap();
        let mut seen = Vec::new();
        let stats = import_with_progress(&mut conn, &dir, |i, total, name| {
            seen.push((i, total, name.to_owned()));
        })
        .unwrap();

        assert_eq!(stats.files, 3);
        assert_eq!(stats.inserted, 3);
        assert_eq!(seen.len(), 3);
        assert_eq!(seen[0], (1, 3, "conversations-000.json".to_owned()));
        assert_eq!(seen[2], (3, 3, "conversations-010.json".to_owned()));

        // Re-importing the same folder should be 100% unchanged.
        let stats2 = import(&mut conn, &dir).unwrap();
        assert_eq!(stats2.inserted, 0);
        assert_eq!(stats2.unchanged, 3);

        drop(conn);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_export_folder_returns_clear_error() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("chat_brain_empty_import_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("user.json"), "{}").unwrap();

        let err = collect_export_files(&dir).unwrap_err();
        assert!(err.to_string().contains("conversations-NNN.json"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sample_seed_is_replaced_on_first_real_import_preserving_settings() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("chat_brain_sample_replace_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let sample_file = dir.join("sample.json");
        let real_file = dir.join("real.json");
        fs::write(&sample_file, sample_entry("sample-1", "Sample Chat", "sourdough starter")).unwrap();
        fs::write(&real_file, sample_entry("real-1", "My Real Chat", "actual user notes")).unwrap();

        let db_path = dir.join("test.db");
        let mut conn = sqlite::open(&db_path).unwrap();
        sqlite::set_ui_setting(&conn, "settings", r#"{"theme":"RosePine"}"#).unwrap();

        let seeded = import_sample_seed(&mut conn, &sample_file).unwrap();
        assert_eq!(seeded.inserted, 1);
        assert!(sqlite::is_sample_seed(&conn).unwrap());
        assert_eq!(sqlite::conversation_count(&conn).unwrap(), 1);

        // First real import replaces sample chats and clears sample_seed while keeping UI settings.
        let imported = import(&mut conn, &real_file).unwrap();
        assert_eq!(imported.inserted, 1);
        assert!(!sqlite::is_sample_seed(&conn).unwrap());
        assert_eq!(sqlite::conversation_count(&conn).unwrap(), 1);
        assert_eq!(sqlite::ui_setting(&conn, "settings").unwrap().as_deref(), Some(r#"{"theme":"RosePine"}"#));
        let hits = sqlite::search_conversations(&conn, "sourdough", 10).unwrap();
        assert!(hits.is_empty());
        let real_hits = sqlite::search_conversations(&conn, "actual user", 10).unwrap();
        assert_eq!(real_hits.len(), 1);
        assert_eq!(real_hits[0].conversation_id, "real-1");

        drop(conn);
        let _ = fs::remove_dir_all(&dir);
    }
}
