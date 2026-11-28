//! The single local SQLite file: conversations, message text, FTS5 full-text index,
//! segment embeddings, candidate edges and layout positions.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params};

use crate::importer::chunker::Chunk;
use crate::importer::parser::{Conversation, Message};

const SCHEMA_VERSION: i32 = 3;

const SCHEMA: &str = "
BEGIN;

CREATE TABLE conversations (
    id           TEXT PRIMARY KEY,  -- ChatGPT id; opens https://chatgpt.com/c/<id>
    title        TEXT NOT NULL,
    create_time  REAL NOT NULL,     -- unix seconds
    update_time  REAL NOT NULL,
    content_hash BLOB NOT NULL,     -- blake3 of extracted text; unchanged hash skips re-embedding
    x            REAL,              -- 3D layout position; NULL until laid out
    y            REAL,
    z            REAL
) STRICT;

-- Text along the active branch, read on demand for the explorer.
CREATE TABLE messages (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,
    role            TEXT NOT NULL,
    create_time     REAL,
    text            TEXT NOT NULL,
    PRIMARY KEY (conversation_id, seq)
) STRICT, WITHOUT ROWID;

-- Full-text search index over conversation titles and message bodies.
CREATE VIRTUAL TABLE messages_fts USING fts5(
    conversation_id UNINDEXED,
    title,
    body,
    tokenize='unicode61 remove_diacritics 2'
);

-- Embedding units: long or multi-topic conversations are split into several segments.
CREATE TABLE segments (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,
    text            TEXT NOT NULL,  -- model input minus the model's own prefix
    tokens          INTEGER NOT NULL, -- weight when averaging into a conversation vector
    embedding       BLOB,           -- L2-normalized little-endian f32; NULL until embedded
    PRIMARY KEY (conversation_id, seq)
) STRICT;

-- Candidate edges: the top-K neighbours per conversation. The UI threshold filters
-- on similarity at runtime, so changing it never requires recomputation.
CREATE TABLE edges (
    source     TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    target     TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    similarity REAL NOT NULL,
    PRIMARY KEY (source, target),
    CHECK (source < target)
) STRICT, WITHOUT ROWID;
CREATE INDEX edges_by_target ON edges(target);
CREATE INDEX edges_by_similarity ON edges(similarity);

-- Import settings such as the embedding model id and vector dimension.
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) STRICT, WITHOUT ROWID;

PRAGMA user_version = 3;

COMMIT;
";

const MIGRATE_V2_TO_V3: &str = "
BEGIN;

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    conversation_id UNINDEXED,
    title,
    body,
    tokenize='unicode61 remove_diacritics 2'
);

INSERT INTO messages_fts (conversation_id, title, body)
SELECT
    c.id,
    c.title,
    COALESCE((SELECT group_concat(m.text, char(10) || char(10))
              FROM (SELECT text FROM messages WHERE conversation_id = c.id ORDER BY seq) m), '')
FROM conversations c;

PRAGMA user_version = 3;

COMMIT;
";

/// Opens the database at `path`, creating the file, its directory and the schema as needed.
pub fn open(path: &Path) -> Result<Connection> {
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
    conn.execute_batch("PRAGMA busy_timeout = 5000; PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON;")?;

    let mut version: i32 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
    if version == 0 {
        conn.execute_batch(SCHEMA).context("creating schema")?;
        version = SCHEMA_VERSION;
    }
    if version == 1 {
        // Version 1 laid conversations out in 2D. The missing z marks every node as
        // unplaced, so the next graph build lays the whole map out in 3D.
        conn.execute_batch("BEGIN; ALTER TABLE conversations ADD COLUMN z REAL; PRAGMA user_version = 2; COMMIT;")
            .context("upgrading the schema to 3D positions")?;
        version = 2;
    }
    if version == 2 {
        conn.execute_batch(MIGRATE_V2_TO_V3)
            .context("upgrading the schema with full-text search index")?;
        version = 3;
    }
    if version != SCHEMA_VERSION {
        bail!(
            "{} has schema version {version}; this build supports {SCHEMA_VERSION}",
            path.display()
        );
    }
    Ok(conn)
}

pub enum Upsert {
    Inserted,
    Updated,
    Unchanged,
}

/// Stores a parsed conversation. An unchanged `content_hash` leaves the row untouched; a
/// changed one replaces its messages and drops its now-stale segments, keeping `x`/`y`/`z`.
pub fn upsert_conversation(conn: &Connection, conversation: &Conversation, hash: &[u8]) -> Result<Upsert> {
    let id = &conversation.id;
    let stored: Option<Vec<u8>> = conn
        .prepare_cached("SELECT content_hash FROM conversations WHERE id = ?1")?
        .query_row([id], |row| row.get(0))
        .optional()?;
    let row = params![id, conversation.title, conversation.create_time, conversation.update_time, hash];
    let outcome = match stored {
        Some(stored) if stored == hash => return Ok(Upsert::Unchanged),
        Some(_) => {
            conn.prepare_cached(
                "UPDATE conversations SET title = ?2, create_time = ?3, update_time = ?4, content_hash = ?5
                 WHERE id = ?1",
            )?
            .execute(row)?;
            conn.prepare_cached("DELETE FROM messages WHERE conversation_id = ?1")?.execute([id])?;
            conn.prepare_cached("DELETE FROM messages_fts WHERE conversation_id = ?1")?.execute([id])?;
            conn.prepare_cached("DELETE FROM segments WHERE conversation_id = ?1")?.execute([id])?;
            mark_graph_stale(conn)?;
            Upsert::Updated
        }
        None => {
            conn.prepare_cached(
                "INSERT INTO conversations (id, title, create_time, update_time, content_hash)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?
            .execute(row)?;
            Upsert::Inserted
        }
    };

    let mut insert = conn.prepare_cached(
        "INSERT INTO messages (conversation_id, seq, role, create_time, text) VALUES (?1, ?2, ?3, ?4, ?5)",
    )?;
    let mut combined = String::new();
    for (seq, message) in conversation.messages.iter().enumerate() {
        insert.execute(params![id, seq as i64, message.role, message.create_time, message.text])?;
        if !combined.is_empty() {
            combined.push_str("\n\n");
        }
        combined.push_str(&message.text);
    }
    conn.prepare_cached("INSERT INTO messages_fts (conversation_id, title, body) VALUES (?1, ?2, ?3)")?
        .execute(params![id, conversation.title, combined])?;
    Ok(outcome)
}

/// Full-text search hit from `messages_fts`, ordered by relevance (title matches boosted).
pub struct SearchHit {
    pub conversation_id: String,
    /// Short excerpt from the matching message body, or `None` when only the title matched.
    pub snippet: Option<String>,
}

/// Searches conversation titles and message text using FTS5 prefix queries, safely escaping
/// punctuation and operators.
pub fn search_conversations(conn: &Connection, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
    let fts_query = build_fts_query(query);
    if fts_query.is_empty() {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare_cached(
        "SELECT conversation_id,
                snippet(messages_fts, 2, '«', '»', '…', 14)
         FROM messages_fts
         WHERE messages_fts MATCH ?1
         ORDER BY bm25(messages_fts, 0.0, 4.0, 1.0)
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![fts_query, limit as i64], |row| {
        let conversation_id: String = row.get(0)?;
        let raw_snippet: String = row.get(1)?;
        let snippet = raw_snippet.contains('«').then(|| {
            raw_snippet
                .replace(['\r', '\n'], " ")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        });
        Ok(SearchHit { conversation_id, snippet })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Turns arbitrary user input into a safe FTS5 AND-prefix query (e.g. `rust async` → `"rust"* "async"*`).
fn build_fts_query(input: &str) -> String {
    let mut terms = Vec::new();
    for raw in input.split_whitespace() {
        let cleaned: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '+' | '#'))
            .collect();
        if !cleaned.chars().any(char::is_alphanumeric) {
            continue;
        }
        let escaped = cleaned.replace('"', "\"\"");
        terms.push(format!("\"{escaped}\"*"));
    }
    terms.join(" ")
}

/// Clears all stored 3D coordinates so the next graph build computes a fresh layout.
pub fn clear_positions(conn: &Connection) -> Result<()> {
    conn.execute("UPDATE conversations SET x = NULL, y = NULL, z = NULL", [])?;
    mark_graph_stale(conn)?;
    Ok(())
}

/// Records which model and chunking produced the stored segments. When `config` differs from
/// the recorded one, every segment is deleted so all conversations get re-chunked and
/// re-embedded. Returns whether that happened.
pub fn sync_embedding_config(conn: &Connection, config: &str) -> Result<bool> {
    let stored: Option<String> = conn
        .query_row("SELECT value FROM meta WHERE key = 'embedding_config'", [], |row| row.get(0))
        .optional()?;
    if stored.as_deref() == Some(config) {
        return Ok(false);
    }
    let reset = stored.is_some();
    if reset {
        conn.execute("DELETE FROM segments", [])?;
    }
    conn.execute(
        "INSERT INTO meta (key, value) VALUES ('embedding_config', ?1)
         ON CONFLICT (key) DO UPDATE SET value = excluded.value",
        [config],
    )?;
    Ok(reset)
}

/// Conversations without segments: new, changed since their last chunking, or reset.
pub fn unsegmented_conversations(conn: &Connection) -> Result<Vec<(String, String)>> {
    let mut stmt = conn.prepare(
        "SELECT id, title FROM conversations c
         WHERE NOT EXISTS (SELECT 1 FROM segments s WHERE s.conversation_id = c.id)",
    )?;
    let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

pub fn messages(conn: &Connection, conversation_id: &str) -> Result<Vec<Message>> {
    let mut stmt = conn.prepare_cached(
        "SELECT role, create_time, text FROM messages WHERE conversation_id = ?1 ORDER BY seq",
    )?;
    let rows = stmt.query_map([conversation_id], |row| {
        Ok(Message { role: row.get(0)?, create_time: row.get(1)?, text: row.get(2)? })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

pub fn insert_segments(conn: &Connection, conversation_id: &str, chunks: &[Chunk]) -> Result<()> {
    let mut insert = conn.prepare_cached(
        "INSERT INTO segments (conversation_id, seq, text, tokens) VALUES (?1, ?2, ?3, ?4)",
    )?;
    for (seq, chunk) in chunks.iter().enumerate() {
        insert.execute(params![conversation_id, seq as i64, chunk.text, chunk.tokens as i64])?;
    }
    Ok(())
}

pub struct PendingSegment {
    pub conversation_id: String,
    pub seq: i64,
    pub text: String,
}

/// Segments still lacking an embedding, shortest first so batches pad little.
pub fn unembedded_segments(conn: &Connection) -> Result<Vec<PendingSegment>> {
    let mut stmt = conn.prepare(
        "SELECT conversation_id, seq, text FROM segments WHERE embedding IS NULL ORDER BY tokens",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(PendingSegment { conversation_id: row.get(0)?, seq: row.get(1)?, text: row.get(2)? })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

pub fn store_embedding(conn: &Connection, segment: &PendingSegment, embedding: &[f32]) -> Result<()> {
    let blob: Vec<u8> = embedding.iter().flat_map(|x| x.to_le_bytes()).collect();
    conn.prepare_cached("UPDATE segments SET embedding = ?3 WHERE conversation_id = ?1 AND seq = ?2")?
        .execute(params![segment.conversation_id, segment.seq, blob])?;
    mark_graph_stale(conn)?;
    Ok(())
}

/// Flags the stored edges and layout as out of date with the segments.
pub fn mark_graph_stale(conn: &Connection) -> Result<()> {
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('graph_stale', '1')", [])?;
    Ok(())
}

/// True when segments changed since the last graph build, or an embedded conversation
/// has no position yet.
pub fn graph_is_stale(conn: &Connection) -> Result<bool> {
    Ok(conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM meta WHERE key = 'graph_stale')
             OR EXISTS (SELECT 1 FROM conversations c WHERE c.z IS NULL AND EXISTS (
                    SELECT 1 FROM segments s WHERE s.conversation_id = c.id AND s.embedding IS NOT NULL))",
        [],
        |row| row.get(0),
    )?)
}

/// True when any conversation still needs chunking or any segment still lacks an embedding vector.
pub fn has_pending_embeddings(conn: &Connection) -> Result<bool> {
    Ok(conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM segments WHERE embedding IS NULL)
             OR EXISTS (SELECT 1 FROM conversations c WHERE NOT EXISTS (
                    SELECT 1 FROM segments s WHERE s.conversation_id = c.id))",
        [],
        |row| row.get(0),
    )?)
}

pub struct SegmentVector {
    pub conversation_id: String,
    pub tokens: usize,
    pub embedding: Vec<f32>,
}

/// Reads an arbitrary JSON/text metadata entry from `meta`.
pub fn read_meta(conn: &Connection, key: &str) -> Result<Option<String>> {
    Ok(conn.query_row("SELECT value FROM meta WHERE key = ?1", [key], |row| row.get(0)).optional()?)
}

/// Writes an arbitrary metadata entry into `meta`.
pub fn write_meta(conn: &Connection, key: &str, value: &str) -> Result<()> {
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)", params![key, value])?;
    Ok(())
}

/// All embedded segments, grouped by conversation in id order.
pub fn embedded_segments(conn: &Connection) -> Result<Vec<SegmentVector>> {
    let mut stmt = conn.prepare(
        "SELECT conversation_id, tokens, embedding FROM segments
         WHERE embedding IS NOT NULL ORDER BY conversation_id, seq",
    )?;
    let rows = stmt.query_map([], |row| {
        let blob: Vec<u8> = row.get(2)?;
        Ok(SegmentVector {
            conversation_id: row.get(0)?,
            tokens: row.get::<_, i64>(1)? as usize,
            embedding: blob.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

pub fn positions(conn: &Connection) -> Result<HashMap<String, [f64; 3]>> {
    let mut stmt = conn.prepare(
        "SELECT id, x, y, z FROM conversations WHERE x IS NOT NULL AND y IS NOT NULL AND z IS NOT NULL",
    )?;
    let rows = stmt.query_map([], |row| Ok((row.get(0)?, [row.get(1)?, row.get(2)?, row.get(3)?])))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Replaces every candidate edge, stores positions and clears the stale flag atomically.
pub fn replace_graph(
    conn: &mut Connection,
    edges: &[(&str, &str, f32)],
    positions: &[(&str, [f64; 3])],
) -> Result<()> {
    let tx = conn.transaction()?;
    tx.execute("DELETE FROM edges", [])?;
    {
        let mut insert = tx.prepare("INSERT INTO edges (source, target, similarity) VALUES (?1, ?2, ?3)")?;
        for &(a, b, similarity) in edges {
            let (source, target) = if a < b { (a, b) } else { (b, a) };
            insert.execute(params![source, target, similarity])?;
        }
        let mut update = tx.prepare("UPDATE conversations SET x = ?2, y = ?3, z = ?4 WHERE id = ?1")?;
        for &(id, [x, y, z]) in positions {
            update.execute(params![id, x, y, z])?;
        }
    }
    tx.execute("DELETE FROM meta WHERE key = 'graph_stale'", [])?;
    tx.commit()?;
    Ok(())
}

/// Incrementally updates edges touching `dirty_ids` and writes only newly computed positions,
/// avoiding a full-table delete/re-insert of hundreds of thousands of unchanged edges.
pub fn patch_graph(
    conn: &mut Connection,
    dirty_ids: &[&str],
    edges: &[(&str, &str, f32)],
    new_positions: &[(&str, [f64; 3])],
) -> Result<()> {
    let tx = conn.transaction()?;
    {
        let mut del = tx.prepare("DELETE FROM edges WHERE source = ?1 OR target = ?1")?;
        for &id in dirty_ids {
            del.execute([id])?;
        }
        let mut insert =
            tx.prepare("INSERT OR REPLACE INTO edges (source, target, similarity) VALUES (?1, ?2, ?3)")?;
        for &(a, b, similarity) in edges {
            let (source, target) = if a < b { (a, b) } else { (b, a) };
            insert.execute(params![source, target, similarity])?;
        }
        let mut update = tx.prepare("UPDATE conversations SET x = ?2, y = ?3, z = ?4 WHERE id = ?1")?;
        for &(id, [x, y, z]) in new_positions {
            update.execute(params![id, x, y, z])?;
        }
    }
    tx.execute("DELETE FROM meta WHERE key = 'graph_stale'", [])?;
    tx.commit()?;
    Ok(())
}

/// Number of stored candidate edges.
pub fn edge_count(conn: &Connection) -> Result<usize> {
    let count: i64 = conn.query_row("SELECT COUNT(*) FROM edges", [], |row| row.get(0))?;
    Ok(count.max(0) as usize)
}

pub struct NodeRow {
    pub id: String,
    pub title: String,
    pub create_time: f64,
    pub update_time: f64,
    pub position: [f64; 3],
}

/// Laid-out conversations, in id order.
pub fn graph_nodes(conn: &Connection) -> Result<Vec<NodeRow>> {
    let mut stmt = conn.prepare(
        "SELECT id, title, create_time, update_time, x, y, z FROM conversations
         WHERE x IS NOT NULL AND y IS NOT NULL AND z IS NOT NULL ORDER BY id",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(NodeRow {
            id: row.get(0)?,
            title: row.get(1)?,
            create_time: row.get(2)?,
            update_time: row.get(3)?,
            position: [row.get(4)?, row.get(5)?, row.get(6)?],
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

pub fn graph_edges(conn: &Connection) -> Result<Vec<(String, String, f32)>> {
    let mut stmt = conn.prepare("SELECT source, target, similarity FROM edges")?;
    let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Aggregate numeric statistics across the `messages` table (reads counts/lengths only).
#[derive(Clone, Debug, Default)]
pub struct MessageAggregate {
    pub total_messages: u64,
    pub user_messages: u64,
    pub total_chars: u64,
    pub user_chars: u64,
    /// `(conversation_id, message_count)` for the longest conversation.
    pub longest_chat: Option<(String, u64)>,
}

pub fn message_aggregate(conn: &Connection) -> Result<MessageAggregate> {
    let (total_messages, user_messages, total_chars, user_chars): (i64, i64, i64, i64) = conn.query_row(
        "SELECT
             COUNT(*),
             COALESCE(SUM(CASE WHEN role = 'user' THEN 1 ELSE 0 END), 0),
             COALESCE(SUM(LENGTH(text)), 0),
             COALESCE(SUM(CASE WHEN role = 'user' THEN LENGTH(text) ELSE 0 END), 0)
         FROM messages",
        [],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
    )?;
    let longest_chat: Option<(String, u64)> = conn
        .query_row(
            "SELECT conversation_id, COUNT(*) AS cnt
             FROM messages
             GROUP BY conversation_id
             ORDER BY cnt DESC
             LIMIT 1",
            [],
            |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?.max(0) as u64)),
        )
        .optional()?;
    Ok(MessageAggregate {
        total_messages: total_messages.max(0) as u64,
        user_messages: user_messages.max(0) as u64,
        total_chars: total_chars.max(0) as u64,
        user_chars: user_chars.max(0) as u64,
        longest_chat,
    })
}

/// Current local timezone offset from UTC in seconds (e.g. `-10800` for UTC-3).
pub fn local_utc_offset_secs(conn: &Connection) -> i64 {
    conn.query_row(
        "SELECT CAST(ROUND((julianday('now', 'localtime') - julianday('now')) * 86400.0) AS INTEGER)",
        [],
        |row| row.get(0),
    )
    .unwrap_or(0)
}

/// Interface preferences live in `meta` under a `ui.` prefix.
pub fn ui_setting(conn: &Connection, name: &str) -> Result<Option<String>> {
    Ok(conn
        .query_row("SELECT value FROM meta WHERE key = 'ui.' || ?1", [name], |row| row.get(0))
        .optional()?)
}

pub fn set_ui_setting(conn: &Connection, name: &str, value: &str) -> Result<()> {
    conn.execute(
        "INSERT INTO meta (key, value) VALUES ('ui.' || ?1, ?2)
         ON CONFLICT (key) DO UPDATE SET value = excluded.value",
        [name, value],
    )?;
    Ok(())
}

/// Returns stored `update_time` for each id in `ids` that already exists in SQLite.
pub fn conversation_update_times(conn: &Connection, ids: &[String]) -> Result<HashMap<String, f64>> {
    let mut stmt = conn.prepare_cached("SELECT update_time FROM conversations WHERE id = ?1")?;
    let mut out = HashMap::with_capacity(ids.len());
    for id in ids {
        if let Some(ts) = stmt.query_row([id], |row| row.get::<_, f64>(0)).optional()? {
            out.insert(id.clone(), ts);
        }
    }
    Ok(out)
}

/// Total number of conversations stored in SQLite.
pub fn conversation_count(conn: &Connection) -> Result<usize> {
    let count: i64 = conn.query_row("SELECT COUNT(*) FROM conversations", [], |row| row.get(0))?;
    Ok(count.max(0) as usize)
}

const SAMPLE_SEED_KEY: &str = "sample_seed";

/// True when the database currently contains only the bundled first-run sample dataset.
pub fn is_sample_seed(conn: &Connection) -> Result<bool> {
    let flag: Option<String> = conn
        .query_row("SELECT value FROM meta WHERE key = ?1", [SAMPLE_SEED_KEY], |row| row.get(0))
        .optional()?;
    Ok(flag.as_deref() == Some("1"))
}

/// Marks or clears whether the database contains only the bundled first-run sample dataset.
pub fn set_sample_seed(conn: &Connection, is_sample: bool) -> Result<()> {
    if is_sample {
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?1, '1')
             ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            [SAMPLE_SEED_KEY],
        )?;
    } else {
        conn.execute("DELETE FROM meta WHERE key = ?1", [SAMPLE_SEED_KEY])?;
    }
    Ok(())
}

/// Removes all conversations, messages, segments, and graph edges while preserving UI settings.
pub fn clear_conversations(conn: &Connection) -> Result<()> {
    conn.execute("DELETE FROM edges", [])?;
    conn.execute("DELETE FROM segments", [])?;
    conn.execute("DELETE FROM messages", [])?;
    conn.execute("DELETE FROM messages_fts", [])?;
    conn.execute("DELETE FROM conversations", [])?;
    conn.execute("DELETE FROM meta WHERE key IN (?1, 'graph_stale')", [SAMPLE_SEED_KEY])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fts5_search_finds_messages_and_handles_punctuation() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(SCHEMA).unwrap();
        let conv = Conversation {
            id: "c1".into(),
            title: "Quick question".into(),
            create_time: 100.0,
            update_time: 100.0,
            messages: vec![Message {
                role: "user".into(),
                create_time: Some(100.0),
                text: "How do I configure wgpu shaders for C++ and Rust?".into(),
            }],
        };
        upsert_conversation(&conn, &conv, b"hash1").unwrap();

        let hits = search_conversations(&conn, "wgpu shaders", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].conversation_id, "c1");
        assert!(hits[0].snippet.as_deref().is_some_and(|s| s.contains("wgpu")));

        // Special characters and punctuation-only queries should not fail FTS5 parsing.
        let special = search_conversations(&conn, "C++: (test) \"quote\"", 10).unwrap();
        assert!(special.is_empty());
        let punct_only = search_conversations(&conn, "--- ++ ### ___", 10).unwrap();
        assert!(punct_only.is_empty());

        let agg = message_aggregate(&conn).unwrap();
        assert_eq!(agg.total_messages, 1);
        assert_eq!(agg.user_messages, 1);
        assert_eq!(agg.longest_chat, Some(("c1".into(), 1)));
        assert!(agg.total_chars > 0);
        // Local UTC offset must be within valid timezone bounds (-14h..=+14h).
        let offset = local_utc_offset_secs(&conn);
        assert!((-14 * 3600..=14 * 3600).contains(&offset));
    }
}
