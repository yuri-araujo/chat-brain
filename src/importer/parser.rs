//! Parses `conversations.json` from the ChatGPT data export: ids, titles, timestamps
//! and message text along the active branch (`current_node` → root), skipping non-text parts.

use std::collections::HashMap;
use std::fmt;
use std::io::{BufReader, Read};

use anyhow::Result;
use serde::Deserialize;
use serde::de::{self, SeqAccess, Visitor};
use serde_json::Value;

/// A conversation reduced to the visible text along its active branch.
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub create_time: f64,
    pub update_time: f64,
    pub messages: Vec<Message>,
}

pub struct Message {
    pub role: String,
    pub create_time: Option<f64>,
    pub text: String,
}

/// Streams the export array, calling `each` once per conversation so the whole file is
/// never held in memory. Returns the number of entries skipped for lacking an id.
pub fn parse_export<R: Read>(
    reader: R,
    each: impl FnMut(Conversation) -> Result<()>,
) -> Result<usize> {
    let mut de = serde_json::Deserializer::from_reader(BufReader::new(reader));
    let skipped = de::Deserializer::deserialize_seq(&mut de, ExportVisitor(each))?;
    de.end()?;
    Ok(skipped)
}

/// Parses an in-memory JSON payload containing either a single ChatGPT conversation object,
/// an array of conversation objects, or `{ "conversations": [...] }`.
/// Returns `(conversations, missing_id_count)`.
pub fn parse_conversations_slice(bytes: &[u8]) -> Result<(Vec<Conversation>, usize)> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Payload {
        Wrapped { conversations: Vec<RawConversation> },
        Many(Vec<RawConversation>),
        One(RawConversation),
    }

    let raw_list = match serde_json::from_slice::<Payload>(bytes)? {
        Payload::Wrapped { conversations } => conversations,
        Payload::Many(list) => list,
        Payload::One(one) => vec![one],
    };
    let mut conversations = Vec::with_capacity(raw_list.len());
    let mut missing_id = 0;
    for raw in raw_list {
        match raw.into_conversation() {
            Some(conv) => conversations.push(conv),
            None => missing_id += 1,
        }
    }
    Ok((conversations, missing_id))
}

struct ExportVisitor<F>(F);

impl<'de, F: FnMut(Conversation) -> Result<()>> Visitor<'de> for ExportVisitor<F> {
    type Value = usize;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("an array of conversations")
    }

    fn visit_seq<A: SeqAccess<'de>>(mut self, mut seq: A) -> Result<usize, A::Error> {
        let mut skipped = 0;
        while let Some(raw) = seq.next_element::<RawConversation>()? {
            match raw.into_conversation() {
                Some(conversation) => {
                    (self.0)(conversation).map_err(|e| de::Error::custom(format!("{e:#}")))?
                }
                None => skipped += 1,
            }
        }
        Ok(skipped)
    }
}

#[derive(Deserialize)]
struct RawConversation {
    id: Option<String>,
    conversation_id: Option<String>,
    title: Option<String>,
    create_time: Option<f64>,
    update_time: Option<f64>,
    current_node: Option<String>,
    #[serde(default)]
    mapping: HashMap<String, RawNode>,
}

#[derive(Deserialize)]
struct RawNode {
    message: Option<RawMessage>,
    parent: Option<String>,
}

#[derive(Deserialize)]
struct RawMessage {
    author: Option<RawAuthor>,
    create_time: Option<f64>,
    content: Option<RawContent>,
    recipient: Option<String>,
    metadata: Option<RawMetadata>,
}

#[derive(Deserialize)]
struct RawAuthor {
    role: String,
}

#[derive(Deserialize)]
struct RawContent {
    #[serde(default)]
    content_type: String,
    parts: Option<Vec<Value>>,
}

#[derive(Deserialize)]
struct RawMetadata {
    is_visually_hidden_from_conversation: Option<bool>,
}

impl RawConversation {
    fn into_conversation(self) -> Option<Conversation> {
        let id = self.conversation_id.or(self.id).filter(|s| !s.trim().is_empty())?;
        let messages: Vec<Message> = active_branch(self.mapping, self.current_node)
            .into_iter()
            .filter_map(visible_message)
            .collect();
        let create_time = self
            .create_time
            .or_else(|| messages.first().and_then(|m| m.create_time))
            .unwrap_or(0.0);
        Some(Conversation {
            id,
            title: self.title.map(|t| t.trim().to_owned()).unwrap_or_default(),
            create_time,
            update_time: self.update_time.unwrap_or(create_time),
            messages,
        })
    }
}

/// Messages from the root to `current_node`, the branch the user last saw. Regenerated or
/// edited alternatives live on sibling branches and are dropped. Without a usable
/// `current_node`, the most recently created node stands in for it.
fn active_branch(mut mapping: HashMap<String, RawNode>, current: Option<String>) -> Vec<RawMessage> {
    let mut cursor = current.filter(|id| mapping.contains_key(id)).or_else(|| {
        let time = |node: &RawNode| node.message.as_ref().and_then(|m| m.create_time).unwrap_or(f64::MIN);
        mapping
            .iter()
            .max_by(|a, b| time(a.1).total_cmp(&time(b.1)))
            .map(|(id, _)| id.clone())
    });
    let mut path = Vec::new();
    // Removing visited nodes also terminates on malformed, cyclic parent links.
    while let Some(node) = cursor.and_then(|id| mapping.remove(&id)) {
        path.extend(node.message);
        cursor = node.parent;
    }
    path.reverse();
    path
}

/// The text a reader of the conversation sees. Drops system prompts, tool traffic, hidden
/// context and non-text content (images, code execution, browsing, reasoning).
fn visible_message(message: RawMessage) -> Option<Message> {
    let role = message.author?.role;
    let content = message.content?;
    let hidden = message
        .metadata
        .and_then(|m| m.is_visually_hidden_from_conversation)
        .unwrap_or(false);
    let to_tool = message.recipient.is_some_and(|r| r != "all");
    let textual = matches!(content.content_type.as_str(), "text" | "multimodal_text");
    if hidden || to_tool || !textual || !matches!(role.as_str(), "user" | "assistant") {
        return None;
    }

    let mut text = String::new();
    for part in content.parts.unwrap_or_default() {
        let part = match part {
            Value::String(s) => s,
            Value::Object(mut o)
                if o.get("content_type").and_then(Value::as_str) == Some("audio_transcription") =>
            {
                match o.remove("text") {
                    Some(Value::String(s)) => s,
                    _ => continue,
                }
            }
            _ => continue,
        };
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if !text.is_empty() {
            text.push_str("\n\n");
        }
        text.push_str(part);
    }
    (!text.is_empty()).then_some(Message { role, create_time: message.create_time, text })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn node(parent: &str, role: &str, content: Value, time: f64) -> Value {
        json!({
            "parent": parent,
            "message": {"author": {"role": role}, "create_time": time, "content": content, "recipient": "all"}
        })
    }

    fn text(s: &str) -> Value {
        json!({"content_type": "text", "parts": [s]})
    }

    fn parse(export: Value) -> (Vec<Conversation>, usize) {
        let bytes = serde_json::to_vec(&export).unwrap();
        let mut out = Vec::new();
        let skipped = parse_export(bytes.as_slice(), |c| {
            out.push(c);
            Ok(())
        })
        .unwrap();
        (out, skipped)
    }

    fn branching_mapping() -> Value {
        json!({
            "root": {"parent": null, "message": null},
            "sys": node("root", "system", text("You are ChatGPT"), 1.0),
            "ctx": {
                "parent": "sys",
                "message": {
                    "author": {"role": "user"}, "create_time": 1.5, "content": text("custom instructions"),
                    "metadata": {"is_visually_hidden_from_conversation": true}
                }
            },
            "u1": node("ctx", "user", json!({
                "content_type": "multimodal_text",
                "parts": [{"content_type": "image_asset_pointer"}, "What is this?"]
            }), 2.0),
            "old": node("u1", "assistant", text("Old answer"), 3.0),
            "call": {
                "parent": "u1",
                "message": {
                    "author": {"role": "assistant"}, "create_time": 4.0, "recipient": "python",
                    "content": {"content_type": "code", "text": "print(1)"}
                }
            },
            "out": node("call", "tool", text("1"), 5.0),
            "new": node("out", "assistant", text("New answer"), 6.0)
        })
    }

    fn texts(c: &Conversation) -> Vec<(&str, &str)> {
        c.messages.iter().map(|m| (m.role.as_str(), m.text.as_str())).collect()
    }

    #[test]
    fn follows_current_node_and_keeps_only_visible_text() {
        let (convs, skipped) = parse(json!([{
            "conversation_id": "c1", "title": " Telescopes ", "create_time": 1.0, "update_time": 9.0,
            "current_node": "new", "mapping": branching_mapping()
        }]));
        assert_eq!(skipped, 0);
        assert_eq!(convs[0].title, "Telescopes");
        assert_eq!(texts(&convs[0]), [("user", "What is this?"), ("assistant", "New answer")]);
    }

    #[test]
    fn current_node_on_older_branch_wins_over_newer_sibling() {
        let (convs, _) = parse(json!([{
            "conversation_id": "c1", "current_node": "old", "mapping": branching_mapping()
        }]));
        assert_eq!(texts(&convs[0]), [("user", "What is this?"), ("assistant", "Old answer")]);
        assert_eq!(convs[0].create_time, 2.0, "falls back to the first message time");
    }

    #[test]
    fn missing_current_node_falls_back_to_latest_message() {
        let (convs, _) = parse(json!([{"id": "c1", "mapping": branching_mapping()}]));
        assert_eq!(convs[0].messages.last().unwrap().text, "New answer");
    }

    #[test]
    fn entries_without_id_are_skipped_and_counted() {
        let (convs, skipped) = parse(json!([
            {"title": "orphan", "mapping": {}},
            {"conversation_id": "c2", "mapping": {}}
        ]));
        assert_eq!(skipped, 1);
        assert_eq!(convs.len(), 1);
        assert_eq!(convs[0].id, "c2");
    }

    #[test]
    fn parses_single_array_and_wrapped_sync_payloads() {
        let single = json!({
            "conversation_id": "single-1",
            "title": "Live chat",
            "create_time": 10.0,
            "update_time": 20.0,
            "current_node": "new",
            "mapping": branching_mapping()
        });
        let (convs, missing) = parse_conversations_slice(&serde_json::to_vec(&single).unwrap()).unwrap();
        assert_eq!(missing, 0);
        assert_eq!(convs.len(), 1);
        assert_eq!(convs[0].id, "single-1");
        assert_eq!(convs[0].title, "Live chat");

        let wrapped = json!({ "conversations": [single] });
        let (convs, missing) = parse_conversations_slice(&serde_json::to_vec(&wrapped).unwrap()).unwrap();
        assert_eq!(missing, 0);
        assert_eq!(convs.len(), 1);
        assert_eq!(convs[0].id, "single-1");
    }
}
