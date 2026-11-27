//! Splits a conversation into embedding-sized chunks.
//!
//! Turns (a user message plus the replies to it) are packed greedily into chunks of at
//! most [`CHUNK_TOKENS`], each prefixed with the conversation title. Assistant replies are
//! cut to their opening [`ASSISTANT_TOKENS`] since the user's side carries the intent,
//! fenced code collapses to a short marker, a single message too long for one chunk splits
//! at paragraph or sentence breaks, and fragments under [`MIN_CHUNK_TOKENS`] merge into a
//! neighbour so they don't match everything.

use std::borrow::Cow;

use anyhow::Result;

use super::parser::Message;

/// Bump whenever chunk output changes; stored segments are then rebuilt.
pub const CHUNKING_VERSION: u32 = 1;

const CHUNK_TOKENS: usize = 400;
const ASSISTANT_TOKENS: usize = 200;
const MIN_CHUNK_TOKENS: usize = 20;
const CODE_LINES: usize = 3;

/// Tokenization as seen by the embedding model, without special tokens.
pub trait Tokens {
    /// Byte offset in `text` where each token ends; non-decreasing, on char boundaries.
    fn token_ends(&self, text: &str) -> Result<Vec<usize>>;
}

pub struct Chunk {
    pub text: String,
    pub tokens: usize,
}

struct Piece<'a> {
    text: &'a str,
    tokens: usize,
}

pub fn chunk(title: &str, messages: &[Message], tokenizer: &impl Tokens) -> Result<Vec<Chunk>> {
    let texts: Vec<Cow<str>> = messages.iter().map(|m| collapse_code(&m.text)).collect();

    // Turns as lists of pieces; a reply before any user message opens its own turn.
    let mut turns: Vec<Vec<Piece>> = Vec::new();
    for (message, text) in messages.iter().zip(&texts) {
        let mut ends = tokenizer.token_ends(text)?;
        let mut text: &str = text;
        if message.role == "assistant" && ends.len() > ASSISTANT_TOKENS {
            text = &text[..ends[ASSISTANT_TOKENS - 1]];
            ends.truncate(ASSISTANT_TOKENS);
        }
        if message.role == "user" || turns.is_empty() {
            turns.push(Vec::new());
        }
        turns.last_mut().unwrap().extend(split_long(text, &ends, CHUNK_TOKENS));
    }

    // A turn that fits stays whole; an oversized one packs piece by piece.
    let mut bodies: Vec<Chunk> = Vec::new();
    let mut current = Chunk { text: String::new(), tokens: 0 };
    for turn in &turns {
        let turn_tokens: usize = turn.iter().map(|p| p.tokens).sum();
        let units: Vec<&[Piece]> = if turn_tokens <= CHUNK_TOKENS {
            vec![turn.as_slice()]
        } else {
            turn.chunks(1).collect()
        };
        for unit in units {
            let unit_tokens: usize = unit.iter().map(|p| p.tokens).sum();
            if current.tokens > 0 && current.tokens + unit_tokens > CHUNK_TOKENS {
                bodies.push(std::mem::replace(&mut current, Chunk { text: String::new(), tokens: 0 }));
            }
            for piece in unit {
                append(&mut current, piece.text, piece.tokens);
            }
        }
    }
    if current.tokens > 0 {
        bodies.push(current);
    }

    let mut merged: Vec<Chunk> = Vec::with_capacity(bodies.len());
    for body in bodies {
        match merged.last_mut() {
            Some(prev) if prev.tokens < MIN_CHUNK_TOKENS || body.tokens < MIN_CHUNK_TOKENS => {
                append(prev, &body.text, body.tokens)
            }
            _ => merged.push(body),
        }
    }

    let title = title.trim();
    if title.is_empty() {
        return Ok(merged);
    }
    // Cap oversized titles so `title + body` stays within the model's 512-token limit.
    let title_ends = tokenizer.token_ends(title)?;
    const MAX_TITLE_TOKENS: usize = 64;
    let (title, title_tokens) = if title_ends.len() > MAX_TITLE_TOKENS {
        (&title[..title_ends[MAX_TITLE_TOKENS - 1]], MAX_TITLE_TOKENS)
    } else {
        (title, title_ends.len())
    };
    Ok(merged
        .into_iter()
        .map(|body| Chunk { text: format!("{title}\n\n{}", body.text), tokens: title_tokens + body.tokens })
        .collect())
}

fn append(chunk: &mut Chunk, text: &str, tokens: usize) {
    if !chunk.text.is_empty() {
        chunk.text.push_str("\n\n");
    }
    chunk.text.push_str(text);
    chunk.tokens += tokens;
}

/// Replaces each fenced code block with `[code: lang]` and its first [`CODE_LINES`]
/// non-blank lines; sentence embedding models represent code poorly and long pastes
/// would otherwise dominate a chunk.
fn collapse_code(text: &str) -> Cow<'_, str> {
    if !text.contains("```") {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut kept_in_block: Option<usize> = None;
    for line in text.lines() {
        let fence = line.trim_start().strip_prefix("```");
        match (kept_in_block, fence) {
            (None, Some(lang)) => {
                let lang = lang.trim();
                out.push_str("[code");
                if !lang.is_empty() {
                    out.push_str(": ");
                    out.push_str(lang);
                }
                out.push_str("]\n");
                kept_in_block = Some(0);
            }
            (Some(_), Some(_)) => kept_in_block = None,
            (Some(kept), None) => {
                if kept < CODE_LINES && !line.trim().is_empty() {
                    out.push_str(line);
                    out.push('\n');
                    kept_in_block = Some(kept + 1);
                }
            }
            (None, None) => {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    out.truncate(out.trim_end().len());
    Cow::Owned(out)
}

/// Splits `text` into pieces of at most `budget` tokens, cutting at the last paragraph,
/// line or sentence break in the back half of each window, or mid-text if there is none.
fn split_long<'a>(text: &'a str, ends: &[usize], budget: usize) -> Vec<Piece<'a>> {
    let mut pieces = Vec::new();
    let (mut pos, mut tok) = (0, 0);
    while ends.len() - tok > budget {
        let limit = ends[tok + budget - 1];
        let floor = ends[tok + budget / 2];
        let cut = natural_break(&text[..limit], floor).unwrap_or(limit);
        let next = tok + ends[tok..].partition_point(|&end| end <= cut);
        push_piece(&mut pieces, &text[pos..cut], next - tok);
        (pos, tok) = (cut, next);
    }
    push_piece(&mut pieces, &text[pos..], ends.len() - tok);
    pieces
}

fn push_piece<'a>(pieces: &mut Vec<Piece<'a>>, text: &'a str, tokens: usize) {
    let text = text.trim();
    if !text.is_empty() && tokens > 0 {
        pieces.push(Piece { text, tokens });
    }
}

fn natural_break(text: &str, from: usize) -> Option<usize> {
    let window = &text[from..];
    if let Some(i) = window.rfind("\n\n") {
        return Some(from + i + 2);
    }
    if let Some(i) = window.rfind('\n') {
        return Some(from + i + 1);
    }
    window
        .char_indices()
        .rev()
        .find(|&(i, c)| {
            matches!(c, '。' | '！' | '？')
                || (matches!(c, '.' | '!' | '?') && window[i + 1..].starts_with(char::is_whitespace))
        })
        .map(|(i, c)| from + i + c.len_utf8())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One token per whitespace-separated word.
    struct Words;

    impl Tokens for Words {
        fn token_ends(&self, text: &str) -> Result<Vec<usize>> {
            let mut ends = Vec::new();
            let mut in_word = false;
            for (i, c) in text.char_indices() {
                if c.is_whitespace() && in_word {
                    ends.push(i);
                }
                in_word = !c.is_whitespace();
            }
            if in_word {
                ends.push(text.len());
            }
            Ok(ends)
        }
    }

    fn msg(role: &str, text: &str) -> Message {
        Message { role: role.into(), create_time: None, text: text.into() }
    }

    fn words(prefix: &str, n: usize) -> String {
        (0..n).map(|i| format!("{prefix}{i}")).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn packs_whole_turns_and_merges_tiny_tail() {
        let messages = [
            msg("user", &words("a", 50)),
            msg("assistant", &words("b", 100)),
            msg("user", &words("c", 50)),
            msg("assistant", &words("d", 100)),
            msg("user", &words("e", 50)),
            msg("assistant", &words("f", 100)),
            msg("user", &words("g", 240)),
            msg("assistant", &words("h", 5)),
            msg("user", &words("t", 10)),
        ];
        let chunks = chunk("Title", &messages, &Words).unwrap();
        let bodies: Vec<&str> = chunks.iter().map(|c| c.text.strip_prefix("Title\n\n").unwrap()).collect();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[0].starts_with("a0 ") && bodies[0].ends_with("d99"));
        assert!(bodies[1].starts_with("e0 ") && bodies[1].ends_with("t9"), "tiny tail merged");
        assert_eq!(chunks[1].tokens, 1 + 150 + 245 + 10);
    }

    #[test]
    fn caps_assistant_replies_but_not_user_messages() {
        let messages = [msg("user", &words("u", 300)), msg("assistant", &words("a", 300))];
        let chunks = chunk("", &messages, &Words).unwrap();
        let all = chunks.iter().map(|c| c.text.as_str()).collect::<Vec<_>>().join(" ");
        assert!(all.contains("u299"));
        assert!(all.contains("a199") && !all.contains("a200"));
    }

    #[test]
    fn collapses_fenced_code() {
        let text = "Try this:\n```rust\nfn a() {}\n\nfn b() {}\nfn c() {}\nfn d() {}\n```\nDone.";
        assert_eq!(collapse_code(text), "Try this:\n[code: rust]\nfn a() {}\nfn b() {}\nfn c() {}\nDone.");
    }

    #[test]
    fn splits_long_message_at_paragraphs_without_losing_text() {
        let paragraphs: Vec<String> = (0..10).map(|p| words(&format!("p{p}w"), 120)).collect();
        let text = paragraphs.join("\n\n");
        let chunks = chunk("", &[msg("user", &text)], &Words).unwrap();
        assert!(chunks.iter().all(|c| c.tokens <= CHUNK_TOKENS));
        assert!(chunks.iter().all(|c| c.text.starts_with('p') && c.text.ends_with("w119")));
        let rejoined: Vec<&str> = chunks.iter().flat_map(|c| c.text.split_whitespace()).collect();
        assert_eq!(rejoined, text.split_whitespace().collect::<Vec<_>>());
    }
}
