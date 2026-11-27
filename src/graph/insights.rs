//! Precomputed temporal, volumetric, and topological statistics for the bottom-right Insights HUD.

use std::collections::{BTreeMap, HashMap};

use crate::database::sqlite::MessageAggregate;
use crate::graph::{GraphEdge, Node};

/// Earliest plausible real-world timestamp (2000-01-01 UTC) used to ignore stray epoch-0 rows
/// while still allowing synthetic tests with small positive timestamps when no modern dates exist.
const MODERN_EPOCH: f64 = 946_684_800.0;

#[derive(Clone, Debug, Default)]
pub struct BrainInsights {
    pub total_chats: usize,
    pub dated_chats: u64,
    pub span_days: u64,
    pub active_days: u64,
    /// UTC-midnight unix timestamp representing the earliest local calendar day with a chat.
    pub first_day_unix: Option<f64>,
    /// UTC-midnight unix timestamp representing the latest local calendar day with a chat.
    pub last_day_unix: Option<f64>,
    pub avg_chats_per_day: f64,
    pub avg_chats_per_active_day: f64,
    pub longest_streak_days: u64,
    /// `(start_day_unix, end_day_unix)` for the longest consecutive-day streak.
    pub longest_streak_range: Option<(f64, f64)>,
    /// `(day_unix, count)` for the single busiest local calendar day.
    pub busiest_day: Option<(f64, u32)>,
    /// `(weekday_idx 0=Mon..=6=Sun, count, share 0..=1)`.
    pub peak_weekday: Option<(usize, u32, f32)>,
    /// `(hour 0..=23, count, share 0..=1)` in local time.
    pub peak_hour: Option<(u8, u32, f32)>,
    pub total_messages: u64,
    pub user_messages: u64,
    pub avg_msgs_per_chat: f64,
    pub est_words: u64,
    pub est_user_words: u64,
    /// `(node_index, local_day_unix)` of the earliest dated conversation.
    pub first_chat: Option<(usize, f64)>,
    /// `(node_index, message_count)` of the longest conversation.
    pub longest_chat: Option<(usize, u64)>,
    /// `(node_index, candidate_degree)` of the most semantically connected hub conversation.
    pub top_hub: Option<(usize, usize)>,
    pub avg_links_per_chat: f64,
}

impl BrainInsights {
    pub fn compute(
        nodes: &[Node],
        edges: &[GraphEdge],
        adjacency: &[Vec<(usize, f32)>],
        id_index: &HashMap<String, usize>,
        messages: &MessageAggregate,
        local_offset_secs: i64,
    ) -> Self {
        let total_chats = nodes.len();
        if total_chats == 0 {
            return Self::default();
        }

        let has_modern = nodes.iter().any(|n| n.create_time.is_finite() && n.create_time >= MODERN_EPOCH);
        let min_valid = if has_modern { MODERN_EPOCH } else { 1.0 };

        let mut day_counts: BTreeMap<i64, u32> = BTreeMap::new();
        let mut weekday_counts = [0u32; 7];
        let mut hour_counts = [0u32; 24];
        let mut dated_chats = 0u64;
        let mut earliest: Option<(f64, usize, i64)> = None;

        for (idx, node) in nodes.iter().enumerate() {
            if !node.create_time.is_finite() || node.create_time < min_valid {
                continue;
            }
            let local_secs = (node.create_time + local_offset_secs as f64).floor() as i64;
            let day = local_secs.div_euclid(86_400);
            let hour = (local_secs.rem_euclid(86_400) / 3_600) as usize;
            // 1970-01-01 (day 0) was Thursday -> index 3 when Mon=0..Sun=6.
            let weekday = (day + 3).rem_euclid(7) as usize;

            if earliest.is_none_or(|(t, _, _)| node.create_time < t) {
                earliest = Some((node.create_time, idx, day));
            }
            *day_counts.entry(day).or_insert(0) += 1;
            weekday_counts[weekday] += 1;
            hour_counts[hour] += 1;
            dated_chats += 1;
        }
        let first_chat = earliest.map(|(_, idx, day)| (idx, day as f64 * 86_400.0));

        let (first_day_unix, last_day_unix, span_days, active_days) =
            if let (Some((&first_day, _)), Some((&last_day, _))) =
                (day_counts.first_key_value(), day_counts.last_key_value())
            {
                let span = (last_day - first_day + 1).max(1) as u64;
                (Some(first_day as f64 * 86_400.0), Some(last_day as f64 * 86_400.0), span, day_counts.len() as u64)
            } else {
                (None, None, 0, 0)
            };

        let avg_chats_per_day = if span_days > 0 { dated_chats as f64 / span_days as f64 } else { 0.0 };
        let avg_chats_per_active_day = if active_days > 0 { dated_chats as f64 / active_days as f64 } else { 0.0 };

        // Longest consecutive active-day streak.
        let mut longest_streak_days = 0u64;
        let mut longest_streak_range: Option<(f64, f64)> = None;
        let mut run_start = 0i64;
        let mut prev_day: Option<i64> = None;
        let mut run_len = 0u64;
        for &day in day_counts.keys() {
            if prev_day.is_some_and(|p| day == p + 1) {
                run_len += 1;
            } else {
                run_start = day;
                run_len = 1;
            }
            prev_day = Some(day);
            if run_len >= longest_streak_days {
                longest_streak_days = run_len;
                longest_streak_range = Some((run_start as f64 * 86_400.0, day as f64 * 86_400.0));
            }
        }

        // Single busiest day (ties favor the most recent day).
        let busiest_day = day_counts
            .iter()
            .max_by_key(|&(&day, &cnt)| (cnt, day))
            .map(|(&day, &cnt)| (day as f64 * 86_400.0, cnt));

        let peak_weekday = if dated_chats > 0 {
            weekday_counts
                .iter()
                .enumerate()
                .max_by_key(|&(_, &cnt)| cnt)
                .filter(|&(_, &cnt)| cnt > 0)
                .map(|(idx, &cnt)| (idx, cnt, cnt as f32 / dated_chats as f32))
        } else {
            None
        };

        let peak_hour = if dated_chats > 0 {
            hour_counts
                .iter()
                .enumerate()
                .max_by_key(|&(_, &cnt)| cnt)
                .filter(|&(_, &cnt)| cnt > 0)
                .map(|(h, &cnt)| (h as u8, cnt, cnt as f32 / dated_chats as f32))
        } else {
            None
        };

        let avg_msgs_per_chat = messages.total_messages as f64 / total_chats as f64;
        // Average English/code word length + whitespace is ~5.5 characters.
        let est_words = (messages.total_chars as f64 / 5.5).round() as u64;
        let est_user_words = (messages.user_chars as f64 / 5.5).round() as u64;
        let longest_chat = messages
            .longest_chat
            .as_ref()
            .and_then(|(id, cnt)| id_index.get(id).copied().map(|idx| (idx, *cnt)));

        let top_hub = adjacency
            .iter()
            .enumerate()
            .max_by_key(|&(_, list)| list.len())
            .filter(|&(_, list)| !list.is_empty())
            .map(|(idx, list)| (idx, list.len()));
        let avg_links_per_chat = (edges.len() * 2) as f64 / total_chats as f64;

        Self {
            total_chats,
            dated_chats,
            span_days,
            active_days,
            first_day_unix,
            last_day_unix,
            avg_chats_per_day,
            avg_chats_per_active_day,
            longest_streak_days,
            longest_streak_range,
            busiest_day,
            peak_weekday,
            peak_hour,
            total_messages: messages.total_messages,
            user_messages: messages.user_messages,
            avg_msgs_per_chat,
            est_words,
            est_user_words,
            first_chat,
            longest_chat,
            top_hub,
            avg_links_per_chat,
        }
    }
}

pub fn weekday_short(idx: usize) -> &'static str {
    const NAMES: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    NAMES.get(idx).copied().unwrap_or("Mon")
}

pub fn weekday_full(idx: usize) -> &'static str {
    const NAMES: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
    NAMES.get(idx).copied().unwrap_or("Monday")
}

pub fn chronotype(hour: u8) -> &'static str {
    match hour {
        5..=8 => "Early bird",
        9..=11 => "Morning thinker",
        12..=16 => "Afternoon builder",
        17..=20 => "Evening creator",
        21..=23 => "Night owl",
        _ => "Midnight coder",
    }
}

/// Formats integer counts compactly: exact with comma separators below 10k, `k` / `M` above.
pub fn format_compact(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        format_with_commas(n)
    }
}

pub fn format_with_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: &str, create_time: f64) -> Node {
        Node { id: id.into(), title: id.into(), create_time, update_time: create_time, position: [0.0; 3] }
    }

    #[test]
    fn computes_averages_streaks_peaks_and_hubs() {
        // Base day: 2025-01-06 00:00:00 UTC (Monday: 1_736_121_600).
        let mon = 1_736_121_600.0;
        let day = 86_400.0;
        let nodes = vec![
            node("a", mon + 22.0 * 3600.0),           // Mon 22:00
            node("b", mon + 22.5 * 3600.0),           // Mon 22:30
            node("c", mon + day + 22.0 * 3600.0),     // Tue 22:00
            node("d", mon + 2.0 * day + 14.0 * 3600.0), // Wed 14:00
            node("e", mon + 4.0 * day + 22.0 * 3600.0), // Fri 22:00 (gap on Thu)
            node("z", 0.0),                           // Invalid epoch-0 ignored for date metrics
        ];
        let edges = vec![
            GraphEdge { a: 0, b: 1, similarity: 0.95 },
            GraphEdge { a: 0, b: 2, similarity: 0.91 },
            GraphEdge { a: 1, b: 2, similarity: 0.90 },
        ];
        let adjacency = vec![
            vec![(1, 0.95), (2, 0.91)],
            vec![(0, 0.95), (2, 0.90)],
            vec![(0, 0.91), (1, 0.90)],
            vec![],
            vec![],
            vec![],
        ];
        let id_index: HashMap<String, usize> =
            nodes.iter().enumerate().map(|(i, n)| (n.id.clone(), i)).collect();
        let messages = MessageAggregate {
            total_messages: 60,
            user_messages: 30,
            total_chars: 55_000,
            user_chars: 11_000,
            longest_chat: Some(("b".into(), 24)),
        };

        let ins = BrainInsights::compute(&nodes, &edges, &adjacency, &id_index, &messages, 0);
        assert_eq!(ins.total_chats, 6);
        assert_eq!(ins.dated_chats, 5);
        assert_eq!(ins.span_days, 5); // Mon..Fri inclusive
        assert_eq!(ins.active_days, 4); // Mon, Tue, Wed, Fri
        assert!((ins.avg_chats_per_day - 1.0).abs() < 1e-6);
        assert!((ins.avg_chats_per_active_day - 1.25).abs() < 1e-6);
        assert_eq!(ins.longest_streak_days, 3); // Mon-Tue-Wed
        assert_eq!(ins.busiest_day, Some((mon, 2)));
        assert_eq!(ins.peak_weekday.map(|(w, c, _)| (w, c)), Some((0, 2))); // Monday
        assert_eq!(ins.peak_hour.map(|(h, c, _)| (h, c)), Some((22, 4)));
        assert_eq!(ins.est_words, 10_000);
        assert_eq!(ins.est_user_words, 2_000);
        assert_eq!(ins.first_chat, Some((0, mon)));
        assert_eq!(ins.longest_chat, Some((1, 24)));
        assert_eq!(ins.top_hub.map(|(_, deg)| deg), Some(2));
        assert!((ins.avg_links_per_chat - 1.0).abs() < 1e-6);
    }

    #[test]
    fn formats_compact_numbers_cleanly() {
        assert_eq!(format_compact(42), "42");
        assert_eq!(format_compact(7_697), "7,697");
        assert_eq!(format_compact(55_555), "55.6k");
        assert_eq!(format_compact(12_450_000), "12.4M");
    }
}
