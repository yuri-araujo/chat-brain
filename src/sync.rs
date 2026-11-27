//! Lightweight localhost-only HTTP/1.1 sync endpoint (`127.0.0.1`) for the companion
//! browser extension (Firefox Nightly & Brave). Uses only `std::net` with constant-time
//! bearer token auth, strict extension-only origin checks, and Condvar-backed long-polling
//! so app-initiated Refresh commands and auto-capture toggles reach the browser instantly.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::json;

use crate::database::sqlite;
use crate::importer::parser::{self, Conversation};

const MAX_HEADER_BYTES: usize = 32 * 1024;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(10);
const WAIT_IO_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_WAIT_SECS: u64 = 20;
const MAX_ACTIVE_CONNS: usize = 16;
const EXTENSION_ONLINE_TTL: Duration = Duration::from_secs(35);
const CLIENT_STATUS_TTL: Duration = Duration::from_secs(8);
const REFRESH_NO_RESPONSE_TIMEOUT: Duration = Duration::from_secs(6);

struct ControlState {
    auto_capture: bool,
    refresh_seq: u64,
    refresh_limit: usize,
    shutting_down: bool,
}

struct ClientReport {
    message: String,
    active: bool,
    at: Instant,
}

/// Shared state observed by both the HTTP sync server and the main UI loop.
pub struct SyncState {
    token: Mutex<String>,
    control: Mutex<ControlState>,
    control_cv: Condvar,
    conversation_count: AtomicUsize,
    busy: AtomicBool,
    synced_session: AtomicU64,
    pending_count: AtomicUsize,
    last_sync_summary: Mutex<Option<String>>,
    last_sync_at: Mutex<Option<Instant>>,
    extension_last_seen: Mutex<Option<Instant>>,
    client_report: Mutex<Option<ClientReport>>,
    refresh_waiting_since: Mutex<Option<Instant>>,
}

impl SyncState {
    pub fn new(token: String, conversation_count: usize, auto_capture: bool) -> Self {
        Self {
            token: Mutex::new(token),
            control: Mutex::new(ControlState {
                auto_capture,
                refresh_seq: 0,
                refresh_limit: 30,
                shutting_down: false,
            }),
            control_cv: Condvar::new(),
            conversation_count: AtomicUsize::new(conversation_count),
            busy: AtomicBool::new(false),
            synced_session: AtomicU64::new(0),
            pending_count: AtomicUsize::new(0),
            last_sync_summary: Mutex::new(None),
            last_sync_at: Mutex::new(None),
            extension_last_seen: Mutex::new(None),
            client_report: Mutex::new(None),
            refresh_waiting_since: Mutex::new(None),
        }
    }

    pub fn set_token(&self, token: String) {
        *self.token.lock().unwrap_or_else(|e| e.into_inner()) = token;
    }

    pub fn set_auto_capture(&self, enabled: bool) {
        let mut ctrl = self.control.lock().unwrap_or_else(|e| e.into_inner());
        if ctrl.auto_capture != enabled {
            ctrl.auto_capture = enabled;
            self.control_cv.notify_all();
        }
    }

    /// Triggers the connected browser extension to immediately pull recent/edited chats.
    pub fn request_refresh(&self, limit: usize) -> u64 {
        let mut ctrl = self.control.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.refresh_seq = ctrl.refresh_seq.wrapping_add(1).max(1);
        ctrl.refresh_limit = limit.clamp(1, 200);
        let seq = ctrl.refresh_seq;
        drop(ctrl);

        let now = Instant::now();
        *self.refresh_waiting_since.lock().unwrap_or_else(|e| e.into_inner()) = Some(now);
        *self.client_report.lock().unwrap_or_else(|e| e.into_inner()) = Some(ClientReport {
            message: "Requesting chats from browser…".to_owned(),
            active: true,
            at: now,
        });
        self.control_cv.notify_all();
        seq
    }

    pub fn reset_shutdown(&self) {
        let mut ctrl = self.control.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.shutting_down = false;
    }

    pub fn notify_shutdown(&self) {
        let mut ctrl = self.control.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.shutting_down = true;
        self.control_cv.notify_all();
    }

    pub fn set_conversation_count(&self, count: usize) {
        self.conversation_count.store(count, Ordering::Relaxed);
    }

    pub fn set_busy(&self, busy: bool) {
        self.busy.store(busy, Ordering::Relaxed);
    }

    pub fn set_pending_count(&self, pending: usize) {
        self.pending_count.store(pending, Ordering::Relaxed);
    }

    pub fn record_sync_result(&self, added_or_updated: usize, summary: String) {
        if added_or_updated > 0 {
            self.synced_session.fetch_add(added_or_updated as u64, Ordering::Relaxed);
        }
        *self.last_sync_summary.lock().unwrap_or_else(|e| e.into_inner()) = Some(summary);
        *self.last_sync_at.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    }

    fn touch_extension(&self) {
        *self.extension_last_seen.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    }

    fn set_client_report(&self, active: bool, message: String) {
        *self.refresh_waiting_since.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.client_report.lock().unwrap_or_else(|e| e.into_inner()) = Some(ClientReport {
            message,
            active,
            at: Instant::now(),
        });
    }

    fn control_snapshot(&self) -> (bool, u64, usize) {
        let ctrl = self.control.lock().unwrap_or_else(|e| e.into_inner());
        (ctrl.auto_capture, ctrl.refresh_seq, ctrl.refresh_limit)
    }

    fn wait_for_control_change(&self, since_seq: u64, known_auto: Option<bool>, timeout: Duration) -> (bool, u64, usize) {
        let mut ctrl = self.control.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + timeout;
        loop {
            let changed = ctrl.shutting_down
                || ctrl.refresh_seq != since_seq
                || known_auto.is_some_and(|a| a != ctrl.auto_capture);
            if changed {
                return (ctrl.auto_capture, ctrl.refresh_seq, ctrl.refresh_limit);
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return (ctrl.auto_capture, ctrl.refresh_seq, ctrl.refresh_limit);
            };
            let (guard, wait_res) = self.control_cv.wait_timeout(ctrl, remaining).unwrap_or_else(|e| e.into_inner());
            ctrl = guard;
            if wait_res.timed_out() {
                return (ctrl.auto_capture, ctrl.refresh_seq, ctrl.refresh_limit);
            }
        }
    }

    pub fn snapshot(&self, listening: bool, port: u16, bind_error: Option<String>) -> SyncStatus {
        let extension_connected = self
            .extension_last_seen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some_and(|at| at.elapsed() <= EXTENSION_ONLINE_TTL);

        // If user clicked Refresh and no browser extension answered within a few seconds, report clearly.
        let mut timed_out_refresh = false;
        {
            let mut wait_guard = self.refresh_waiting_since.lock().unwrap_or_else(|e| e.into_inner());
            if wait_guard.is_some_and(|at| at.elapsed() >= REFRESH_NO_RESPONSE_TIMEOUT) {
                *wait_guard = None;
                timed_out_refresh = true;
            }
        }
        if timed_out_refresh {
            *self.client_report.lock().unwrap_or_else(|e| e.into_inner()) = Some(ClientReport {
                message: "Error: Open chatgpt.com in Firefox / Brave to refresh".to_owned(),
                active: false,
                at: Instant::now(),
            });
        }

        let (client_status, refreshing) = {
            let mut guard = self.client_report.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(rep) = guard.as_ref() {
                let expired = if rep.active {
                    rep.at.elapsed() > Duration::from_secs(90)
                } else {
                    rep.at.elapsed() > CLIENT_STATUS_TTL
                };
                if expired {
                    *guard = None;
                    (None, false)
                } else {
                    (Some(rep.message.clone()), rep.active)
                }
            } else {
                (None, false)
            }
        };

        SyncStatus {
            listening,
            port,
            bind_error,
            extension_connected,
            synced_session: self.synced_session.load(Ordering::Relaxed),
            pending_count: self.pending_count.load(Ordering::Relaxed),
            last_sync_summary: self.last_sync_summary.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            client_status,
            refreshing,
        }
    }

    fn verify_token(&self, candidate: &str) -> bool {
        let expected = self.token.lock().unwrap_or_else(|e| e.into_inner());
        constant_time_eq(expected.as_bytes(), candidate.as_bytes())
    }
}

/// UI-friendly snapshot of the local browser sync server.
#[derive(Clone, Debug)]
pub struct SyncStatus {
    pub listening: bool,
    pub port: u16,
    pub bind_error: Option<String>,
    pub extension_connected: bool,
    pub synced_session: u64,
    pub pending_count: usize,
    pub last_sync_summary: Option<String>,
    pub client_status: Option<String>,
    pub refreshing: bool,
}

/// Owns the loopback TCP listener thread and shuts it down cleanly on drop.
pub struct SyncServer {
    port: u16,
    stop: Arc<AtomicBool>,
    state: Arc<SyncState>,
    handle: Option<JoinHandle<()>>,
}

impl SyncServer {
    pub fn start(
        port: u16,
        db_path: PathBuf,
        state: Arc<SyncState>,
        tx: mpsc::Sender<Vec<Conversation>>,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Self> {
        state.reset_shutdown();
        let addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, port);
        let listener =
            TcpListener::bind(addr).with_context(|| format!("binding browser sync server on 127.0.0.1:{port}"))?;
        let bound_port = listener.local_addr()?.port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let state_bg = state.clone();
        let active_conns = Arc::new(AtomicUsize::new(0));

        let handle = thread::Builder::new()
            .name("chat-brain-sync".into())
            .spawn(move || {
                for incoming in listener.incoming() {
                    if stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    let Ok(stream) = incoming else {
                        if stop_bg.load(Ordering::Acquire) {
                            break;
                        }
                        continue;
                    };
                    if active_conns.load(Ordering::Acquire) >= MAX_ACTIVE_CONNS {
                        drop(stream);
                        continue;
                    }
                    let db_path = db_path.clone();
                    let state = state_bg.clone();
                    let tx = tx.clone();
                    let wake = wake.clone();
                    let active = active_conns.clone();
                    active.fetch_add(1, Ordering::AcqRel);
                    let _ = thread::Builder::new().name("chat-brain-sync-req".into()).spawn(move || {
                        let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
                        let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
                        if let Err(err) = handle_connection(stream, &db_path, &state, &tx, &*wake) {
                            eprintln!("browser sync request error: {err:#}");
                        }
                        active.fetch_sub(1, Ordering::AcqRel);
                    });
                }
            })
            .context("spawning browser sync server thread")?;

        Ok(Self { port: bound_port, stop, state, handle: Some(handle) })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.state.notify_shutdown();
        let addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, self.port);
        let _ = TcpStream::connect_timeout(&addr.into(), Duration::from_millis(150));
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for SyncServer {
    fn drop(&mut self) {
        self.stop();
    }
}

struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn handle_connection(
    mut stream: TcpStream,
    db_path: &Path,
    state: &SyncState,
    tx: &mpsc::Sender<Vec<Conversation>>,
    wake: &(dyn Fn() + Send + Sync),
) -> Result<()> {
    let req = match read_request(&mut stream) {
        Ok(Some(req)) => req,
        Ok(None) => return Ok(()),
        Err(ReadError::TooLarge) => {
            write_json(&mut stream, 413, "Payload Too Large", None, &json!({ "ok": false, "error": "payload too large" }))?;
            return Ok(());
        }
        Err(ReadError::BadRequest(msg)) => {
            write_json(&mut stream, 400, "Bad Request", None, &json!({ "ok": false, "error": msg }))?;
            return Ok(());
        }
        Err(ReadError::Io) => return Ok(()),
    };

    let origin = req.headers.get("origin").map(String::as_str);
    if let Some(orig) = origin
        && !is_allowed_origin(orig)
    {
        write_json(&mut stream, 403, "Forbidden", None, &json!({ "ok": false, "error": "disallowed origin" }))?;
        return Ok(());
    }

    if req.method == "OPTIONS" {
        write_preflight(&mut stream, origin)?;
        return Ok(());
    }

    let provided_token = extract_token(&req.headers);
    if !provided_token.is_some_and(|t| state.verify_token(t)) {
        write_json(
            &mut stream,
            401,
            "Unauthorized",
            origin,
            &json!({ "ok": false, "error": "invalid or missing sync token" }),
        )?;
        return Ok(());
    }

    state.touch_extension();
    let (path, query) = req.path.split_once('?').unwrap_or((&req.path, ""));

    match (req.method.as_str(), path) {
        ("GET", "/api/health") => {
            let (auto_capture, refresh_seq, refresh_limit) = state.control_snapshot();
            let last_sync = state.last_sync_summary.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let last_sync_secs_ago = state
                .last_sync_at
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .map(|t| t.elapsed().as_secs());
            write_json(
                &mut stream,
                200,
                "OK",
                origin,
                &json!({
                    "ok": true,
                    "app": "chat-brain",
                    "version": env!("CARGO_PKG_VERSION"),
                    "conversations": state.conversation_count.load(Ordering::Relaxed),
                    "busy": state.busy.load(Ordering::Relaxed),
                    "synced_session": state.synced_session.load(Ordering::Relaxed),
                    "pending": state.pending_count.load(Ordering::Relaxed),
                    "auto_capture": auto_capture,
                    "refresh_seq": refresh_seq,
                    "refresh_limit": refresh_limit,
                    "last_sync_summary": last_sync,
                    "last_sync_secs_ago": last_sync_secs_ago,
                }),
            )?;
        }
        ("GET", "/api/wait") => {
            let params = parse_query(query);
            let since_seq = params.get("seq").and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
            let known_auto = params.get("auto").and_then(|v| match v.as_str() {
                "1" | "true" => Some(true),
                "0" | "false" => Some(false),
                _ => None,
            });
            let timeout_secs = params
                .get("timeout")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(MAX_WAIT_SECS)
                .clamp(1, MAX_WAIT_SECS);
            let _ = stream.set_write_timeout(Some(WAIT_IO_TIMEOUT));
            let (auto_capture, refresh_seq, refresh_limit) =
                state.wait_for_control_change(since_seq, known_auto, Duration::from_secs(timeout_secs));
            state.touch_extension();
            write_json(
                &mut stream,
                200,
                "OK",
                origin,
                &json!({
                    "ok": true,
                    "auto_capture": auto_capture,
                    "refresh_seq": refresh_seq,
                    "refresh_limit": refresh_limit,
                }),
            )?;
        }
        ("POST", "/api/client-status") => {
            #[derive(Deserialize)]
            struct StatusReq {
                status: String,
                message: String,
            }
            let payload: StatusReq = match serde_json::from_slice(&req.body) {
                Ok(p) => p,
                Err(err) => {
                    write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        origin,
                        &json!({ "ok": false, "error": format!("invalid status json: {err}") }),
                    )?;
                    return Ok(());
                }
            };
            let active = payload.status == "working";
            let message = if payload.status == "error" && !payload.message.starts_with("Error:") {
                format!("Error: {}", payload.message)
            } else {
                payload.message
            };
            state.set_client_report(active, message);
            wake();
            write_json(&mut stream, 200, "OK", origin, &json!({ "ok": true }))?;
        }
        ("POST", "/api/diff") => {
            #[derive(Deserialize)]
            struct DiffItem {
                id: String,
                update_time: Option<f64>,
            }
            #[derive(Deserialize)]
            struct DiffReq {
                items: Vec<DiffItem>,
            }
            let diff: DiffReq = match serde_json::from_slice(&req.body) {
                Ok(d) => d,
                Err(err) => {
                    write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        origin,
                        &json!({ "ok": false, "error": format!("invalid diff json: {err}") }),
                    )?;
                    return Ok(());
                }
            };
            let ids: Vec<String> = diff.items.iter().map(|it| it.id.clone()).collect();
            let known = match sqlite::open(db_path).and_then(|c| sqlite::conversation_update_times(&c, &ids)) {
                Ok(map) => map,
                Err(err) => {
                    write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        origin,
                        &json!({ "ok": false, "error": format!("database error: {err}") }),
                    )?;
                    return Ok(());
                }
            };
            let mut needed = Vec::new();
            for item in &diff.items {
                if item.id.trim().is_empty() {
                    continue;
                }
                match known.get(&item.id) {
                    None => needed.push(item.id.clone()),
                    Some(&stored_ts) => {
                        if let Some(remote_ts) = item.update_time
                            && remote_ts.is_finite()
                            && remote_ts > stored_ts + 1.0
                        {
                            needed.push(item.id.clone());
                        }
                    }
                }
            }
            write_json(
                &mut stream,
                200,
                "OK",
                origin,
                &json!({
                    "ok": true,
                    "total": diff.items.len(),
                    "known": known.len(),
                    "needed": needed,
                }),
            )?;
        }
        ("POST", "/api/sync") => {
            let (parsed, missing_id) = match parser::parse_conversations_slice(&req.body) {
                Ok(res) => res,
                Err(err) => {
                    write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        origin,
                        &json!({ "ok": false, "error": format!("invalid conversation json: {err}") }),
                    )?;
                    return Ok(());
                }
            };
            let mut nonempty = Vec::with_capacity(parsed.len());
            let mut empty = 0usize;
            for conv in parsed {
                if conv.messages.is_empty() {
                    empty += 1;
                } else {
                    nonempty.push(conv);
                }
            }
            let accepted = nonempty.len();
            if !nonempty.is_empty() {
                if tx.send(nonempty).is_err() {
                    write_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        origin,
                        &json!({ "ok": false, "error": "app is shutting down" }),
                    )?;
                    return Ok(());
                }
                wake();
            }
            write_json(
                &mut stream,
                202,
                "Accepted",
                origin,
                &json!({
                    "ok": true,
                    "accepted": accepted,
                    "empty": empty,
                    "missing_id": missing_id,
                }),
            )?;
        }
        _ => {
            write_json(&mut stream, 404, "Not Found", origin, &json!({ "ok": false, "error": "not found" }))?;
        }
    }
    Ok(())
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            out.insert(k.to_owned(), v.to_owned());
        }
    }
    out
}

enum ReadError {
    BadRequest(&'static str),
    TooLarge,
    Io,
}

fn read_request(stream: &mut TcpStream) -> std::result::Result<Option<HttpRequest>, ReadError> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line).map_err(|_| ReadError::Io)?;
    if n == 0 {
        return Ok(None);
    }
    let mut header_bytes = n;
    let parts: Vec<&str> = request_line.trim_end_matches(['\r', '\n']).split_whitespace().collect();
    if parts.len() < 2 {
        return Err(ReadError::BadRequest("malformed request line"));
    }
    let method = parts[0].to_ascii_uppercase();
    let path = parts[1].to_owned();

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).map_err(|_| ReadError::Io)?;
        if read == 0 {
            break;
        }
        header_bytes += read;
        if header_bytes > MAX_HEADER_BYTES {
            return Err(ReadError::TooLarge);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let body = if is_chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len_str) = headers.get("content-length") {
        let len: usize = len_str.parse().map_err(|_| ReadError::BadRequest("invalid content-length"))?;
        if len > MAX_BODY_BYTES {
            return Err(ReadError::TooLarge);
        }
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).map_err(|_| ReadError::Io)?;
        buf
    } else {
        Vec::new()
    };

    Ok(Some(HttpRequest { method, path, headers, body }))
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> std::result::Result<Vec<u8>, ReadError> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line).map_err(|_| ReadError::Io)? == 0 {
            return Err(ReadError::BadRequest("truncated chunked body"));
        }
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex, 16).map_err(|_| ReadError::BadRequest("invalid chunk size"))?;
        if chunk_len == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        if out.len().saturating_add(chunk_len) > MAX_BODY_BYTES {
            return Err(ReadError::TooLarge);
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| ReadError::Io)?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|_| ReadError::Io)?;
    }
    Ok(out)
}

fn is_allowed_origin(origin: &str) -> bool {
    origin.starts_with("moz-extension://") || origin.starts_with("chrome-extension://")
}

fn extract_token(headers: &HashMap<String, String>) -> Option<&str> {
    if let Some(auth) = headers.get("authorization")
        && let Some(rest) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer "))
    {
        return Some(rest.trim());
    }
    headers.get("x-chatbrain-token").map(|s| s.trim())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() || a.is_empty() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn write_cors_headers(out: &mut String, origin: Option<&str>) {
    if let Some(orig) = origin
        && is_allowed_origin(orig)
    {
        out.push_str(&format!("Access-Control-Allow-Origin: {orig}\r\nVary: Origin\r\n"));
        out.push_str("Access-Control-Allow-Private-Network: true\r\n");
    }
}

fn write_preflight(stream: &mut TcpStream, origin: Option<&str>) -> Result<()> {
    let mut head = String::from("HTTP/1.1 204 No Content\r\n");
    write_cors_headers(&mut head, origin);
    head.push_str(
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-ChatBrain-Token\r\n\
         Access-Control-Max-Age: 600\r\n\
         Content-Length: 0\r\n\
         Connection: close\r\n\r\n",
    );
    stream.write_all(head.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn write_json(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    origin: Option<&str>,
    body: &serde_json::Value,
) -> Result<()> {
    let payload = serde_json::to_vec(body)?;
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n",
        payload.len()
    );
    write_cors_headers(&mut head, origin);
    head.push_str("Connection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::importer::parser::Message;
    use std::time::UNIX_EPOCH;

    fn send_http(port: u16, raw: &str) -> (u16, String, String) {
        let mut stream = TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
        stream.write_all(raw.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let (head, body) = resp.split_once("\r\n\r\n").unwrap();
        let status: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, head.to_owned(), body.to_owned())
    }

    #[test]
    fn sync_server_auth_origin_diff_wait_and_ingest() {
        let stamp = std::time::SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("chat_brain_sync_test_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("test.db");

        {
            let conn = sqlite::open(&db_path).unwrap();
            let existing = Conversation {
                id: "known-1".into(),
                title: "Existing".into(),
                create_time: 1000.0,
                update_time: 2000.0,
                messages: vec![Message { role: "user".into(), create_time: Some(1000.0), text: "hi".into() }],
            };
            sqlite::upsert_conversation(&conn, &existing, b"h1").unwrap();
        }

        let token = "abcdef0123456789abcdef0123456789";
        let state = Arc::new(SyncState::new(token.into(), 1, true));
        let (tx, rx) = mpsc::channel();
        let woke = Arc::new(AtomicBool::new(false));
        let woke_bg = woke.clone();
        let mut server = SyncServer::start(
            0,
            db_path.clone(),
            state.clone(),
            tx,
            Arc::new(move || woke_bg.store(true, Ordering::Release)),
        )
        .unwrap();
        let port = server.port();

        // 1. Missing token -> 401
        let (st, _, _) = send_http(port, "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert_eq!(st, 401);

        // 2. Evil website origin -> 403
        let (st, _, _) = send_http(
            port,
            &format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nAuthorization: Bearer {token}\r\n\r\n"),
        );
        assert_eq!(st, 403);

        // 3. Firefox extension preflight -> 204 + CORS
        let (st, head, _) = send_http(
            port,
            "OPTIONS /api/sync HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: moz-extension://1234-abcd\r\n\r\n",
        );
        assert_eq!(st, 204);
        assert!(head.contains("Access-Control-Allow-Origin: moz-extension://1234-abcd"));
        assert!(head.contains("Access-Control-Allow-Private-Network: true"));

        // 4. Authenticated health -> 200 with auto_capture + refresh_seq
        let (st, _, body) = send_http(
            port,
            &format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: moz-extension://1234-abcd\r\nAuthorization: Bearer {token}\r\n\r\n"),
        );
        assert_eq!(st, 200);
        let health: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(health["ok"], true);
        assert_eq!(health["conversations"], 1);
        assert_eq!(health["auto_capture"], true);
        assert_eq!(health["refresh_seq"], 0);

        // 5. Long-poll /api/wait wakes up immediately when app clicks Refresh
        let token_bg = token.to_owned();
        let waiter = thread::spawn(move || {
            send_http(
                port,
                &format!("GET /api/wait?seq=0&auto=1&timeout=5 HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token_bg}\r\n\r\n"),
            )
        });
        thread::sleep(Duration::from_millis(60));
        let seq = state.request_refresh(30);
        assert_eq!(seq, 1);
        let (st, _, body) = waiter.join().unwrap();
        assert_eq!(st, 200);
        let wait_res: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(wait_res["refresh_seq"], 1);
        assert_eq!(wait_res["refresh_limit"], 30);

        // 6. Diff checks known vs newer vs missing
        let diff_body = serde_json::to_string(&json!({
            "items": [
                {"id": "known-1", "update_time": 2000.0},
                {"id": "known-1", "update_time": 2050.0},
                {"id": "brand-new", "update_time": 3000.0}
            ]
        }))
        .unwrap();
        let (st, _, body) = send_http(
            port,
            &format!(
                "POST /api/diff HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Length: {}\r\n\r\n{diff_body}",
                diff_body.len()
            ),
        );
        assert_eq!(st, 200);
        let diff_res: serde_json::Value = serde_json::from_str(&body).unwrap();
        let needed: Vec<&str> = diff_res["needed"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(needed, vec!["known-1", "brand-new"]);

        // 7. Sync conversation -> 202 and arrives on channel + wakes app
        let sync_body = serde_json::to_string(&json!({
            "conversation_id": "brand-new",
            "title": "From Firefox Nightly",
            "create_time": 3000.0,
            "update_time": 3010.0,
            "current_node": "m1",
            "mapping": {
                "m1": {
                    "parent": null,
                    "message": {
                        "author": {"role": "user"},
                        "create_time": 3000.0,
                        "content": {"content_type": "text", "parts": ["hello from extension"]},
                        "recipient": "all"
                    }
                }
            }
        }))
        .unwrap();
        let (st, _, body) = send_http(
            port,
            &format!(
                "POST /api/sync HTTP/1.1\r\nHost: 127.0.0.1\r\nX-ChatBrain-Token: {token}\r\nContent-Length: {}\r\n\r\n{sync_body}",
                sync_body.len()
            ),
        );
        assert_eq!(st, 202);
        let sync_res: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(sync_res["accepted"], 1);
        assert!(woke.load(Ordering::Acquire));

        let received = rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0].id, "brand-new");
        assert_eq!(received[0].title, "From Firefox Nightly");

        server.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
