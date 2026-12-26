mod threads;
mod tools;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;
use tokio::fs::{self, OpenOptions};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex as AsyncMutex;
use tools::ResearchBlock;

const REMOTE_MANIFEST_URL: Option<&str> = None;
const PREFERRED_PORT: u16 = 38080;
const IDLE_UNLOAD_SECS: u64 = 180;
const CHUNK_TIMEOUT_SECS: u64 = 30;
const MAX_TOOL_ROUNDS: usize = 4;
const MIN_CONTEXT_WINDOW: u32 = 16384;
const MAX_HISTORY_MESSAGES: usize = 20;

const DEFAULT_MANIFEST_JSON: &str = r#"{
  "version": "2026.12",
  "profiles": {
    "default": {
      "model_id": "gemma-4-e2b-it-q4_0",
      "display_name": "Personal Assistant",
      "context_cap": 16384,
      "files": [
        {
          "name": "gemma-4-E2B-it-Q4_0.gguf",
          "url": "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf",
          "sha256": "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52",
          "bytes": 2840000000
        }
      ]
    }
  }
}"#;

#[derive(Deserialize, Serialize, Clone)]
pub struct ModelFile {
    pub name: String,
    pub url: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct ModelProfile {
    pub model_id: String,
    pub display_name: String,
    pub context_cap: u32,
    pub files: Vec<ModelFile>,
}

#[derive(Deserialize, Serialize)]
struct Manifest {
    profiles: HashMap<String, ModelProfile>,
}

#[derive(Serialize, Clone)]
pub struct AppBootstrap {
    pub model_ready: bool,
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    pub server_status: String,
    pub last_error: Option<String>,
}

#[derive(Serialize, Clone)]
pub struct DownloadProgressPayload {
    pub downloaded: u64,
    pub total: u64,
    pub speed_bps: u64,
    pub status: String,
    pub message: Option<String>,
}

#[derive(Serialize, Clone)]
pub struct SidecarStatusPayload {
    pub status: String,
    pub message: Option<String>,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Serialize, Clone)]
pub struct ChatStreamPayload {
    pub request_id: String,
    pub delta: String,
    pub done: bool,
    pub error: Option<String>,
}

#[derive(Serialize, Clone)]
pub struct ToolActivityPayload {
    pub request_id: String,
    pub step_id: String,
    pub label: String,
    pub status: String,
}

#[derive(Default)]
struct ToolCallAccum {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
pub struct SessionMemory {
    pub active_topic: Option<String>,
    pub research_blocks: VecDeque<ResearchBlock>,
}

impl SessionMemory {
    fn clear(&mut self) {
        self.active_topic = None;
        self.research_blocks.clear();
    }

    fn record_research(&mut self, topic: String, query: String, summary: String) {
        // Replace existing entry with the same query, or keep the 3 most recent lookups
        self.research_blocks
            .retain(|b| !b.query.eq_ignore_ascii_case(&query));
        if self.research_blocks.len() >= 3 {
            self.research_blocks.pop_front();
        }
        self.research_blocks.push_back(ResearchBlock {
            topic,
            query,
            summary,
        });
    }
}

#[derive(Default)]
struct ContentSanitizer {
    buf: String,
}

impl ContentSanitizer {
    fn push(&mut self, chunk: &str) -> String {
        self.buf.push_str(chunk);
        let mut out = String::new();

        loop {
            if self.buf.is_empty() {
                break;
            }
            if self.buf.contains("<|\"|>") {
                self.buf = self.buf.replace("<|\"|>", "");
                if self.buf.is_empty() {
                    break;
                }
            }

            if let Some(idx) = self.buf.find("<|channel>") {
                out.push_str(&self.buf[..idx]);
                self.buf.drain(..idx);
                if let Some(end_idx) = self.buf.find("<channel|>") {
                    self.buf.drain(..end_idx + "<channel|>".len());
                    continue;
                } else {
                    break;
                }
            }

            if let Some(idx) = self.buf.find("<|tool_call>") {
                out.push_str(&self.buf[..idx]);
                self.buf.drain(..idx);
                if let Some(end_idx) = self.buf.find("<tool_call|>") {
                    self.buf.drain(..end_idx + "<tool_call|>".len());
                    continue;
                } else {
                    break;
                }
            }

            let hold_from = self.buf.rfind('<').and_then(|pos| {
                let tail = &self.buf[pos..];
                if tail.len() <= 12
                    && ("<|channel>".starts_with(tail)
                        || "<|tool_call>".starts_with(tail)
                        || "<|\"|>".starts_with(tail))
                {
                    Some(pos)
                } else {
                    None
                }
            });

            if let Some(pos) = hold_from {
                out.push_str(&self.buf[..pos]);
                self.buf.drain(..pos);
                break;
            } else {
                out.push_str(&self.buf);
                self.buf.clear();
                break;
            }
        }
        out
    }

    fn flush(&mut self) -> String {
        if self.buf.starts_with("<|channel>") || self.buf.starts_with("<|tool_call>") {
            self.buf.clear();
            return String::new();
        }
        let cleaned = self.buf.replace("<|\"|>", "");
        self.buf.clear();
        cleaned
    }
}

pub struct ProcessSlot {
    pub child: Option<CommandChild>,
    pub port: Option<u16>,
    pub ready: bool,
    pub last_active: Instant,
    pub recent_logs: VecDeque<String>,
    pub last_error: Option<String>,
}

pub struct AppState {
    pub process: Arc<StdMutex<ProcessSlot>>,
    pub session_memories: Arc<StdMutex<HashMap<String, SessionMemory>>>,
    pub start_lock: Arc<AsyncMutex<()>>,
    pub is_downloading: Arc<AtomicBool>,
    pub download_cancel: Arc<AtomicBool>,
    pub chat_cancel: Arc<AtomicBool>,
    pub active_streams: Arc<AtomicUsize>,
    pub shutting_down: Arc<AtomicBool>,
    pub http: reqwest::Client,
}

struct DownloadFlagGuard(Arc<AtomicBool>);
impl Drop for DownloadFlagGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

struct StreamCountGuard {
    counter: Arc<AtomicUsize>,
    process: Arc<StdMutex<ProcessSlot>>,
}
impl Drop for StreamCountGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
        if let Ok(mut slot) = self.process.lock() {
            slot.last_active = Instant::now();
        }
    }
}

fn current_profile_key() -> &'static str {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "macos-arm64"
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        "windows-x64"
    }
    #[cfg(not(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "windows", target_arch = "x86_64")
    )))]
    {
        "default"
    }
}

fn models_base_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Could not resolve app storage folder: {e}"))?;
    Ok(base.join("models"))
}

fn select_profile_from_manifest(manifest: &Manifest) -> Result<ModelProfile, String> {
    let key = current_profile_key();
    manifest
        .profiles
        .get(key)
        .or_else(|| manifest.profiles.get("default"))
        .cloned()
        .ok_or_else(|| format!("No assistant profile configured for {key}"))
}

async fn resolve_profile(app: &AppHandle, http: &reqwest::Client) -> Result<ModelProfile, String> {
    let base_dir = models_base_dir(app)?;
    let _ = fs::create_dir_all(&base_dir).await;
    let cached_manifest_path = base_dir.join("cached_manifest.json");

    if let Some(url) = REMOTE_MANIFEST_URL {
        if let Ok(resp) = http.get(url).timeout(Duration::from_secs(5)).send().await {
            if let Ok(ok_resp) = resp.error_for_status() {
                if let Ok(text) = ok_resp.text().await {
                    if let Ok(manifest) = serde_json::from_str::<Manifest>(&text) {
                        let _ = fs::write(&cached_manifest_path, &text).await;
                        return select_profile_from_manifest(&manifest);
                    }
                }
            }
        }
    }

    if let Ok(cached_text) = fs::read_to_string(&cached_manifest_path).await {
        if let Ok(manifest) = serde_json::from_str::<Manifest>(&cached_text) {
            return select_profile_from_manifest(&manifest);
        }
    }

    let fallback: Manifest = serde_json::from_str(DEFAULT_MANIFEST_JSON)
        .map_err(|e| format!("Invalid configuration JSON: {e}"))?;
    select_profile_from_manifest(&fallback)
}

/// Ensures clean alternating `user` -> `assistant` -> `user` turns for Gemma's Jinja template
/// and trims very long threads on a clean `user` boundary.
fn normalize_chat_history(raw: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut cleaned: Vec<ChatMessage> = Vec::with_capacity(raw.len());

    for msg in raw {
        let text = msg.content.trim();
        if text.is_empty() {
            continue;
        }
        let role = if msg.role == "assistant" {
            "assistant"
        } else {
            "user"
        };

        if cleaned.is_empty() && role != "user" {
            continue;
        }

        if let Some(prev) = cleaned.last_mut() {
            if prev.role == role {
                prev.content.push_str("\n\n");
                prev.content.push_str(text);
                continue;
            }
        }

        cleaned.push(ChatMessage {
            role: role.to_string(),
            content: text.to_string(),
        });
    }

    if cleaned.len() > MAX_HISTORY_MESSAGES {
        let mut start = cleaned.len() - MAX_HISTORY_MESSAGES;
        while start < cleaned.len() && cleaned[start].role != "user" {
            start += 1;
        }
        cleaned.drain(..start);
    }

    cleaned
}

async fn sha256_file_streaming(
    path: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<String, String> {
    let mut file = fs::File::open(path)
        .await
        .map_err(|e| format!("Unable to open downloaded file for verification: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];

    loop {
        if let Some(flag) = cancel {
            if flag.load(Ordering::SeqCst) {
                return Err("Setup paused.".into());
            }
        }
        let n = file
            .read(&mut buf)
            .await
            .map_err(|e| format!("Disk read error during file check: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

async fn is_file_verified(dir: &Path, mf: &ModelFile) -> bool {
    let file_path = dir.join(&mf.name);
    let stamp_path = dir.join(format!("{}.verified", mf.name));
    let Ok(meta) = fs::metadata(&file_path).await else {
        return false;
    };
    let expected_stamp = format!("{}:{}", mf.sha256.to_lowercase(), meta.len());

    if let Ok(saved_stamp) = fs::read_to_string(&stamp_path).await {
        if saved_stamp.trim() == expected_stamp {
            return true;
        }
    }

    if let Ok(actual_hash) = sha256_file_streaming(&file_path, None).await {
        if actual_hash == mf.sha256.to_lowercase() {
            let _ = fs::write(&stamp_path, expected_stamp).await;
            return true;
        }
    }
    false
}

async fn is_profile_ready(app: &AppHandle, profile: &ModelProfile) -> Result<bool, String> {
    let dir = models_base_dir(app)?.join(&profile.model_id);
    for mf in &profile.files {
        if !is_file_verified(&dir, mf).await {
            return Ok(false);
        }
    }
    Ok(true)
}

fn primary_weight_path(dir: &Path, profile: &ModelProfile) -> PathBuf {
    profile
        .files
        .iter()
        .find(|f| f.name.ends_with(".gguf") || f.name.ends_with(".safetensors"))
        .map(|f| dir.join(&f.name))
        .unwrap_or_else(|| dir.join(&profile.files[0].name))
}

fn pick_available_port(preferred: u16) -> Result<u16, String> {
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", preferred)) {
        drop(listener);
        return Ok(preferred);
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("Failed to allocate a local background port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to inspect local socket address: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

fn emit_sidecar_status(app: &AppHandle, status: &str, message: Option<String>) {
    let _ = app.emit(
        "sidecar-status",
        SidecarStatusPayload {
            status: status.to_string(),
            message,
        },
    );
}

async fn start_sidecar_and_wait(
    app: &AppHandle,
    state: &AppState,
    profile: &ModelProfile,
) -> Result<u16, String> {
    let _guard = state.start_lock.lock().await;

    {
        let mut slot = state.process.lock().map_err(|_| "Internal state lock error")?;
        slot.last_active = Instant::now();
        if slot.child.is_some() && slot.ready {
            if let Some(p) = slot.port {
                return Ok(p);
            }
        }
        if let Some(stale) = slot.child.take() {
            let _ = stale.kill();
        }
        slot.ready = false;
        slot.last_error = None;
        slot.recent_logs.clear();
    }

    let dir = models_base_dir(app)?.join(&profile.model_id);
    if !is_profile_ready(app, profile).await? {
        return Err("Assistant setup is incomplete. Please finish downloading first.".into());
    }

    let weight_path = primary_weight_path(&dir, profile);
    let port = pick_available_port(PREFERRED_PORT)?;
    emit_sidecar_status(app, "starting", None);

    let model_arg = weight_path.to_string_lossy().to_string();
    let effective_ctx = profile.context_cap.max(MIN_CONTEXT_WINDOW);
    let ctx_arg = effective_ctx.to_string();
    let port_arg = port.to_string();

    // `-np 1` dedicates the full 16,384-token context window to this single desktop user
    let sidecar_cmd = app
        .shell()
        .sidecar("llama-server")
        .map_err(|e| {
            format!(
                "Assistant engine binary missing ({e}). Check that llama-server is placed in src-tauri/binaries/."
            )
        })?
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port_arg,
            "-m",
            &model_arg,
            "-c",
            &ctx_arg,
            "-np",
            "1",
            "-ngl",
            "99",
            "--jinja",
        ]);

    let (mut rx, child) = sidecar_cmd
        .spawn()
        .map_err(|e| format!("Could not start local assistant engine: {e}"))?;

    {
        let mut slot = state.process.lock().map_err(|_| "Internal state lock error")?;
        slot.child = Some(child);
        slot.port = Some(port);
        slot.ready = false;
        slot.last_active = Instant::now();
    }

    let proc_for_rx = state.process.clone();
    let shutting_down_for_rx = state.shutting_down.clone();
    let app_for_rx = app.clone();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                CommandEvent::Stdout(bytes) | CommandEvent::Stderr(bytes) => {
                    let line = String::from_utf8_lossy(&bytes).trim().to_string();
                    if !line.is_empty() {
                        if let Ok(mut slot) = proc_for_rx.lock() {
                            if slot.recent_logs.len() >= 30 {
                                slot.recent_logs.pop_front();
                            }
                            slot.recent_logs.push_back(line);
                        }
                    }
                }
                CommandEvent::Terminated(payload) => {
                    let was_ready = if let Ok(mut slot) = proc_for_rx.lock() {
                        let prev_ready = slot.ready;
                        slot.child = None;
                        slot.ready = false;
                        if !shutting_down_for_rx.load(Ordering::SeqCst) && !prev_ready {
                            let tail: Vec<String> =
                                slot.recent_logs.iter().rev().take(5).cloned().collect();
                            let detail = if tail.is_empty() {
                                format!("Engine exited early (code {:?})", payload.code)
                            } else {
                                tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
                            };
                            slot.last_error = Some(detail);
                        }
                        prev_ready
                    } else {
                        false
                    };

                    if !shutting_down_for_rx.load(Ordering::SeqCst) && was_ready {
                        emit_sidecar_status(&app_for_rx, "sleeping", None);
                    }
                    break;
                }
                _ => {}
            }
        }
    });

    let health_url = format!("http://127.0.0.1:{port}/health");
    for _ in 0..180 {
        {
            let slot = state.process.lock().map_err(|_| "Internal state lock error")?;
            if slot.child.is_none() {
                let err_msg = slot
                    .last_error
                    .clone()
                    .unwrap_or_else(|| "Assistant engine stopped unexpectedly during startup.".into());
                emit_sidecar_status(app, "error", Some(err_msg.clone()));
                return Err(err_msg);
            }
        }

        if let Ok(resp) = state
            .http
            .get(&health_url)
            .timeout(Duration::from_millis(1500))
            .send()
            .await
        {
            if resp.status().is_success() {
                {
                    let mut slot = state.process.lock().map_err(|_| "Internal state lock error")?;
                    slot.ready = true;
                    slot.last_active = Instant::now();
                }
                emit_sidecar_status(app, "ready", None);
                return Ok(port);
            }
        }
        tokio::time::sleep(Duration::from_millis(350)).await;
    }

    {
        if let Ok(mut slot) = state.process.lock() {
            if let Some(child) = slot.child.take() {
                let _ = child.kill();
            }
            slot.ready = false;
        }
    }
    let msg = "The assistant took too long to warm up. Please try reconnecting.".to_string();
    emit_sidecar_status(app, "error", Some(msg.clone()));
    Err(msg)
}

#[tauri::command]
async fn get_initial_state(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<AppBootstrap, String> {
    let profile = resolve_profile(&app, &state.http).await?;
    let dir = models_base_dir(&app)?.join(&profile.model_id);
    let ready = is_profile_ready(&app, &profile).await?;

    let mut total_bytes = 0u64;
    let mut downloaded_bytes = 0u64;
    for mf in &profile.files {
        total_bytes += mf.bytes;
        let final_p = dir.join(&mf.name);
        let part_p = dir.join(format!("{}.part", mf.name));
        if let Ok(m) = fs::metadata(&final_p).await {
            downloaded_bytes += m.len();
        } else if let Ok(m) = fs::metadata(&part_p).await {
            downloaded_bytes += m.len();
        }
    }

    let (server_status, last_error) = {
        let slot = state.process.lock().map_err(|_| "Internal state lock error")?;
        let status = if slot.child.is_some() && slot.ready {
            "ready"
        } else if slot.child.is_some() {
            "starting"
        } else if ready {
            "sleeping"
        } else {
            "stopped"
        };
        (status.to_string(), slot.last_error.clone())
    };

    Ok(AppBootstrap {
        model_ready: ready,
        total_bytes,
        downloaded_bytes,
        server_status,
        last_error,
    })
}

#[tauri::command]
async fn cancel_download(state: State<'_, AppState>) -> Result<(), String> {
    state.download_cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
async fn download_model(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    if state
        .is_downloading
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("Setup download is already running.".into());
    }
    let _dl_guard = DownloadFlagGuard(state.is_downloading.clone());
    state.download_cancel.store(false, Ordering::SeqCst);

    let profile = resolve_profile(&app, &state.http).await?;
    let dir = models_base_dir(&app)?.join(&profile.model_id);
    fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("Could not create storage directory: {e}"))?;

    for mf in &profile.files {
        if is_file_verified(&dir, mf).await {
            continue;
        }

        let final_path = dir.join(&mf.name);
        let part_path = dir.join(format!("{}.part", mf.name));
        let stamp_path = dir.join(format!("{}.verified", mf.name));

        let mut existing_len = fs::metadata(&part_path).await.map(|m| m.len()).unwrap_or(0);

        let mut req = state.http.get(&mf.url);
        if existing_len > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={existing_len}-"));
        }

        let mut resp = req
            .send()
            .await
            .map_err(|e| format!("Network connection error: {e}"))?;

        if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            if let Ok(hash) = sha256_file_streaming(&part_path, Some(&state.download_cancel)).await {
                if hash == mf.sha256.to_lowercase() {
                    fs::rename(&part_path, &final_path)
                        .await
                        .map_err(|e| format!("Could not finalize assistant files: {e}"))?;
                    let len = fs::metadata(&final_path).await.map(|m| m.len()).unwrap_or(0);
                    let _ =
                        fs::write(&stamp_path, format!("{}:{len}", mf.sha256.to_lowercase())).await;
                    continue;
                }
            }
            let _ = fs::remove_file(&part_path).await;
            existing_len = 0;
            resp = state
                .http
                .get(&mf.url)
                .send()
                .await
                .map_err(|e| format!("Network error while retrying download: {e}"))?;
        }

        if !resp.status().is_success() {
            let err = format!("Download server returned HTTP {}", resp.status());
            let _ = app.emit(
                "model-download-progress",
                DownloadProgressPayload {
                    downloaded: existing_len,
                    total: mf.bytes,
                    speed_bps: 0,
                    status: "error".into(),
                    message: Some(err.clone()),
                },
            );
            return Err(err);
        }

        let is_partial = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
        let (mut downloaded, total, mut file) = if is_partial {
            let total = resp
                .content_length()
                .map(|rem| existing_len + rem)
                .unwrap_or(mf.bytes);
            let f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part_path)
                .await
                .map_err(|e| format!("Cannot resume partial download file: {e}"))?;
            (existing_len, total, f)
        } else {
            let total = resp.content_length().unwrap_or(mf.bytes);
            let f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part_path)
                .await
                .map_err(|e| format!("Cannot write download file to disk: {e}"))?;
            (0u64, total, f)
        };

        let mut stream = resp.bytes_stream();
        let mut last_emit = Instant::now();
        let mut bytes_since_emit = 0u64;

        loop {
            if state.download_cancel.load(Ordering::SeqCst) {
                let _ = file.flush().await;
                let _ = app.emit(
                    "model-download-progress",
                    DownloadProgressPayload {
                        downloaded,
                        total,
                        speed_bps: 0,
                        status: "paused".into(),
                        message: None,
                    },
                );
                return Err("Download paused.".into());
            }

            let next_chunk = tokio::time::timeout(
                Duration::from_secs(CHUNK_TIMEOUT_SECS),
                stream.next(),
            )
            .await
            .map_err(|_| {
                "Connection stalled. Progress is saved — check your Wi-Fi and click Continue."
                    .to_string()
            })?;

            let Some(chunk_res) = next_chunk else {
                break;
            };

            let chunk = chunk_res.map_err(|e| {
                format!("Download interrupted ({e}). Progress is saved — click Continue.")
            })?;

            file.write_all(&chunk)
                .await
                .map_err(|e| format!("Disk write error (check available storage space): {e}"))?;

            let len = chunk.len() as u64;
            downloaded += len;
            bytes_since_emit += len;

            let elapsed = last_emit.elapsed();
            if elapsed >= Duration::from_millis(150) {
                let speed_bps = ((bytes_since_emit as f64) / elapsed.as_secs_f64()) as u64;
                let _ = app.emit(
                    "model-download-progress",
                    DownloadProgressPayload {
                        downloaded,
                        total,
                        speed_bps,
                        status: "downloading".into(),
                        message: None,
                    },
                );
                last_emit = Instant::now();
                bytes_since_emit = 0;
            }
        }

        file.flush()
            .await
            .map_err(|e| format!("Failed saving downloaded file: {e}"))?;
        drop(file);

        let _ = app.emit(
            "model-download-progress",
            DownloadProgressPayload {
                downloaded,
                total: downloaded.max(total),
                speed_bps: 0,
                status: "verifying".into(),
                message: None,
            },
        );

        let actual_hash = sha256_file_streaming(&part_path, Some(&state.download_cancel)).await?;
        if actual_hash != mf.sha256.to_lowercase() {
            let _ = fs::remove_file(&part_path).await;
            let err =
                "Downloaded file was incomplete or corrupted and has been reset. Please try again."
                    .to_string();
            let _ = app.emit(
                "model-download-progress",
                DownloadProgressPayload {
                    downloaded: 0,
                    total,
                    speed_bps: 0,
                    status: "error".into(),
                    message: Some(err.clone()),
                },
            );
            return Err(err);
        }

        fs::rename(&part_path, &final_path)
            .await
            .map_err(|e| format!("Could not finalize assistant installation: {e}"))?;
        let final_len = fs::metadata(&final_path)
            .await
            .map(|m| m.len())
            .unwrap_or(downloaded);
        let _ = fs::write(
            &stamp_path,
            format!("{}:{final_len}", mf.sha256.to_lowercase()),
        )
        .await;
    }

    let _ = app.emit(
        "model-download-progress",
        DownloadProgressPayload {
            downloaded: 1,
            total: 1,
            speed_bps: 0,
            status: "ready".into(),
            message: None,
        },
    );

    start_sidecar_and_wait(&app, &state, &profile).await?;
    Ok(())
}

#[tauri::command]
async fn ensure_sidecar_running(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let profile = resolve_profile(&app, &state.http).await?;
    start_sidecar_and_wait(&app, &state, &profile).await?;
    Ok(())
}

#[tauri::command]
async fn stop_chat_stream(state: State<'_, AppState>) -> Result<(), String> {
    state.chat_cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
async fn get_lists_and_notes(app: AppHandle) -> Result<tools::ListsAndNotesSnapshot, String> {
    tools::get_lists_and_notes_snapshot(&app).await
}

#[tauri::command]
async fn add_user_task(
    app: AppHandle,
    task: String,
    category: String,
) -> Result<tools::ListsAndNotesSnapshot, String> {
    tools::ui_add_task(&app, &task, &category).await
}

#[tauri::command]
async fn toggle_user_task(app: AppHandle, id: u64) -> Result<tools::ListsAndNotesSnapshot, String> {
    tools::ui_toggle_task(&app, id).await
}

#[tauri::command]
async fn delete_user_task(app: AppHandle, id: u64) -> Result<tools::ListsAndNotesSnapshot, String> {
    tools::ui_delete_task(&app, id).await
}

#[tauri::command]
async fn clear_completed_user_tasks(
    app: AppHandle,
) -> Result<tools::ListsAndNotesSnapshot, String> {
    tools::ui_clear_completed_tasks(&app).await
}

#[tauri::command]
async fn add_user_note(
    app: AppHandle,
    content: String,
) -> Result<tools::ListsAndNotesSnapshot, String> {
    tools::ui_add_note(&app, &content).await
}

#[tauri::command]
async fn delete_user_note(app: AppHandle, id: u64) -> Result<tools::ListsAndNotesSnapshot, String> {
    tools::ui_delete_note(&app, id).await
}

#[tauri::command]
async fn list_chat_threads(app: AppHandle) -> Result<Vec<threads::ChatThreadSummary>, String> {
    threads::list_threads(&app).await
}

#[tauri::command]
async fn load_chat_thread(
    app: AppHandle,
    thread_id: String,
) -> Result<threads::StoredChatThread, String> {
    threads::load_thread(&app, &thread_id).await
}

#[tauri::command]
async fn save_chat_thread(
    app: AppHandle,
    thread: threads::StoredChatThread,
) -> Result<threads::ChatThreadSummary, String> {
    threads::save_thread(&app, thread).await
}

#[tauri::command]
async fn rename_chat_thread(
    app: AppHandle,
    thread_id: String,
    title: String,
) -> Result<threads::ChatThreadSummary, String> {
    threads::rename_thread(&app, &thread_id, &title).await
}

#[tauri::command]
async fn delete_chat_thread(
    app: AppHandle,
    state: State<'_, AppState>,
    thread_id: String,
) -> Result<(), String> {
    if let Ok(mut map) = state.session_memories.lock() {
        map.remove(&thread_id);
    }
    threads::delete_thread(&app, &thread_id).await
}

#[tauri::command]
async fn clear_chat_memory(
    state: State<'_, AppState>,
    thread_id: Option<String>,
) -> Result<(), String> {
    if let Ok(mut map) = state.session_memories.lock() {
        if let Some(id) = thread_id {
            map.remove(&id);
        } else {
            map.clear();
        }
    }
    Ok(())
}

#[tauri::command]
async fn send_chat_stream(
    app: AppHandle,
    state: State<'_, AppState>,
    request_id: String,
    thread_id: String,
    messages: Vec<ChatMessage>,
    allow_online_tools: bool,
    response_style: Option<String>,
    language: Option<String>,
    user_name: Option<String>,
) -> Result<(), String> {
    state.chat_cancel.store(false, Ordering::SeqCst);
    let clean_history = normalize_chat_history(&messages);
    if clean_history.is_empty() {
        return Err("Message cannot be empty.".into());
    }

    if clean_history.len() == 1 {
        if let Ok(mut map) = state.session_memories.lock() {
            map.remove(&thread_id);
        }
    }

    let profile = resolve_profile(&app, &state.http).await?;
    let port = start_sidecar_and_wait(&app, &state, &profile).await?;

    state.active_streams.fetch_add(1, Ordering::SeqCst);
    let _stream_guard = StreamCountGuard {
        counter: state.active_streams.clone(),
        process: state.process.clone(),
    };

    // Infer active topic for THIS specific conversation thread
    let (active_topic, existing_research) = {
        let mut map = state
            .session_memories
            .lock()
            .map_err(|_| "Session memory lock error")?;
        let mem = map.entry(thread_id.clone()).or_default();
        let inferred = tools::infer_active_topic(&clean_history, mem.active_topic.as_deref());
        if inferred.is_some() {
            mem.active_topic = inferred;
        }
        let snapshot: Vec<ResearchBlock> = mem.research_blocks.iter().cloned().collect();
        (mem.active_topic.clone(), snapshot)
    };

    let has_prior_turns = clean_history.len() > 1;
    if allow_online_tools {
        if let Some(last_user) = clean_history.iter().rev().find(|m| m.role == "user") {
            if let Some(resolved_query) = tools::plan_proactive_web_query(
                &last_user.content,
                has_prior_turns,
                active_topic.as_deref(),
                &existing_research,
            ) {
                let step_id = "auto_web_prefetch".to_string();
                let args_val = serde_json::json!({ "query": resolved_query });

                let _ = app.emit(
                    "chat-tool-activity",
                    ToolActivityPayload {
                        request_id: request_id.clone(),
                        step_id: step_id.clone(),
                        label: tools::friendly_tool_label("web_search", &args_val, false),
                        status: "running".into(),
                    },
                );

                let live_summary = tools::run_web_search(&state.http, &resolved_query).await;

                let _ = app.emit(
                    "chat-tool-activity",
                    ToolActivityPayload {
                        request_id: request_id.clone(),
                        step_id,
                        label: tools::friendly_tool_label("web_search", &args_val, true),
                        status: "done".into(),
                    },
                );

                let topic_for_block = active_topic
                    .clone()
                    .unwrap_or_else(|| resolved_query.clone());
                if let Ok(mut map) = state.session_memories.lock() {
                    map.entry(thread_id.clone()).or_default().record_research(
                        topic_for_block,
                        resolved_query,
                        live_summary,
                    );
                }
            }
        }
    }

    let updated_research: Vec<ResearchBlock> = state
        .session_memories
        .lock()
        .ok()
        .and_then(|map| {
            map.get(&thread_id)
                .map(|m| m.research_blocks.iter().cloned().collect())
        })
        .unwrap_or_default();

    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let tool_defs = tools::tool_definitions(allow_online_tools);

    let mut api_messages: Vec<serde_json::Value> = Vec::with_capacity(clean_history.len() + 6);
    api_messages.push(serde_json::json!({
        "role": "system",
        "content": tools::build_system_prompt(
            allow_online_tools,
            active_topic.as_deref(),
            &updated_research,
            response_style.as_deref(),
            language.as_deref(),
            user_name.as_deref(),
        )
    }));

    for m in &clean_history {
        api_messages.push(serde_json::json!({
            "role": m.role,
            "content": m.content
        }));
    }

    for round in 0..=MAX_TOOL_ROUNDS {
        if state.chat_cancel.load(Ordering::SeqCst) {
            let _ = app.emit(
                "chat-stream",
                ChatStreamPayload {
                    request_id,
                    delta: String::new(),
                    done: true,
                    error: None,
                },
            );
            return Ok(());
        }

        let allow_tools_this_round = round < MAX_TOOL_ROUNDS;
        let body = if allow_tools_this_round {
            serde_json::json!({
                "messages": api_messages,
                "tools": tool_defs,
                "tool_choice": "auto",
                "stream": true,
                "temperature": 0.3,
                "top_p": 0.95
            })
        } else {
            serde_json::json!({
                "messages": api_messages,
                "stream": true,
                "temperature": 0.4,
                "top_p": 0.95
            })
        };

        let resp = state
            .http
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Lost connection to local assistant engine: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            return Err(format!("Assistant engine error ({status}): {err_body}"));
        }

        let mut stream = resp.bytes_stream();
        let mut pending: Vec<u8> = Vec::with_capacity(1024);
        let mut sanitizer = ContentSanitizer::default();
        let mut assistant_text = String::new();
        let mut tool_calls_map: BTreeMap<usize, ToolCallAccum> = BTreeMap::new();

        'sse: while let Some(chunk_res) = stream.next().await {
            if state.chat_cancel.load(Ordering::SeqCst) {
                let _ = app.emit(
                    "chat-stream",
                    ChatStreamPayload {
                        request_id,
                        delta: String::new(),
                        done: true,
                        error: None,
                    },
                );
                return Ok(());
            }

            let chunk = chunk_res.map_err(|e| format!("Response stream interrupted: {e}"))?;
            pending.extend_from_slice(&chunk);

            while let Some(nl_idx) = pending.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = pending.drain(..=nl_idx).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                let trimmed = line.trim();

                let Some(raw_data) = trimmed.strip_prefix("data:") else {
                    continue;
                };
                let data = raw_data.trim();
                if data == "[DONE]" {
                    break 'sse;
                }

                let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data) else {
                    continue;
                };
                let delta = &parsed["choices"][0]["delta"];

                if let Some(tc_arr) = delta["tool_calls"].as_array() {
                    for tc in tc_arr {
                        let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                        let entry = tool_calls_map.entry(idx).or_default();
                        if let Some(id_str) = tc["id"].as_str() {
                            if entry.id.is_empty() && !id_str.is_empty() {
                                entry.id = id_str.to_string();
                            }
                        }
                        if let Some(fn_name) = tc["function"]["name"].as_str() {
                            if entry.name.is_empty() && !fn_name.is_empty() {
                                entry.name = fn_name.to_string();
                            }
                        }
                        if let Some(fn_args) = tc["function"]["arguments"].as_str() {
                            entry.arguments.push_str(fn_args);
                        }
                    }
                }

                if let Some(content) = delta["content"].as_str() {
                    if !content.is_empty() {
                        if let Ok(mut slot) = state.process.lock() {
                            slot.last_active = Instant::now();
                        }
                        let clean_delta = sanitizer.push(content);
                        if !clean_delta.is_empty() {
                            assistant_text.push_str(&clean_delta);
                            let _ = app.emit(
                                "chat-stream",
                                ChatStreamPayload {
                                    request_id: request_id.clone(),
                                    delta: clean_delta,
                                    done: false,
                                    error: None,
                                },
                            );
                        }
                    }
                }
            }
        }

        let tail = sanitizer.flush();
        if !tail.is_empty() {
            assistant_text.push_str(&tail);
            let _ = app.emit(
                "chat-stream",
                ChatStreamPayload {
                    request_id: request_id.clone(),
                    delta: tail,
                    done: false,
                    error: None,
                },
            );
        }

        if tool_calls_map.is_empty() {
            let _ = app.emit(
                "chat-stream",
                ChatStreamPayload {
                    request_id,
                    delta: String::new(),
                    done: true,
                    error: None,
                },
            );
            return Ok(());
        }

        let mut assistant_tool_calls = Vec::with_capacity(tool_calls_map.len());
        let mut resolved_calls = Vec::with_capacity(tool_calls_map.len());

        for (idx, accum) in tool_calls_map {
            if accum.name.is_empty() {
                continue;
            }
            let unique_id = format!("call_r{round}_i{idx}");
            let cleaned_args_str = accum.arguments.replace("<|\"|>", "");
            let mut parsed_args: serde_json::Value = serde_json::from_str(&cleaned_args_str)
                .unwrap_or_else(|_| serde_json::json!({}));

            if matches!(accum.name.as_str(), "web_search" | "search_reference") {
                if let Some(q) = parsed_args["query"].as_str() {
                    parsed_args["query"] = serde_json::Value::String(
                        tools::contextualize_tool_query(q, active_topic.as_deref()),
                    );
                }
            } else if accum.name == "get_latest_news" {
                if let Some(t) = parsed_args["topic"].as_str() {
                    parsed_args["topic"] = serde_json::Value::String(
                        tools::contextualize_tool_query(t, active_topic.as_deref()),
                    );
                }
            }

            let normalized_args_str = parsed_args.to_string();
            assistant_tool_calls.push(serde_json::json!({
                "id": unique_id,
                "type": "function",
                "function": {
                    "name": accum.name,
                    "arguments": normalized_args_str
                }
            }));
            resolved_calls.push((unique_id, accum.name, parsed_args));
        }

        if resolved_calls.is_empty() {
            let _ = app.emit(
                "chat-stream",
                ChatStreamPayload {
                    request_id,
                    delta: String::new(),
                    done: true,
                    error: None,
                },
            );
            return Ok(());
        }

        api_messages.push(serde_json::json!({
            "role": "assistant",
            "content": assistant_text,
            "tool_calls": assistant_tool_calls
        }));

        for (call_id, fn_name, args_val) in resolved_calls {
            let _ = app.emit(
                "chat-tool-activity",
                ToolActivityPayload {
                    request_id: request_id.clone(),
                    step_id: call_id.clone(),
                    label: tools::friendly_tool_label(&fn_name, &args_val, false),
                    status: "running".into(),
                },
            );

            let tool_output = tools::execute_tool(
                &app,
                &state.http,
                &fn_name,
                &args_val,
                active_topic.as_deref(),
            )
            .await;

            if matches!(fn_name.as_str(), "web_search" | "search_reference" | "get_latest_news") {
                let q = args_val["query"]
                    .as_str()
                    .or_else(|| args_val["topic"].as_str())
                    .unwrap_or("")
                    .to_string();
                let topic_for_block = active_topic.clone().unwrap_or_else(|| q.clone());
                if !q.is_empty() {
                    if let Ok(mut map) = state.session_memories.lock() {
                        map.entry(thread_id.clone())
                            .or_default()
                            .record_research(topic_for_block, q, tool_output.clone());
                    }
                }
            }

            let _ = app.emit(
                "chat-tool-activity",
                ToolActivityPayload {
                    request_id: request_id.clone(),
                    step_id: call_id.clone(),
                    label: tools::friendly_tool_label(&fn_name, &args_val, true),
                    status: "done".into(),
                },
            );

            api_messages.push(serde_json::json!({
                "role": "tool",
                "tool_call_id": call_id,
                "name": fn_name,
                "content": tool_output
            }));
        }
    }

    let _ = app.emit(
        "chat-stream",
        ChatStreamPayload {
            request_id,
            delta: String::new(),
            done: true,
            error: None,
        },
    );
    Ok(())
}

pub fn kill_sidecar_sync(app: &AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        state.shutting_down.store(true, Ordering::SeqCst);
        state.download_cancel.store(true, Ordering::SeqCst);
        state.chat_cancel.store(true, Ordering::SeqCst);
        if let Ok(mut slot) = state.process.lock() {
            slot.ready = false;
            if let Some(child) = slot.child.take() {
                let _ = child.kill();
            }
        }
    }
}

pub fn build_app() -> tauri::App {
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .user_agent("PersonalAssistantDesktop/0.4.0")
        .build()
        .expect("Failed to construct HTTP client");

    let process = Arc::new(StdMutex::new(ProcessSlot {
        child: None,
        port: None,
        ready: false,
        last_active: Instant::now(),
        recent_logs: VecDeque::with_capacity(30),
        last_error: None,
    }));
    let session_memories = Arc::new(StdMutex::new(HashMap::new()));
    let active_streams = Arc::new(AtomicUsize::new(0));
    let shutting_down = Arc::new(AtomicBool::new(false));

    let idle_process = process.clone();
    let idle_streams = active_streams.clone();
    let idle_shutting_down = shutting_down.clone();

    let app_state = AppState {
        process,
        session_memories,
        start_lock: Arc::new(AsyncMutex::new(())),
        is_downloading: Arc::new(AtomicBool::new(false)),
        download_cancel: Arc::new(AtomicBool::new(false)),
        chat_cancel: Arc::new(AtomicBool::new(false)),
        active_streams,
        shutting_down,
        http,
    };

    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(app_state)
        .setup(move |app| {
            let boot_handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                let state = boot_handle.state::<AppState>();
                if let Ok(profile) = resolve_profile(&boot_handle, &state.http).await {
                    if let Ok(true) = is_profile_ready(&boot_handle, &profile).await {
                        let _ = start_sidecar_and_wait(&boot_handle, &state, &profile).await;
                    }
                }
            });

            let idle_handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_secs(20)).await;
                    if idle_shutting_down.load(Ordering::SeqCst) {
                        break;
                    }
                    if idle_streams.load(Ordering::SeqCst) > 0 {
                        continue;
                    }
                    let should_unload = {
                        if let Ok(mut slot) = idle_process.lock() {
                            if slot.child.is_some()
                                && slot.ready
                                && slot.last_active.elapsed()
                                    > Duration::from_secs(IDLE_UNLOAD_SECS)
                            {
                                slot.ready = false;
                                if let Some(child) = slot.child.take() {
                                    let _ = child.kill();
                                }
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    };
                    if should_unload {
                        emit_sidecar_status(&idle_handle, "sleeping", None);
                    }
                }
            });

            Ok(())
        })
      .invoke_handler(tauri::generate_handler![
                  get_initial_state,
                  download_model,
                  cancel_download,
                  ensure_sidecar_running,
                  send_chat_stream,
                  stop_chat_stream,
                  clear_chat_memory,
                  list_chat_threads,
                  load_chat_thread,
                  save_chat_thread,
                  rename_chat_thread,
                  delete_chat_thread,
                  get_lists_and_notes,
                  add_user_task,
                  toggle_user_task,
                  delete_user_task,
                  clear_completed_user_tasks,
                  add_user_note,
                  delete_user_note
              ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
}
