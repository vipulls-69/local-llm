use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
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

/// Optional remote manifest URL for over-the-air model updates.
/// Leave as `None` to use the embedded manifest directly, or point to your CDN/GitHub Release JSON.
const REMOTE_MANIFEST_URL: Option<&str> = None;
const PREFERRED_PORT: u16 = 38080;
const IDLE_UNLOAD_SECS: u64 = 180;
const CHUNK_TIMEOUT_SECS: u64 = 30;

/// Embedded fallback manifest using official ggml-org Gemma 4 E2B Q4_0 GGUF.
const DEFAULT_MANIFEST_JSON: &str = r#"{
  "version": "2026.12",
  "profiles": {
    "default": {
      "model_id": "gemma-4-e2b-it-q4_0",
      "display_name": "Gemma 4 E2B Instruct (Q4_0)",
      "context_cap": 4096,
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
    pub model_id: String,
    pub display_name: String,
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    pub server_status: String,
    pub port: Option<u16>,
    pub last_error: Option<String>,
}

#[derive(Serialize, Clone)]
pub struct DownloadProgressPayload {
    pub file: String,
    pub downloaded: u64,
    pub total: u64,
    pub speed_bps: u64,
    pub status: String, // "downloading" | "verifying" | "paused" | "ready" | "error"
    pub message: Option<String>,
}

#[derive(Serialize, Clone)]
pub struct SidecarStatusPayload {
    pub status: String, // "stopped" | "starting" | "ready" | "sleeping" | "error"
    pub port: Option<u16>,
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
        .map_err(|e| format!("Could not resolve app data directory: {e}"))?;
    Ok(base.join("models"))
}

fn select_profile_from_manifest(manifest: &Manifest) -> Result<ModelProfile, String> {
    let key = current_profile_key();
    manifest
        .profiles
        .get(key)
        .or_else(|| manifest.profiles.get("default"))
        .cloned()
        .ok_or_else(|| format!("No model profile configured for {key}"))
}

async fn resolve_profile(app: &AppHandle, http: &reqwest::Client) -> Result<ModelProfile, String> {
    let base_dir = models_base_dir(app)?;
    let _ = fs::create_dir_all(&base_dir).await;
    let cached_manifest_path = base_dir.join("cached_manifest.json");

    if let Some(url) = REMOTE_MANIFEST_URL {
        if let Ok(resp) = http
            .get(url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
        {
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
        .map_err(|e| format!("Invalid embedded manifest JSON: {e}"))?;
    select_profile_from_manifest(&fallback)
}

/// Streams file in 64 KB chunks so hashing multi-GB weights uses minimal RAM.
async fn sha256_file_streaming(
    path: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<String, String> {
    let mut file = fs::File::open(path)
        .await
        .map_err(|e| format!("Unable to open {} for verification: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];

    loop {
        if let Some(flag) = cancel {
            if flag.load(Ordering::SeqCst) {
                return Err("Verification cancelled by user.".into());
            }
        }
        let n = file
            .read(&mut buf)
            .await
            .map_err(|e| format!("Disk read error while verifying {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Fast startup check: uses a `.sha256.ok` marker matching file byte size so subsequent launches
/// do not re-read 2.8 GB from disk on every cold boot unless the file size changed.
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
        .map_err(|e| format!("Failed to bind a local TCP port on 127.0.0.1: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to inspect local socket address: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

fn emit_sidecar_status(app: &AppHandle, status: &str, port: Option<u16>, message: Option<String>) {
    let _ = app.emit(
        "sidecar-status",
        SidecarStatusPayload {
            status: status.to_string(),
            port,
            message,
        },
    );
}

async fn start_sidecar_and_wait(
    app: &AppHandle,
    state: &AppState,
    profile: &ModelProfile,
) -> Result<u16, String> {
    // Serialize concurrent startup attempts from `setup` and UI invocations
    let _guard = state.start_lock.lock().await;

    {
        let mut slot = state.process.lock().map_err(|_| "State mutex poisoned")?;
        slot.last_active = Instant::now();
        if slot.child.is_some() && slot.ready {
            if let Some(p) = slot.port {
                return Ok(p);
            }
        }
        // Clean up any half-dead handle before spawning fresh
        if let Some(stale) = slot.child.take() {
            let _ = stale.kill();
        }
        slot.ready = false;
        slot.last_error = None;
        slot.recent_logs.clear();
    }

    let dir = models_base_dir(app)?.join(&profile.model_id);
    if !is_profile_ready(app, profile).await? {
        return Err("Model files are missing or unverified. Please download the model first.".into());
    }

    let weight_path = primary_weight_path(&dir, profile);
    let port = pick_available_port(PREFERRED_PORT)?;
    emit_sidecar_status(app, "starting", Some(port), None);

    let model_arg = weight_path.to_string_lossy().to_string();
    let ctx_arg = profile.context_cap.to_string();
    let port_arg = port.to_string();

    // Tauri v2: Rust `sidecar()` takes ONLY the binary filename, without `binaries/`
    let sidecar_cmd = app
        .shell()
        .sidecar("llama-server")
        .map_err(|e| {
            format!(
                "Sidecar binary 'llama-server' not found ({e}). Ensure src-tauri/binaries/ contains the target-triple binary."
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
            "-ngl",
            "99",
            "--jinja",
        ]);

    let (mut rx, child) = sidecar_cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn local LLM server: {e}"))?;

    {
        let mut slot = state.process.lock().map_err(|_| "State mutex poisoned")?;
        slot.child = Some(child);
        slot.port = Some(port);
        slot.ready = false;
        slot.last_active = Instant::now();
    }

    // Drain stdout/stderr into a small ring buffer and watch for unexpected termination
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
                                format!("Process exited early (code {:?})", payload.code)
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
                        emit_sidecar_status(&app_for_rx, "sleeping", None, None);
                    }
                    break;
                }
                _ => {}
            }
        }
    });

    // Poll GET /health until HTTP 200 (llama-server returns 503 while loading weights)
    let health_url = format!("http://127.0.0.1:{port}/health");
    for _ in 0..180 {
        {
            let slot = state.process.lock().map_err(|_| "State mutex poisoned")?;
            if slot.child.is_none() {
                let err_msg = slot
                    .last_error
                    .clone()
                    .unwrap_or_else(|| "llama-server exited before becoming healthy.".into());
                emit_sidecar_status(app, "error", None, Some(err_msg.clone()));
                return Err(format!("Local server failed to start: {err_msg}"));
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
                    let mut slot = state.process.lock().map_err(|_| "State mutex poisoned")?;
                    slot.ready = true;
                    slot.last_active = Instant::now();
                }
                emit_sidecar_status(app, "ready", Some(port), None);
                return Ok(port);
            }
        }
        tokio::time::sleep(Duration::from_millis(350)).await;
    }

    // Timed out — clean up child process
    {
        if let Ok(mut slot) = state.process.lock() {
            if let Some(child) = slot.child.take() {
                let _ = child.kill();
            }
            slot.ready = false;
        }
    }
    let msg = "Timed out waiting for llama-server /health after 63 seconds.".to_string();
    emit_sidecar_status(app, "error", None, Some(msg.clone()));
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

    let (server_status, port, last_error) = {
        let slot = state.process.lock().map_err(|_| "State mutex poisoned")?;
        let status = if slot.child.is_some() && slot.ready {
            "ready"
        } else if slot.child.is_some() {
            "starting"
        } else if ready {
            "sleeping"
        } else {
            "stopped"
        };
        (status.to_string(), slot.port, slot.last_error.clone())
    };

    Ok(AppBootstrap {
        model_ready: ready,
        model_id: profile.model_id,
        display_name: profile.display_name,
        total_bytes,
        downloaded_bytes,
        server_status,
        port,
        last_error,
    })
}

#[tauri::command]
async fn cancel_download(state: State<'_, AppState>) -> Result<(), String> {
    state.download_cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
async fn download_model(app: AppHandle, state: State<'_, AppState>) -> Result<u16, String> {
    if state
        .is_downloading
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("A model download is already in progress.".into());
    }
    let _dl_guard = DownloadFlagGuard(state.is_downloading.clone());
    state.download_cancel.store(false, Ordering::SeqCst);

    let profile = resolve_profile(&app, &state.http).await?;
    let dir = models_base_dir(&app)?.join(&profile.model_id);
    fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("Failed to create models folder {}: {e}", dir.display()))?;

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
            .map_err(|e| format!("Network error connecting to Hugging Face: {e}"))?;

        // Handle 416 Range Not Satisfiable (e.g., .part was already completely downloaded)
        if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            if let Ok(hash) = sha256_file_streaming(&part_path, Some(&state.download_cancel)).await
            {
                if hash == mf.sha256.to_lowercase() {
                    fs::rename(&part_path, &final_path)
                        .await
                        .map_err(|e| format!("Failed to finalize model file: {e}"))?;
                    let len = fs::metadata(&final_path).await.map(|m| m.len()).unwrap_or(0);
                    let _ = fs::write(&stamp_path, format!("{}:{len}", mf.sha256.to_lowercase())).await;
                    continue;
                }
            }
            // Corrupt oversized .part — remove and retry from byte 0
            let _ = fs::remove_file(&part_path).await;
            existing_len = 0;
            resp = state
                .http
                .get(&mf.url)
                .send()
                .await
                .map_err(|e| format!("Network error retrying download: {e}"))?;
        }

        if !resp.status().is_success() {
            let err = format!(
                "Download server returned HTTP {} for {}",
                resp.status(),
                mf.name
            );
            let _ = app.emit(
                "model-download-progress",
                DownloadProgressPayload {
                    file: mf.name.clone(),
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
                .map_err(|e| format!("Cannot open partial file for resume: {e}"))?;
            (existing_len, total, f)
        } else {
            // Server returned 200 OK — truncate .part from byte 0 so we do not double-append
            let total = resp.content_length().unwrap_or(mf.bytes);
            let f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part_path)
                .await
                .map_err(|e| format!("Cannot create download file on disk: {e}"))?;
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
                        file: mf.name.clone(),
                        downloaded,
                        total,
                        speed_bps: 0,
                        status: "paused".into(),
                        message: Some("Download paused. Click Resume whenever you're ready.".into()),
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
                "Connection stalled for 30 seconds. Check your internet and click Resume.".to_string()
            })?;

            let Some(chunk_res) = next_chunk else {
                break;
            };

            let chunk = chunk_res.map_err(|e| {
                format!("Stream interrupted ({e}). Progress is saved — click Resume to continue.")
            })?;

            file.write_all(&chunk)
                .await
                .map_err(|e| format!("Disk write error (check free space): {e}"))?;

            let len = chunk.len() as u64;
            downloaded += len;
            bytes_since_emit += len;

            let elapsed = last_emit.elapsed();
            if elapsed >= Duration::from_millis(150) {
                let speed_bps = ((bytes_since_emit as f64) / elapsed.as_secs_f64()) as u64;
                let _ = app.emit(
                    "model-download-progress",
                    DownloadProgressPayload {
                        file: mf.name.clone(),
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
            .map_err(|e| format!("Failed flushing model file to disk: {e}"))?;
        drop(file);

        let _ = app.emit(
            "model-download-progress",
            DownloadProgressPayload {
                file: mf.name.clone(),
                downloaded,
                total: downloaded.max(total),
                speed_bps: 0,
                status: "verifying".into(),
                message: Some("Verifying SHA-256 checksum...".into()),
            },
        );

        let actual_hash = sha256_file_streaming(&part_path, Some(&state.download_cancel)).await?;
        if actual_hash != mf.sha256.to_lowercase() {
            let _ = fs::remove_file(&part_path).await;
            let err = format!(
                "SHA-256 checksum mismatch for {} (expected {}, got {}). Corrupt partial file deleted — please retry.",
                mf.name, mf.sha256, actual_hash
            );
            let _ = app.emit(
                "model-download-progress",
                DownloadProgressPayload {
                    file: mf.name.clone(),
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
            .map_err(|e| format!("Failed renaming verified model file: {e}"))?;
        let final_len = fs::metadata(&final_path).await.map(|m| m.len()).unwrap_or(downloaded);
        let _ = fs::write(
            &stamp_path,
            format!("{}:{final_len}", mf.sha256.to_lowercase()),
        )
        .await;
    }

    let _ = app.emit(
        "model-download-progress",
        DownloadProgressPayload {
            file: profile.display_name.clone(),
            downloaded: 1,
            total: 1,
            speed_bps: 0,
            status: "ready".into(),
            message: Some("Model verified. Starting local AI server...".into()),
        },
    );

    start_sidecar_and_wait(&app, &state, &profile).await
}

#[tauri::command]
async fn ensure_sidecar_running(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<u16, String> {
    let profile = resolve_profile(&app, &state.http).await?;
    start_sidecar_and_wait(&app, &state, &profile).await
}

#[tauri::command]
async fn stop_chat_stream(state: State<'_, AppState>) -> Result<(), String> {
    state.chat_cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
async fn send_chat_stream(
    app: AppHandle,
    state: State<'_, AppState>,
    request_id: String,
    messages: Vec<ChatMessage>,
) -> Result<(), String> {
    state.chat_cancel.store(false, Ordering::SeqCst);
    let profile = resolve_profile(&app, &state.http).await?;
    let port = start_sidecar_and_wait(&app, &state, &profile).await?;

    state.active_streams.fetch_add(1, Ordering::SeqCst);
    let _stream_guard = StreamCountGuard {
        counter: state.active_streams.clone(),
        process: state.process.clone(),
    };

    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let body = serde_json::json!({
        "messages": messages,
        "stream": true,
        "temperature": 1.0,
        "top_p": 0.95
    });

    let resp = state
        .http
        .post(&url)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("Failed connecting to local AI server on port {port}: {e}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(format!("Local AI server returned HTTP {status}: {err_body}"));
    }

    let mut stream = resp.bytes_stream();
    let mut pending: Vec<u8> = Vec::with_capacity(1024);

    while let Some(chunk_res) = stream.next().await {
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

        let chunk = chunk_res.map_err(|e| format!("Lost stream from local server: {e}"))?;
        pending.extend_from_slice(&chunk);

        while let Some(nl_idx) = pending.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = pending.drain(..=nl_idx).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let trimmed = line.trim();

            if let Some(raw_data) = trimmed.strip_prefix("data:") {
                let data = raw_data.trim();
                if data == "[DONE]" {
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

                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data) {
                    if let Some(content) = parsed["choices"][0]["delta"]["content"].as_str() {
                        if !content.is_empty() {
                            if let Ok(mut slot) = state.process.lock() {
                                slot.last_active = Instant::now();
                            }
                            let _ = app.emit(
                                "chat-stream",
                                ChatStreamPayload {
                                    request_id: request_id.clone(),
                                    delta: content.to_string(),
                                    done: false,
                                    error: None,
                                },
                            );
                        }
                    }
                }
            }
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
        .user_agent("LocalAIDesk/0.1.0")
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
    let active_streams = Arc::new(AtomicUsize::new(0));
    let shutting_down = Arc::new(AtomicBool::new(false));

    let idle_process = process.clone();
    let idle_streams = active_streams.clone();
    let idle_shutting_down = shutting_down.clone();

    let app_state = AppState {
        process,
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
            // 1. Auto-start local port on launch if model is already verified on disk
            let boot_handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                let state = boot_handle.state::<AppState>();
                if let Ok(profile) = resolve_profile(&boot_handle, &state.http).await {
                    if let Ok(true) = is_profile_ready(&boot_handle, &profile).await {
                        let _ = start_sidecar_and_wait(&boot_handle, &state, &profile).await;
                    }
                }
            });

            // 2. Idle memory saver: unload sidecar after 3 min of inactivity (never mid-stream)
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
                                && slot.last_active.elapsed() > Duration::from_secs(IDLE_UNLOAD_SECS)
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
                        emit_sidecar_status(&idle_handle, "sleeping", None, None);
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
            stop_chat_stream
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
}
