use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tauri::{AppHandle, Manager};
use tokio::fs;

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct StoredToolStep {
    pub step_id: String,
    pub label: String,
    pub status: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct StoredChatMessage {
    pub id: String,
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub tool_steps: Option<Vec<StoredToolStep>>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct StoredChatThread {
    pub id: String,
    pub title: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub messages: Vec<StoredChatMessage>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ChatThreadSummary {
    pub id: String,
    pub title: String,
    pub preview: String,
    pub updated_at: i64,
    pub message_count: usize,
}

fn validate_thread_id(id: &str) -> Result<(), String> {
    let trimmed = id.trim();
    if trimmed.is_empty() || trimmed.len() > 80 {
        return Err("Invalid conversation identifier.".into());
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err("Invalid characters in conversation identifier.".into());
    }
    Ok(())
}

fn chats_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Could not resolve app data directory: {e}"))?;
    Ok(base.join("chats"))
}

fn thread_path(dir: &Path, thread_id: &str) -> PathBuf {
    dir.join(format!("{thread_id}.json"))
}

fn truncate_words(input: &str, max_chars: usize) -> String {
    let collapsed = input
        .chars()
        .filter(|&c| !matches!(c, '#' | '*' | '`' | '>' | '_'))
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }

    let mut cut: String = collapsed.chars().take(max_chars).collect();
    if let Some(last_space) = cut.rfind(' ') {
        if last_space > max_chars / 2 {
            cut.truncate(last_space);
        }
    }
    format!("{}…", cut.trim_end())
}

fn derive_title(messages: &[StoredChatMessage]) -> String {
    messages
        .iter()
        .find(|m| m.role == "user" && !m.content.trim().is_empty())
        .map(|m| {
            let first_line = m.content.lines().find(|l| !l.trim().is_empty()).unwrap_or(&m.content);
            let t = truncate_words(first_line, 42);
            if t.is_empty() {
                "New Chat".to_string()
            } else {
                t
            }
        })
        .unwrap_or_else(|| "New Chat".to_string())
}

fn derive_preview(messages: &[StoredChatMessage]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| !m.content.trim().is_empty())
        .map(|m| truncate_words(&m.content, 68))
        .unwrap_or_default()
}

fn to_summary(thread: &StoredChatThread) -> ChatThreadSummary {
    ChatThreadSummary {
        id: thread.id.clone(),
        title: thread.title.clone(),
        preview: derive_preview(&thread.messages),
        updated_at: thread.updated_at,
        message_count: thread.messages.len(),
    }
}

async fn write_thread_atomic(dir: &Path, thread: &StoredChatThread) -> Result<(), String> {
    fs::create_dir_all(dir)
        .await
        .map_err(|e| format!("Failed creating chats directory: {e}"))?;
    let final_path = thread_path(dir, &thread.id);
    let tmp_path = dir.join(format!("{}.json.tmp", thread.id));

    let payload = serde_json::to_string_pretty(thread)
        .map_err(|e| format!("Failed serializing conversation: {e}"))?;
    fs::write(&tmp_path, payload)
        .await
        .map_err(|e| format!("Failed writing conversation file: {e}"))?;
    fs::rename(&tmp_path, &final_path)
        .await
        .map_err(|e| format!("Failed finalizing conversation save: {e}"))?;
    Ok(())
}

pub async fn list_threads(app: &AppHandle) -> Result<Vec<ChatThreadSummary>, String> {
    let dir = chats_dir(app)?;
    if !dir.exists() {
        return Ok(Vec::new());
    }

    let mut entries = fs::read_dir(&dir)
        .await
        .map_err(|e| format!("Failed reading saved chats: {e}"))?;
    let mut summaries = Vec::new();

    while let Ok(Some(entry)) = entries.next_entry().await {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(&path).await {
            if let Ok(thread) = serde_json::from_str::<StoredChatThread>(&raw) {
                if !thread.messages.is_empty() {
                    summaries.push(to_summary(&thread));
                }
            }
        }
    }

    summaries.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    Ok(summaries)
}

pub async fn load_thread(app: &AppHandle, thread_id: &str) -> Result<StoredChatThread, String> {
    validate_thread_id(thread_id)?;
    let path = thread_path(&chats_dir(app)?, thread_id);
    let raw = fs::read_to_string(&path)
        .await
        .map_err(|e| format!("Could not open saved conversation: {e}"))?;
    serde_json::from_str::<StoredChatThread>(&raw)
        .map_err(|e| format!("Saved conversation file is corrupted: {e}"))
}

pub async fn save_thread(
    app: &AppHandle,
    mut thread: StoredChatThread,
) -> Result<ChatThreadSummary, String> {
    validate_thread_id(&thread.id)?;
    let now_ms = Utc::now().timestamp_millis();
    if thread.created_at <= 0 {
        thread.created_at = now_ms;
    }
    thread.updated_at = now_ms;

    if thread.title.trim().is_empty() || thread.title.trim() == "New Chat" {
        thread.title = derive_title(&thread.messages);
    }

    // Avoid writing empty 0-message files to disk
    if !thread.messages.is_empty() {
        let dir = chats_dir(app)?;
        write_thread_atomic(&dir, &thread).await?;
    }

    Ok(to_summary(&thread))
}

pub async fn rename_thread(
    app: &AppHandle,
    thread_id: &str,
    new_title: &str,
) -> Result<ChatThreadSummary, String> {
    validate_thread_id(thread_id)?;
    let clean_title = new_title.trim();
    if clean_title.is_empty() {
        return Err("Conversation title cannot be empty.".into());
    }

    let dir = chats_dir(app)?;
    let mut thread = load_thread(app, thread_id).await?;
    thread.title = clean_title.chars().take(80).collect();
    thread.updated_at = Utc::now().timestamp_millis();
    write_thread_atomic(&dir, &thread).await?;
    Ok(to_summary(&thread))
}

pub async fn delete_thread(app: &AppHandle, thread_id: &str) -> Result<(), String> {
    validate_thread_id(thread_id)?;
    let path = thread_path(&chats_dir(app)?, thread_id);
    if path.exists() {
        fs::remove_file(&path)
            .await
            .map_err(|e| format!("Could not delete conversation: {e}"))?;
    }
    Ok(())
}
