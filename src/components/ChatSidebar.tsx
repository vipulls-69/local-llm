import { useState } from "react";
import type { ChatThreadSummary } from "../types";

interface Props {
  isOpen: boolean;
  threads: ChatThreadSummary[];
  activeThreadId: string;
  onClose: () => void;
  onNewChat: () => void;
  onSelectThread: (threadId: string) => void;
  onRenameThread: (threadId: string, title: string) => void;
  onDeleteThread: (threadId: string) => void;
}

function formatRelativeTime(timestampMs: number): string {
  const diffSec = Math.max(0, Math.floor((Date.now() - timestampMs) / 1000));
  if (diffSec < 60) return "Just now";
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  if (days === 1) return "Yesterday";
  if (days < 7) return `${days}d ago`;
  return new Date(timestampMs).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
  });
}

export function ChatSidebar({
  isOpen,
  threads,
  activeThreadId,
  onClose,
  onNewChat,
  onSelectThread,
  onRenameThread,
  onDeleteThread,
}: Props) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState("");

  if (!isOpen) return null;

  function beginRename(thread: ChatThreadSummary) {
    setEditingId(thread.id);
    setDraftTitle(thread.title);
  }

  function commitRename(threadId: string) {
    const trimmed = draftTitle.trim();
    if (trimmed) {
      onRenameThread(threadId, trimmed);
    }
    setEditingId(null);
  }

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="history-drawer"
        aria-label="Saved conversations"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="history-header">
          <strong>Saved Chats</strong>
          <button type="button" className="icon-btn" onClick={onClose} title="Close">
            ✕
          </button>
        </div>

        <div className="history-top-action">
          <button
            type="button"
            className="btn-dark btn-full"
            onClick={() => {
              onNewChat();
              onClose();
            }}
          >
            + New Chat
          </button>
        </div>

        <div className="thread-list">
          {threads.length === 0 ? (
            <div className="history-empty">
              Your conversations are stored privately on this computer and appear here once you
              start chatting.
            </div>
          ) : (
            threads.map((t) => {
              const isActive = t.id === activeThreadId;
              const isEditing = editingId === t.id;

              return (
                <div
                  key={t.id}
                  className={`thread-item ${isActive ? "active" : ""}`}
                  onClick={() => {
                    if (!isEditing) {
                      onSelectThread(t.id);
                      onClose();
                    }
                  }}
                >
                  {isEditing ? (
                    <input
                      className="thread-rename-input"
                      value={draftTitle}
                      autoFocus
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) => setDraftTitle(e.target.value)}
                      onBlur={() => commitRename(t.id)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") commitRename(t.id);
                        if (e.key === "Escape") setEditingId(null);
                      }}
                    />
                  ) : (
                    <>
                      <div className="thread-main">
                        <div className="thread-title" title={t.title}>
                          {t.title}
                        </div>
                        <div className="thread-meta">{formatRelativeTime(t.updatedAt)}</div>
                      </div>

                      <div className="thread-actions" onClick={(e) => e.stopPropagation()}>
                        <button
                          type="button"
                          className="icon-btn"
                          title="Rename"
                          onClick={() => beginRename(t)}
                        >
                          ✎
                        </button>
                        <button
                          type="button"
                          className="icon-btn icon-btn-danger"
                          title="Delete"
                          onClick={() => onDeleteThread(t.id)}
                        >
                          ×
                        </button>
                      </div>
                    </>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
