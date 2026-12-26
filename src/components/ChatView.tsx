import { useEffect, useMemo, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-shell";
import { LANGUAGE_OPTIONS } from "../hooks/useLocalAi";
import type {
  AssistantModeId,
  AttachedFile,
  ChatThreadSummary,
  FriendlyError,
  LanguageOption,
  ServerStatus,
  TimerUpdatePayload,
  UiChatMessage,
} from "../types";
import { ChatSidebar } from "./ChatSidebar";
import { MarkdownMessage } from "./MarkdownMessage";

interface Props {
  serverStatus: ServerStatus;
  allowOnlineTools: boolean;
  assistantMode: AssistantModeId;
  onSelectMode: (mode: AssistantModeId) => void;
  language: LanguageOption;
  onSelectLanguage: (lang: LanguageOption) => void;
  userName: string;
  onSaveUserName: (name: string) => void;
  threads: ChatThreadSummary[];
  activeThreadId: string;
  messages: UiChatMessage[];
  isStreaming: boolean;
  error: FriendlyError | null;
  timers: TimerUpdatePayload[];
  onSend: (text: string, attachments?: AttachedFile[]) => void;
  onStop: () => void;
  onNewChat: () => void;
  onSelectThread: (threadId: string) => void;
  onRenameThread: (threadId: string, title: string) => void;
  onDeleteThread: (threadId: string) => void;
  onReconnect: () => void;
  onToggleOnlineTools: () => void;
  onDismissTimer: (id: number) => void;
  onReportError: (summary: string, detail?: string) => void;
  onDismissError: () => void;
}

const ASSISTANT_MODES: Array<{ id: AssistantModeId; label: string; desc: string }> = [
  { id: "everyday", label: "Everyday", desc: "Balanced & natural for daily tasks" },
  { id: "quick", label: "Quick", desc: "Short, direct, scannable answers" },
  { id: "detailed", label: "Detailed", desc: "Deeper breakdowns & comparisons" },
  { id: "writing", label: "Writing", desc: "Polished tone for messages & drafts" },
];

const EXAMPLE_QUERIES = [
  "Explain quantum entanglement simply",
  "Generate a creative app name for task management",
  "Translate 'Better late than never' into Latin",
  "Write a short riddle with the answer 'time'",
];

const SUPPORTED_TEXT_EXTENSIONS = [
  ".txt",
  ".md",
  ".csv",
  ".json",
  ".log",
  ".xml",
  ".html",
  ".eml",
  ".js",
  ".ts",
  ".tsx",
  ".py",
  ".rs",
  ".yaml",
  ".yml",
];

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function formatCountdown(secs: number): string {
  const m = Math.floor(secs / 60);
  const s = secs % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

/// Builds context-aware dashed follow-up pills ONLY when they match what actually happened,
/// avoiding out-of-context chips like "3 quicker options" after adding a shopping item.
function getContextualFollowUps(lastAssistant: UiChatMessage): Array<{ label: string; prompt: string }> {
  const stepsText = (lastAssistant.toolSteps ?? []).map((s) => s.label.toLowerCase()).join(" ");
  const contentLen = lastAssistant.content.trim().length;

  if (stepsText.includes("shopping & task list") || stepsText.includes("saved list")) {
    return [
      {
        label: "Show my full shopping & task list grouped by aisle",
        prompt: "Show my current open shopping and task list grouped cleanly by store aisle.",
      },
      {
        label: "Suggest complementary items or smart swaps",
        prompt:
          "Based on what is currently on my shopping list, suggest a few complementary items or healthier/value swaps I might consider.",
      },
    ];
  }

  if (stepsText.includes("private notes") || stepsText.includes("saved notes")) {
    return [
      {
        label: "Show all my saved notes",
        prompt: "Show all of my saved personal notes.",
      },
    ];
  }

  if (stepsText.includes("weather")) {
    return [
      {
        label: "What should I wear or pack for this forecast?",
        prompt: "Based on that weather forecast, give me a practical outfit and packing suggestion.",
      },
    ];
  }

  if (contentLen >= 420) {
    return [
      {
        label: "Summarize into 3 short action bullets",
        prompt: "Summarize your previous answer into 3 short, easy-to-scan bullet points.",
      },
      {
        label: "Explain in simpler everyday words",
        prompt: "Rewrite the key idea from your previous answer in simpler everyday language.",
      },
    ];
  }

  return [];
}

export function ChatView({
  serverStatus,
  allowOnlineTools,
  assistantMode,
  onSelectMode,
  language,
  onSelectLanguage,
  userName,
  onSaveUserName,
  threads,
  activeThreadId,
  messages,
  isStreaming,
  error,
  timers,
  onSend,
  onStop,
  onNewChat,
  onSelectThread,
  onRenameThread,
  onDeleteThread,
  onReconnect,
  onToggleOnlineTools,
  onDismissTimer,
  onReportError,
  onDismissError,
}: Props) {
  const [input, setInput] = useState("");
  const [attachments, setAttachments] = useState<AttachedFile[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [modeMenuOpen, setModeMenuOpen] = useState(false);
  const [langMenuOpen, setLangMenuOpen] = useState(false);
  const [profileModalOpen, setProfileModalOpen] = useState(false);
  const [draftName, setDraftName] = useState(userName);
  const [infoModal, setInfoModal] = useState<"privacy" | "terms" | "help" | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [showTechDetail, setShowTechDetail] = useState(false);

  const bottomRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const isHome = messages.length === 0;
  const activeModeObj =
    ASSISTANT_MODES.find((m) => m.id === assistantMode) ?? ASSISTANT_MODES[0];

  useEffect(() => {
    if (!isHome) {
      bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [isHome, messages]);

  useEffect(() => {
    function closeMenus() {
      setModeMenuOpen(false);
      setLangMenuOpen(false);
    }
    window.addEventListener("click", closeMenus);
    return () => window.removeEventListener("click", closeMenus);
  }, []);

  async function handleFilesSelected(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;

    for (const file of Array.from(fileList)) {
      const lowerName = file.name.toLowerCase();
      const isTextType =
        file.type.startsWith("text/") ||
        file.type === "application/json" ||
        SUPPORTED_TEXT_EXTENSIONS.some((ext) => lowerName.endsWith(ext));

      if (!isTextType) {
        onReportError(
          `Couldn't attach "${file.name}". Attach text, Markdown, CSV, JSON, or email (.eml) files.`
        );
        continue;
      }

      if (file.size > 512 * 1024) {
        onReportError(`"${file.name}" is larger than 512 KB. Try attaching a shorter excerpt.`);
        continue;
      }

      try {
        const rawText = await file.text();
        const trimmedContent = rawText.slice(0, 12000);
        setAttachments((prev) => [
          ...prev.slice(-2),
          {
            id: crypto.randomUUID(),
            name: file.name,
            content: trimmedContent,
            sizeLabel: formatFileSize(file.size),
          },
        ]);
      } catch (err) {
        onReportError(`Could not read "${file.name}".`, String(err));
      }
    }

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  function handleSubmit() {
    if ((!input.trim() && attachments.length === 0) || isStreaming) return;
    onSend(input, attachments);
    setInput("");
    setAttachments([]);
  }

  async function copyReply(id: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1600);
    } catch {
      // Ignore clipboard failure
    }
  }

  async function openExternal(url: string) {
    try {
      await open(url);
    } catch {
      window.open(url, "_blank", "noopener,noreferrer");
    }
  }

  const followUpPills = useMemo(() => {
    if (isStreaming || messages.length === 0) return [];
    const last = messages[messages.length - 1];
    if (last.role !== "assistant" || !last.content.trim()) return [];
    return getContextualFollowUps(last);
  }, [isStreaming, messages]);

  const composerCard = (
    <div
      className="composer-card"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        void handleFilesSelected(e.dataTransfer.files);
      }}
    >
      {attachments.length > 0 && (
        <div className="attachment-strip">
          {attachments.map((att) => (
            <span key={att.id} className="attachment-chip">
              <span>📄 {att.name}</span>
              <span className="attachment-size">{att.sizeLabel}</span>
              <button
                type="button"
                className="attachment-remove"
                onClick={() => setAttachments((prev) => prev.filter((x) => x.id !== att.id))}
                title="Remove attachment"
              >
                ×
              </button>
            </span>
          ))}
        </div>
      )}

      <textarea
        ref={textareaRef}
        rows={isHome ? 2 : 1}
        className="composer-input"
        placeholder="Ask AI anything"
        value={input}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSubmit();
          }
        }}
      />

      <div className="composer-toolbar">
        <div className="composer-tools-left">
          {/* Assistant Mode Dropdown Pill */}
          <div className="dropdown-anchor" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              className="composer-mode-pill"
              onClick={() => {
                setModeMenuOpen((v) => !v);
                setLangMenuOpen(false);
              }}
              title="Response style"
            >
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <rect x="4" y="7" width="16" height="12" rx="3" />
                <line x1="12" y1="3" x2="12" y2="7" />
                <circle cx="9.5" cy="13" r="1.2" fill="currentColor" />
                <circle cx="14.5" cy="13" r="1.2" fill="currentColor" />
              </svg>
              <span>{activeModeObj.label}</span>
              <span className="chevron-down">▾</span>
            </button>

            {modeMenuOpen && (
              <div className="popover-menu popover-up">
                {ASSISTANT_MODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`popover-item ${assistantMode === m.id ? "selected" : ""}`}
                    onClick={() => {
                      onSelectMode(m.id);
                      setModeMenuOpen(false);
                    }}
                  >
                    <div className="popover-item-title">{m.label}</div>
                    <div className="popover-item-desc">{m.desc}</div>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Globe Web Search Toggle */}
          <button
            type="button"
            className={`circle-outline-btn ${allowOnlineTools ? "globe-active" : ""}`}
            onClick={onToggleOnlineTools}
            title={
              allowOnlineTools
                ? "Web search: On (click to work offline only)"
                : "Web search: Off (click to enable live web lookups)"
            }
            aria-pressed={allowOnlineTools}
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <circle cx="12" cy="12" r="9" />
              <line x1="3" y1="12" x2="21" y2="12" />
              <path d="M12 3a14.5 14.5 0 0 1 0 18 14.5 14.5 0 0 1 0-18" />
            </svg>
          </button>
        </div>

        <div className="composer-tools-right">
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept={SUPPORTED_TEXT_EXTENSIONS.join(",")}
            style={{ display: "none" }}
            onChange={(e) => void handleFilesSelected(e.target.files)}
          />

          {/* Paperclip File Attachment Button */}
          <button
            type="button"
            className="circle-soft-btn"
            onClick={() => fileInputRef.current?.click()}
            title="Attach a text, CSV, Markdown, or email file"
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.9"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M21.44 11.05l-8.49 8.49a5.5 5.5 0 0 1-7.78-7.78l9.19-9.19a3.5 3.5 0 0 1 4.95 4.95l-9.2 9.19a1.5 1.5 0 0 1-2.12-2.12l8.49-8.48" />
            </svg>
          </button>

          {/* Solid Black Send / Stop Circle Button */}
          {isStreaming ? (
            <button
              type="button"
              className="circle-send-btn"
              onClick={onStop}
              title="Stop generating"
            >
              <span className="stop-square" />
            </button>
          ) : (
            <button
              type="button"
              className="circle-send-btn"
              onClick={handleSubmit}
              title="Send message"
            >
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="white"
                strokeWidth="2.3"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <line x1="12" y1="19" x2="12" y2="5" />
                <polyline points="6 11 12 5 18 11" />
              </svg>
            </button>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="craft-root">
      <div className={`ambient-glow ${isHome ? "" : "ambient-glow-subtle"}`} aria-hidden="true" />

      <ChatSidebar
        isOpen={historyOpen}
        threads={threads}
        activeThreadId={activeThreadId}
        onClose={() => setHistoryOpen(false)}
        onNewChat={onNewChat}
        onSelectThread={onSelectThread}
        onRenameThread={onRenameThread}
        onDeleteThread={onDeleteThread}
      />

      {/* Minimal Top Navigation Bar */}
      <header className="craft-topbar">
        <div className="topbar-left">
          <button
            type="button"
            className="brand-button"
            onClick={onNewChat}
            title="Start a new chat"
          >
            <span className="craft-logo-box" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <circle cx="8.2" cy="12" r="4.2" fill="white" />
                <circle cx="15.8" cy="12" r="4.2" fill="white" />
              </svg>
            </span>
            <span className="craft-brand-text">CraftGPT</span>
            <span
              className={`status-pip pip-${serverStatus}`}
              title={
                serverStatus === "ready"
                  ? "Assistant ready locally"
                  : serverStatus === "starting"
                  ? "Warming up..."
                  : serverStatus === "sleeping"
                  ? "Resting to save battery"
                  : "Click to reconnect"
              }
            />
          </button>

          {(threads.length > 0 || !isHome) && (
            <button
              type="button"
              className="top-pill-btn subtle-history-btn"
              onClick={() => setHistoryOpen(true)}
              title="Open saved conversations"
            >
              Chats{threads.length > 0 ? ` (${threads.length})` : ""}
            </button>
          )}

          {!isHome && (
            <button
              type="button"
              className="top-pill-btn subtle-history-btn"
              onClick={onNewChat}
              title="New conversation"
            >
              + New
            </button>
          )}

          {serverStatus === "error" && (
            <button type="button" className="top-pill-btn" onClick={onReconnect}>
              Reconnect
            </button>
          )}
        </div>

        <div className="topbar-right">
          {timers.map((t) => (
            <div key={t.id} className={`timer-pill ${t.done ? "timer-done" : ""}`}>
              <span>
                ⏱ {t.label}: {t.done ? "Done!" : formatCountdown(t.remaining_secs)}
              </span>
              <button
                type="button"
                className="timer-close"
                onClick={() => onDismissTimer(t.id)}
              >
                ×
              </button>
            </div>
          ))}

          {/* Language Selector Pill (🇺🇸 ENG) */}
          <div className="dropdown-anchor" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              className="top-pill-btn"
              onClick={() => {
                setLangMenuOpen((v) => !v);
                setModeMenuOpen(false);
              }}
            >
              <span>{language.flag}</span>
              <span>{language.code}</span>
            </button>

            {langMenuOpen && (
              <div className="popover-menu popover-down-right">
                {LANGUAGE_OPTIONS.map((opt) => (
                  <button
                    key={opt.code}
                    type="button"
                    className={`popover-item popover-item-row ${
                      language.code === opt.code ? "selected" : ""
                    }`}
                    onClick={() => {
                      onSelectLanguage(opt);
                      setLangMenuOpen(false);
                    }}
                  >
                    <span>{opt.flag}</span>
                    <span>{opt.name}</span>
                    <span className="popover-code">{opt.code}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Local Profile / Log In Pill */}
          <button
            type="button"
            className="top-pill-btn"
            onClick={() => {
              setDraftName(userName);
              setProfileModalOpen(true);
            }}
          >
            {userName ? userName : "Log In"}
          </button>
        </div>
      </header>

      {error && (
        <div className="error-banner floating-error">
          <div>
            <div>{error.summary}</div>
            <button
              type="button"
              className="btn-tech-toggle"
              onClick={() => setShowTechDetail((v) => !v)}
            >
              {showTechDetail ? "Hide technical details" : "Technical details"}
            </button>
            {showTechDetail && <pre className="tech-detail">{error.detail}</pre>}
          </div>
          <button type="button" className="btn-dismiss" onClick={onDismissError}>
            Dismiss
          </button>
        </div>
      )}

      {/* Main Content Area: Centered Hero on Home vs. Clean Conversation Thread */}
      {isHome ? (
        <main className="hero-center">
          <div className="hero-column">
            <h1 className="hero-heading">What can I help with?</h1>

            {composerCard}

            <div className="examples-section">
              <div className="examples-title">Examples of queries:</div>
              <div className="examples-list">
                {EXAMPLE_QUERIES.map((q) => (
                  <button
                    key={q}
                    type="button"
                    className="dashed-query-pill"
                    onClick={() => onSend(q)}
                  >
                    <span>{q}</span>
                    <span className="pill-chevron">›</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </main>
      ) : (
        <main className="conversation-stage">
          <div className="messages-scroll">
            <div className="messages-column">
              {messages.map((m, idx) => {
                const isLast = idx === messages.length - 1;
                const isStreamingHere = isStreaming && m.role === "assistant" && isLast;

                return (
                  <div key={m.id} className={`msg-row msg-${m.role}`}>
                    {m.role === "assistant" && (
                      <span className="msg-avatar" aria-hidden="true">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
                          <circle cx="8.2" cy="12" r="4.2" fill="white" />
                          <circle cx="15.8" cy="12" r="4.2" fill="white" />
                        </svg>
                      </span>
                    )}

                    <div className="msg-content-wrap">
                      {m.attachments && m.attachments.length > 0 && (
                        <div className="msg-attachments">
                          {m.attachments.map((name) => (
                            <span key={name} className="msg-attachment-pill">
                              📄 {name}
                            </span>
                          ))}
                        </div>
                      )}

                      {m.role === "assistant" && m.toolSteps && m.toolSteps.length > 0 && (
                        <div className="tool-steps">
                          {m.toolSteps.map((step) => (
                            <span
                              key={step.stepId}
                              className={`tool-badge tool-badge-${step.status}`}
                            >
                              {step.status === "done" ? "✓" : "⋯"} {step.label}
                            </span>
                          ))}
                        </div>
                      )}

                      <div className={`msg-body msg-body-${m.role}`}>
                        {m.role === "user" ? (
                          m.content
                        ) : m.content ? (
                          <MarkdownMessage content={m.content} />
                        ) : isStreamingHere ? (
                          <span className="thinking-text">Thinking...</span>
                        ) : null}
                      </div>

                      {m.role === "assistant" && m.content && !isStreamingHere && (
                        <div className="msg-footer-bar">
                          <button
                            type="button"
                            className="btn-copy-subtle"
                            onClick={() => copyReply(m.id, m.content)}
                          >
                            {copiedId === m.id ? "✓ Copied" : "Copy"}
                          </button>
                        </div>
                      )}

                      {m.role === "assistant" &&
                        isLast &&
                        !isStreamingHere &&
                        followUpPills.length > 0 && (
                          <div className="followup-dashed-list">
                            {followUpPills.map((item) => (
                              <button
                                key={item.label}
                                type="button"
                                className="dashed-query-pill"
                                onClick={() => onSend(item.prompt)}
                              >
                                <span>{item.label}</span>
                                <span className="pill-chevron">›</span>
                              </button>
                            ))}
                          </div>
                        )}
                    </div>
                  </div>
                );
              })}
              <div ref={bottomRef} />
            </div>
          </div>

          <div className="docked-composer-wrap">
            <div className="docked-composer-inner">{composerCard}</div>
          </div>
        </main>
      )}

      {/* Minimal Bottom Footer */}
      <footer className="craft-footer">
        <div className="footer-socials">
          <button
            type="button"
            className="social-icon-btn"
            onClick={() => void openExternal("https://x.com")}
            title="X"
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
              <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z" />
            </svg>
          </button>

          <button
            type="button"
            className="social-icon-btn"
            onClick={() => void openExternal("https://github.com")}
            title="GitHub"
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
              <path d="M12 .5C5.65.5.5 5.65.5 12c0 5.09 3.29 9.4 7.86 10.93.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.52-1.33-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.76 2.7 1.25 3.36.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.18-3.09-.12-.29-.51-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11.02 11.02 0 0 1 5.78 0c2.2-1.49 3.16-1.18 3.16-1.18.63 1.59.24 2.76.12 3.05.74.81 1.18 1.83 1.18 3.09 0 4.41-2.69 5.38-5.26 5.67.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z" />
            </svg>
          </button>

          <button
            type="button"
            className="social-icon-btn"
            onClick={() => void openExternal("https://discord.com")}
            title="Discord"
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
              <path d="M19.27 5.33C17.94 4.71 16.5 4.26 15 4a.09.09 0 0 0-.07.03c-.18.33-.39.76-.53 1.09a16.09 16.09 0 0 0-4.8 0c-.14-.34-.35-.76-.54-1.09-.01-.02-.04-.03-.07-.03-1.5.26-2.93.71-4.27 1.33-.01 0-.02.01-.03.02-2.72 4.07-3.47 8.03-3.1 11.95 0 .02.01.04.03.05 1.8 1.32 3.53 2.12 5.24 2.65.03.01.06 0 .07-.02.4-.55.76-1.13 1.07-1.74.02-.04 0-.08-.04-.09-.57-.22-1.11-.48-1.64-.78-.04-.02-.04-.08-.01-.11.11-.08.22-.17.33-.25.02-.02.05-.02.07-.01 3.44 1.57 7.15 1.57 10.55 0 .02-.01.05-.01.07.01.11.09.22.17.33.26.04.03.04.09-.01.11-.52.31-1.07.56-1.64.78-.04.01-.05.06-.04.09.32.61.68 1.19 1.07 1.74.03.01.06.02.09.01 1.72-.53 3.45-1.33 5.25-2.65.02-.01.03-.03.03-.05.44-4.53-.73-8.46-3.1-11.95-.01-.01-.02-.02-.04-.02ZM8.52 14.91c-1.03 0-1.89-.95-1.89-2.12s.84-2.12 1.89-2.12c1.06 0 1.9.96 1.89 2.12 0 1.17-.84 2.12-1.89 2.12Zm6.97 0c-1.03 0-1.89-.95-1.89-2.12s.84-2.12 1.89-2.12c1.06 0 1.9.96 1.89 2.12 0 1.17-.83 2.12-1.89 2.12Z" />
            </svg>
          </button>
        </div>

        <div className="footer-links">
          <button type="button" onClick={() => setInfoModal("privacy")}>
            Privacy
          </button>
          <span>/</span>
          <button type="button" onClick={() => setInfoModal("terms")}>
            Terms
          </button>
          <span>/</span>
          <button type="button" onClick={() => setInfoModal("help")}>
            Help center
          </button>
        </div>
      </footer>

      {/* Local Profile ("Log In") Modal */}
      {profileModalOpen && (
        <div className="modal-backdrop" onClick={() => setProfileModalOpen(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <h3>Local Profile</h3>
            <p className="muted">
              No cloud account needed. Set a display name stored privately on your computer so the
              assistant can personalize replies.
            </p>
            <input
              type="text"
              className="modal-input"
              placeholder="Your first name (optional)"
              value={draftName}
              autoFocus
              onChange={(e) => setDraftName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  onSaveUserName(draftName);
                  setProfileModalOpen(false);
                }
              }}
            />
            <div className="modal-actions">
              {userName && (
                <button
                  type="button"
                  className="top-pill-btn"
                  onClick={() => {
                    onSaveUserName("");
                    setDraftName("");
                    setProfileModalOpen(false);
                  }}
                >
                  Clear
                </button>
              )}
              <button
                type="button"
                className="btn-dark"
                onClick={() => {
                  onSaveUserName(draftName);
                  setProfileModalOpen(false);
                }}
              >
                Save
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Privacy / Terms / Help Center Info Modal */}
      {infoModal && (
        <div className="modal-backdrop" onClick={() => setInfoModal(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            {infoModal === "privacy" && (
              <>
                <h3>Local-First Privacy</h3>
                <p className="muted">
                  Your conversations, attached files, shopping lists, and notes run and stay stored
                  directly on this computer. When the globe button is toggled on, only short public
                  search queries (like weather, currency, or release dates) reach web search.
                </p>
              </>
            )}
            {infoModal === "terms" && (
              <>
                <h3>Everyday Usage Notes</h3>
                <p className="muted">
                  Great for drafting, meal ideas, organizing lists, and quick explanations. Always
                  verify exact prices, opening hours, or medical, legal, and financial details with
                  official sources.
                </p>
              </>
            )}
            {infoModal === "help" && (
              <>
                <h3>Quick Tips</h3>
                <p className="muted">
                  • Switch between <strong>Everyday</strong>, <strong>Quick</strong>,{" "}
                  <strong>Detailed</strong>, and <strong>Writing</strong> modes inside the prompt
                  box.
                  <br />• Toggle the <strong>Globe</strong> icon to turn live web lookups on or off.
                  <br />• Click the <strong>Paperclip</strong> icon to attach local text, CSV, or
                  Markdown files.
                </p>
              </>
            )}
            <div className="modal-actions">
              <button type="button" className="btn-dark" onClick={() => setInfoModal(null)}>
                Got it
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
