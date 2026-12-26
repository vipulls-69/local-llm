import { useEffect, useRef, useState } from "react";
import type {
  ChatThreadSummary,
  FriendlyError,
  ServerStatus,
  UiChatMessage,
} from "../types";
import { ChatSidebar } from "./ChatSidebar";
import { MarkdownMessage } from "./MarkdownMessage";

interface Props {
  serverStatus: ServerStatus;
  allowOnlineTools: boolean;
  threads: ChatThreadSummary[];
  activeThreadId: string;
  messages: UiChatMessage[];
  isStreaming: boolean;
  error: FriendlyError | null;
  onSend: (text: string) => void;
  onStop: () => void;
  onNewChat: () => void;
  onSelectThread: (threadId: string) => void;
  onRenameThread: (threadId: string, title: string) => void;
  onDeleteThread: (threadId: string) => void;
  onReconnect: () => void;
  onToggleOnlineTools: () => void;
  onDismissError: () => void;
}

const STARTER_PROMPTS = [
  {
    title: "Movies, games & exact dates",
    prompt: "When did GTA 6 launch, and which consoles is it available on?",
  },
  {
    title: "Live currency & travel math",
    prompt: "Convert $250 USD to Indian Rupees and Euros using today's exchange rates.",
  },
  {
    title: "Shopping & to-do checklist",
    prompt: "Add milk, almonds, and coffee beans to my shopping list, then show my open tasks.",
  },
  {
    title: "Structured comparison table",
    prompt: "Create a quick comparison table of 3 healthy high-protein breakfast ideas with prep time.",
  },
];

export function ChatView({
  serverStatus,
  allowOnlineTools,
  threads,
  activeThreadId,
  messages,
  isStreaming,
  error,
  onSend,
  onStop,
  onNewChat,
  onSelectThread,
  onRenameThread,
  onDeleteThread,
  onReconnect,
  onToggleOnlineTools,
  onDismissError,
}: Props) {
  const [input, setInput] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [showTechDetail, setShowTechDetail] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  function handleSubmit() {
    if (!input.trim() || isStreaming) return;
    onSend(input);
    setInput("");
  }

  async function copyReply(id: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1600);
    } catch {
      // Clipboard unavailable
    }
  }

  const statusLabel =
    serverStatus === "ready"
      ? "Ready · Private on this computer"
      : serverStatus === "starting"
      ? "Warming up..."
      : serverStatus === "sleeping"
      ? "Resting to save battery · Wakes automatically"
      : serverStatus === "error"
      ? "Needs attention"
      : "Offline";

  return (
    <div className="workspace-shell">
      <ChatSidebar
        isOpen={sidebarOpen}
        threads={threads}
        activeThreadId={activeThreadId}
        onNewChat={onNewChat}
        onSelectThread={onSelectThread}
        onRenameThread={onRenameThread}
        onDeleteThread={onDeleteThread}
      />

      <div className="chat-layout">
        <header className="chat-header">
          <div className="brand-block">
            <button
              type="button"
              className="btn-sidebar-toggle"
              onClick={() => setSidebarOpen((v) => !v)}
              title={sidebarOpen ? "Hide saved chats" : "Show saved chats"}
            >
              ☰
            </button>
            <div className="brand-avatar" aria-hidden="true">
              ✦
            </div>
            <div>
              <strong className="brand-title">Personal Assistant</strong>
              <div className="status-row">
                <span className={`dot dot-${serverStatus}`} />
                <span>{statusLabel}</span>
                {serverStatus === "error" && (
                  <button className="btn-link" onClick={onReconnect}>
                    Reconnect
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="header-controls">
            <button
              type="button"
              className={`toggle-pill ${allowOnlineTools ? "active" : ""}`}
              onClick={onToggleOnlineTools}
              title="Allow live web, news, currency, and weather lookups when connected to Wi-Fi"
            >
              <span className="toggle-indicator" />
              Web Lookup: {allowOnlineTools ? "On" : "Off"}
            </button>

            <button className="btn-secondary" onClick={onNewChat}>
              New Chat
            </button>
          </div>
        </header>

        {error && (
          <div className="error-banner chat-error">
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
            <button className="btn-link" onClick={onDismissError}>
              Dismiss
            </button>
          </div>
        )}

        <main className="message-list">
          {messages.length === 0 ? (
            <div className="empty-state">
              <h2>How can I help you today?</h2>
              <p className="muted">
                Ask questions, draft messages, check live dates or weather, run calculations, or
                pick up any saved conversation from your sidebar.
              </p>
              <div className="starter-grid">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.title}
                    type="button"
                    className="starter-card"
                    onClick={() => onSend(item.prompt)}
                  >
                    <strong>{item.title}</strong>
                    <span>{item.prompt}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m, idx) => {
              const isLastAssistantStreaming =
                isStreaming && m.role === "assistant" && idx === messages.length - 1;

              return (
                <div key={m.id} className={`bubble-row ${m.role}`}>
                  <div className="message-stack">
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

                    <div className={`bubble bubble-${m.role}`}>
                      {m.role === "user" ? (
                        m.content
                      ) : m.content ? (
                        <MarkdownMessage content={m.content} />
                      ) : isLastAssistantStreaming ? (
                        <span className="thinking-text">Thinking...</span>
                      ) : null}
                    </div>

                    {m.role === "assistant" && m.content && !isLastAssistantStreaming && (
                      <div className="reply-actions">
                        <button
                          type="button"
                          className="btn-copy-reply"
                          onClick={() => copyReply(m.id, m.content)}
                        >
                          {copiedId === m.id ? "✓ Copied" : "Copy reply"}
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}
          <div ref={bottomRef} />
        </main>

        <footer className="composer">
          <textarea
            rows={2}
            placeholder="Ask anything... (Press Enter to send, Shift+Enter for a new line)"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
              }
            }}
          />
          {isStreaming ? (
            <button className="btn-danger" onClick={onStop}>
              Stop
            </button>
          ) : (
            <button className="btn-primary" onClick={handleSubmit} disabled={!input.trim()}>
              Send
            </button>
          )}
        </footer>
      </div>
    </div>
  );
}
