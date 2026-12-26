import { useEffect, useRef, useState } from "react";
import type { FriendlyError, ServerStatus, UiChatMessage } from "../types";

interface Props {
  serverStatus: ServerStatus;
  allowOnlineTools: boolean;
  messages: UiChatMessage[];
  isStreaming: boolean;
  error: FriendlyError | null;
  onSend: (text: string) => void;
  onStop: () => void;
  onClear: () => void;
  onReconnect: () => void;
  onToggleOnlineTools: () => void;
  onDismissError: () => void;
}

const STARTER_PROMPTS = [
  {
    title: "Today's date & schedule",
    prompt: "What is today's date and day of the week, and how many days are left in this month?",
  },
  {
    title: "Split a bill accurately",
    prompt: "Split a $148.50 dinner bill evenly among 4 people including an 18% tip.",
  },
  {
    title: "Check live weather",
    prompt: "What's the weather like in Tokyo right now, and how should I dress for it?",
  },
  {
    title: "Remember a personal note",
    prompt: "Please remember that my dentist appointment is next Thursday at 3:00 PM.",
  },
];

export function ChatView({
  serverStatus,
  allowOnlineTools,
  messages,
  isStreaming,
  error,
  onSend,
  onStop,
  onClear,
  onReconnect,
  onToggleOnlineTools,
  onDismissError,
}: Props) {
  const [input, setInput] = useState("");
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
    <div className="chat-layout">
      <header className="chat-header">
        <div className="brand-block">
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
            title="Allow live weather and Wikipedia lookups when connected to Wi-Fi"
          >
            <span className="toggle-indicator" />
            Web Lookup: {allowOnlineTools ? "On" : "Off"}
          </button>

          <button
            className="btn-secondary"
            onClick={onClear}
            disabled={isStreaming || messages.length === 0}
          >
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
              Ask questions, draft messages, check today's date or weather, run calculations, or
              save personal reminders — privately on your device.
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
          messages.map((m) => (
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
                  {m.content ||
                    (isStreaming && m.role === "assistant" ? (
                      <span className="thinking-text">Thinking...</span>
                    ) : (
                      ""
                    ))}
                </div>
              </div>
            </div>
          ))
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
  );
}
