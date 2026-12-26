import { useEffect, useRef, useState } from "react";
import type { ServerStatus, UiChatMessage } from "../types";

interface Props {
  displayName: string;
  serverStatus: ServerStatus;
  port: number | null;
  messages: UiChatMessage[];
  isStreaming: boolean;
  error: string | null;
  onSend: (text: string) => void;
  onStop: () => void;
  onClear: () => void;
  onWakeServer: () => void;
  onDismissError: () => void;
}

export function ChatView({
  displayName,
  serverStatus,
  port,
  messages,
  isStreaming,
  error,
  onSend,
  onStop,
  onClear,
  onWakeServer,
  onDismissError,
}: Props) {
  const [input, setInput] = useState("");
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
    serverStatus === "ready" && port
      ? `Online · 127.0.0.1:${port}`
      : serverStatus === "starting"
      ? "Loading weights..."
      : serverStatus === "sleeping"
      ? "Idle (wakes on message)"
      : serverStatus === "error"
      ? "Server Error"
      : "Stopped";

  return (
    <div className="chat-layout">
      <header className="chat-header">
        <div>
          <strong>{displayName}</strong>
          <div className="status-row">
            <span className={`dot dot-${serverStatus}`} />
            <span className="status-text">{statusLabel}</span>
            {(serverStatus === "sleeping" || serverStatus === "error" || serverStatus === "stopped") && (
              <button className="btn-link" onClick={onWakeServer}>
                Start Port Now
              </button>
            )}
          </div>
        </div>
        <button className="btn-secondary" onClick={onClear} disabled={isStreaming || messages.length === 0}>
          New Chat
        </button>
      </header>

      {error && (
        <div className="error-banner chat-error">
          <span>{error}</span>
          <button className="btn-link" onClick={onDismissError}>
            Dismiss
          </button>
        </div>
      )}

      <main className="message-list">
        {messages.length === 0 ? (
          <div className="empty-state">
            <h2>Ready to chat offline</h2>
            <p className="muted">
              Ask anything below. If left idle for 3 minutes, the local model unloads from RAM automatically
              and wakes back up on your next message.
            </p>
          </div>
        ) : (
          messages.map((m) => (
            <div key={m.id} className={`bubble-row ${m.role}`}>
              <div className={`bubble bubble-${m.role}`}>
                {m.content || (isStreaming && m.role === "assistant" ? "Thinking..." : "")}
              </div>
            </div>
          ))
        )}
        <div ref={bottomRef} />
      </main>

      <footer className="composer">
        <textarea
          rows={2}
          placeholder="Message your local AI... (Enter to send, Shift+Enter for new line)"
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
