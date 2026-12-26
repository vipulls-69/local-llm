import { useEffect, useMemo, useRef, useState } from "react";
import type {
  ChatThreadSummary,
  FriendlyError,
  SavedNote,
  ServerStatus,
  TimerUpdatePayload,
  TodoItem,
  UiChatMessage,
} from "../types";
import { ChatSidebar } from "./ChatSidebar";
import { ListsNotesDrawer } from "./ListsNotesDrawer";
import { MarkdownMessage } from "./MarkdownMessage";

interface Props {
  serverStatus: ServerStatus;
  allowOnlineTools: boolean;
  threads: ChatThreadSummary[];
  activeThreadId: string;
  messages: UiChatMessage[];
  isStreaming: boolean;
  error: FriendlyError | null;
  tasks: TodoItem[];
  notes: SavedNote[];
  timers: TimerUpdatePayload[];
  onSend: (text: string) => void;
  onStop: () => void;
  onNewChat: () => void;
  onSelectThread: (threadId: string) => void;
  onRenameThread: (threadId: string, title: string) => void;
  onDeleteThread: (threadId: string) => void;
  onReconnect: () => void;
  onToggleOnlineTools: () => void;
  onDismissError: () => void;
  onAddTask: (task: string, category: string) => void;
  onToggleTask: (id: number) => void;
  onDeleteTask: (id: number) => void;
  onClearCompletedTasks: () => void;
  onAddNote: (content: string) => void;
  onDeleteNote: (id: number) => void;
  onDismissTimer: (id: number) => void;
}

type CategoryKey = "house" | "writing" | "planning";

interface StarterTemplate {
  title: string;
  subtitle: string;
  template: string;
}

const EVERYDAY_CATEGORIES: Record<
  CategoryKey,
  { label: string; tagline: string; cards: StarterTemplate[] }
> = {
  house: {
    label: "House & Kitchen",
    tagline: "Fridge-raid meals, aisle-sorted groceries, and safe household fixes.",
    cards: [
      {
        title: "Fridge-raid meal ideas & dish rescue",
        subtitle: "Turn random leftovers into dinner or fix a dish that went wrong",
        template:
          "I have these ingredients left: [half a bell pepper, leftover rice, canned chickpeas, garlic]. I have about [25 minutes] and want to avoid [using the oven] — what can I make?",
      },
      {
        title: "Grocery list grouped by store aisle",
        subtitle: "Turn meal ideas into an aisle-sorted checklist in your drawer",
        template:
          "Turn these meals into a grouped shopping list by store aisle and save the items to my list: [chickpea stir-fry, pasta marinara, veggie omelets for 2 people].",
      },
      {
        title: "Quick \"how do I?\" household fix",
        subtitle: "Stains by fabric, drooping plants, or unfamiliar appliance symbols",
        template:
          "How do I safely get [coffee / grease] out of [a cotton shirt], and what should I avoid doing first so it doesn't set?",
      },
    ],
  },
  writing: {
    label: "Writing & Admin",
    tagline: "Tone-check tricky messages, untangle dense notices, or draft quick notes.",
    cards: [
      {
        title: "Tone-check a tricky message",
        subtitle: "Make a rough draft to a landlord, boss, or neighbor polite and firm",
        template:
          "Rewrite this message to my [landlord / boss / neighbor] so it sounds polite, firm, concise, and less defensive:\n\n\"[Paste your rough draft here]\"",
      },
      {
        title: "Untangle confusing text or bills",
        subtitle: "Turn dense notices, terms, or long threads into plain-English action items",
        template:
          "Summarize this in plain English and bullet any deadlines, fees, or action items I actually need to handle:\n\n\"[Paste billing notice, manual text, or email thread here]\"",
      },
      {
        title: "Weather-smart packing or everyday note",
        subtitle: "Tailor packing lists to live multi-day weather, or draft RSVPs & complaints",
        template:
          "Check the weather forecast for [ Shimla ] over the next [4] days and build a packing checklist tailored to the conditions.",
      },
    ],
  },
  planning: {
    label: "Planning & Learning",
    tagline: "Side-by-side pros & cons, jargon-free explanations, and trip prep.",
    cards: [
      {
        title: "Weigh two options side by side",
        subtitle: "Compare buying vs. renting, weekend plans, or build an event checklist",
        template:
          "Help me weigh [buying vs. renting an espresso machine / Option A vs. Option B] side by side for [daily home use on a modest budget], including key pros, cons, and what to check.",
      },
      {
        title: "Explain like I'm not an expert",
        subtitle: "Low-pressure explanations for news, finance, science, or everyday concepts",
        template:
          "Explain [how central bank interest rate changes affect a home loan] like I'm not an expert, using a simple everyday example.",
      },
      {
        title: "Language phrases & pace-matched trip",
        subtitle: "Practice polite local phrases or outline a relaxed vs. packed itinerary",
        template:
          "Plan a [relaxed] 3-day outline for [Kyoto] avoiding overly rushed tourist traps, plus 6 everyday polite phrases with simple pronunciation.",
      },
    ],
  },
};

function formatCountdown(secs: number): string {
  const m = Math.floor(secs / 60);
  const s = secs % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function getIterationChips(lastUserText: string, lastAssistantText: string): Array<{ label: string; prompt: string }> {
  const combined = `${lastUserText} ${lastAssistantText}`.toLowerCase();

  if (
    combined.includes("recipe") ||
    combined.includes("ingredient") ||
    combined.includes("cook") ||
    combined.includes("tbsp") ||
    combined.includes("simmer")
  ) {
    return [
      { label: "No oven / easy swaps", prompt: "Swap out anything requiring an oven or hard-to-find ingredients." },
      { label: "Save grocery list by aisle", prompt: "Turn the ingredients needed for this into a grouped grocery list by aisle and save it to my list." },
      { label: "Make shorter", prompt: "Make those steps shorter and easier to scan while cooking." },
      { label: "3 quicker options", prompt: "Give me 3 quicker, more casual variations under 20 minutes." },
    ];
  }

  if (
    combined.includes("landlord") ||
    combined.includes("boss") ||
    combined.includes("dear ") ||
    combined.includes("hi ") ||
    combined.includes("rewrite") ||
    combined.includes("polite")
  ) {
    return [
      { label: "Make shorter", prompt: "Make that message shorter and more to the point." },
      { label: "Polite & firmer", prompt: "Make the tone polite but firmer about the timeline." },
      { label: "Less defensive", prompt: "Make it sound calmer and less defensive." },
      { label: "3 more casual options", prompt: "Give me 3 more casual, friendly options." },
    ];
  }

  return [
    { label: "Make shorter", prompt: "Make that shorter and more concise." },
    { label: "Explain simpler", prompt: "Explain that more simply using an everyday example." },
    { label: "Turn into checklist", prompt: "Turn the key action steps from that into a checklist and save it to my list." },
    { label: "3 more options", prompt: "Give me 3 alternative options with different trade-offs." },
  ];
}

export function ChatView({
  serverStatus,
  allowOnlineTools,
  threads,
  activeThreadId,
  messages,
  isStreaming,
  error,
  tasks,
  notes,
  timers,
  onSend,
  onStop,
  onNewChat,
  onSelectThread,
  onRenameThread,
  onDeleteThread,
  onReconnect,
  onToggleOnlineTools,
  onDismissError,
  onAddTask,
  onToggleTask,
  onDeleteTask,
  onClearCompletedTasks,
  onAddNote,
  onDeleteNote,
  onDismissTimer,
}: Props) {
  const [input, setInput] = useState("");
  const [activeCategory, setActiveCategory] = useState<CategoryKey>("house");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [showTechDetail, setShowTechDetail] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  function handleSelectTemplate(template: string) {
    setInput(template);
    setTimeout(() => {
      const el = textareaRef.current;
      if (!el) return;
      el.focus();
      const firstBracket = template.indexOf("[");
      const closeBracket = template.indexOf("]");
      if (firstBracket !== -1 && closeBracket > firstBracket) {
        el.setSelectionRange(firstBracket, closeBracket + 1);
      }
    }, 20);
  }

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

  const openTaskCount = useMemo(() => tasks.filter((t) => !t.completed).length, [tasks]);
  const hasBracketPlaceholders = input.includes("[") && input.includes("]");

  const lastIterationChips = useMemo(() => {
    if (isStreaming || messages.length < 2) return [];
    const lastMsg = messages[messages.length - 1];
    if (lastMsg.role !== "assistant" || !lastMsg.content.trim()) return [];
    const prevUser = [...messages].reverse().find((m) => m.role === "user");
    return getIterationChips(prevUser?.content ?? "", lastMsg.content);
  }, [isStreaming, messages]);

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

  const currentTabInfo = EVERYDAY_CATEGORIES[activeCategory];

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
            {timers.map((t) => (
              <div
                key={t.id}
                className={`timer-pill ${t.done ? "timer-done" : ""}`}
                title={t.label}
              >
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

            <button
              type="button"
              className={`toggle-pill ${allowOnlineTools ? "active" : ""}`}
              onClick={onToggleOnlineTools}
              title="Allow live weather, currency, news, and web lookups when on Wi-Fi"
            >
              <span className="toggle-indicator" />
              Web Lookup: {allowOnlineTools ? "On" : "Off"}
            </button>

            <button
              type="button"
              className={`btn-secondary btn-drawer-toggle ${drawerOpen ? "active" : ""}`}
              onClick={() => setDrawerOpen((v) => !v)}
            >
              Lists &amp; Notes
              {openTaskCount > 0 && <span className="count-badge">{openTaskCount}</span>}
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
              <h2>What can I take off your plate today?</h2>
              <p className="muted">
                Pick a starting template below or type in your own words. Mentioning who something
                is for, how much time you have, or what you want to avoid gets sharper answers right
                away.
              </p>

              <div className="category-tabs" role="tablist">
                {(Object.keys(EVERYDAY_CATEGORIES) as CategoryKey[]).map((key) => (
                  <button
                    key={key}
                    type="button"
                    role="tab"
                    aria-selected={activeCategory === key}
                    className={`category-tab ${activeCategory === key ? "active" : ""}`}
                    onClick={() => setActiveCategory(key)}
                  >
                    {EVERYDAY_CATEGORIES[key].label}
                  </button>
                ))}
              </div>

              <div className="category-tagline">{currentTabInfo.tagline}</div>

              <div className="starter-grid starter-grid-three">
                {currentTabInfo.cards.map((card) => (
                  <button
                    key={card.title}
                    type="button"
                    className="starter-card"
                    onClick={() => handleSelectTemplate(card.template)}
                  >
                    <strong>{card.title}</strong>
                    <span>{card.subtitle}</span>
                    <span className="starter-cta">Fill in template →</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m, idx) => {
              const isLastMessage = idx === messages.length - 1;
              const isLastAssistantStreaming =
                isStreaming && m.role === "assistant" && isLastMessage;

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
                      <div className="reply-actions-wrap">
                        <div className="reply-actions">
                          <button
                            type="button"
                            className="btn-copy-reply"
                            onClick={() => copyReply(m.id, m.content)}
                          >
                            {copiedId === m.id ? "✓ Copied" : "Copy reply"}
                          </button>
                        </div>

                        {isLastMessage && lastIterationChips.length > 0 && (
                          <div className="iterate-bar">
                            <span className="iterate-label">Refine:</span>
                            {lastIterationChips.map((chip) => (
                              <button
                                key={chip.label}
                                type="button"
                                className="iterate-chip"
                                onClick={() => onSend(chip.prompt)}
                              >
                                {chip.label}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}
          <div ref={bottomRef} />
        </main>

        <footer className="composer-shell">
          {hasBracketPlaceholders && (
            <div className="template-hint">
              Tip: Replace the <strong>[bracketed details]</strong> with your specifics, then press
              Enter.
            </div>
          )}

          <div className="composer">
            <textarea
              ref={textareaRef}
              rows={3}
              placeholder="Ask anything, paste a rough message to polish, or list leftover ingredients... (Enter to send, Shift+Enter for a new line)"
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
          </div>

          <div className="verify-footnote">
            Helpful for ideas, phrasing, and structure — double-check exact prices, opening hours,
            or medical, legal, and financial details with official sources.
          </div>
        </footer>
      </div>

      <ListsNotesDrawer
        isOpen={drawerOpen}
        tasks={tasks}
        notes={notes}
        onClose={() => setDrawerOpen(false)}
        onAddTask={onAddTask}
        onToggleTask={onToggleTask}
        onDeleteTask={onDeleteTask}
        onClearCompleted={onClearCompletedTasks}
        onAddNote={onAddNote}
        onDeleteNote={onDeleteNote}
      />
    </div>
  );
}
