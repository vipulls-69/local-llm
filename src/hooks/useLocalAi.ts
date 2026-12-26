import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type {
  AppBootstrap,
  AssistantModeId,
  AttachedFile,
  ChatStreamPayload,
  ChatThreadSummary,
  DownloadProgressPayload,
  FriendlyError,
  LanguageOption,
  ServerStatus,
  SidecarStatusPayload,
  StoredChatThread,
  TimerUpdatePayload,
  ToolActivityPayload,
  UiChatMessage,
} from "../types";

export const LANGUAGE_OPTIONS: LanguageOption[] = [
  { code: "ENG", flag: "🇺🇸", name: "English" },
  { code: "HIN", flag: "🇮🇳", name: "Hindi" },
  { code: "ESP", flag: "🇪🇸", name: "Spanish" },
  { code: "FRA", flag: "🇫🇷", name: "French" },
  { code: "DEU", flag: "🇩🇪", name: "German" },
];

interface ThreadMeta {
  id: string;
  title: string;
  createdAt: number;
}

function createFreshMeta(): ThreadMeta {
  return {
    id: crypto.randomUUID(),
    title: "New Chat",
    createdAt: Date.now(),
  };
}

function toFriendlyError(raw: string): FriendlyError {
  const lower = raw.toLowerCase();
  if (lower.includes("network") || lower.includes("stalled") || lower.includes("interrupted")) {
    return {
      summary:
        "Couldn't reach the download server. Check your Wi-Fi connection and click Continue — your progress is saved.",
      detail: raw,
    };
  }
  if (lower.includes("storage") || lower.includes("disk write") || lower.includes("space")) {
    return {
      summary:
        "Your computer appears low on storage space. Free up around 3 GB of disk space and try again.",
      detail: raw,
    };
  }
  if (lower.includes("binary missing") || lower.includes("llama-server")) {
    return {
      summary: "The local assistant engine could not be started on this device.",
      detail: raw,
    };
  }
  return {
    summary: "Something interrupted the assistant. Please try again in a moment.",
    detail: raw,
  };
}

export function useLocalAi() {
  const [loadingInit, setLoadingInit] = useState(true);
  const [modelReady, setModelReady] = useState(false);
  const [downloadedBytes, setDownloadedBytes] = useState(0);
  const [totalBytes, setTotalBytes] = useState(0);
  const [speedBps, setSpeedBps] = useState(0);
  const [downloadStatus, setDownloadStatus] = useState<string>("idle");
  const [isDownloading, setIsDownloading] = useState(false);

  const [serverStatus, setServerStatus] = useState<ServerStatus>("stopped");
  const [allowOnlineTools, setAllowOnlineTools] = useState(true);
  const [assistantMode, setAssistantMode] = useState<AssistantModeId>("everyday");
  const [language, setLanguage] = useState<LanguageOption>(LANGUAGE_OPTIONS[0]);
  const [userName, setUserName] = useState<string>(() => {
    try {
      return localStorage.getItem("craftgpt_local_user") ?? "";
    } catch {
      return "";
    }
  });
  const [error, setError] = useState<FriendlyError | null>(null);

  const initialMeta = useRef<ThreadMeta>(createFreshMeta());
  const activeThreadMetaRef = useRef<ThreadMeta>(initialMeta.current);
  const activeRequestIdRef = useRef<string | null>(null);

  const [activeThreadId, setActiveThreadId] = useState<string>(initialMeta.current.id);
  const [threads, setThreads] = useState<ChatThreadSummary[]>([]);
  const [messages, setMessages] = useState<UiChatMessage[]>([]);
  const messagesRef = useRef<UiChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [timers, setTimers] = useState<TimerUpdatePayload[]>([]);

  const updateMessages = useCallback(
    (updater: (prev: UiChatMessage[]) => UiChatMessage[]) => {
      const next = updater(messagesRef.current);
      messagesRef.current = next;
      setMessages(next);
      return next;
    },
    []
  );

  const saveUserProfile = useCallback((name: string) => {
    const clean = name.trim();
    setUserName(clean);
    try {
      if (clean) {
        localStorage.setItem("craftgpt_local_user", clean);
      } else {
        localStorage.removeItem("craftgpt_local_user");
      }
    } catch {
      // Ignore localStorage failures
    }
  }, []);

  const upsertThreadSummary = useCallback((summary: ChatThreadSummary) => {
    setThreads((prev) => {
      const rest = prev.filter((t) => t.id !== summary.id);
      return [summary, ...rest].sort((a, b) => b.updatedAt - a.updatedAt);
    });
  }, []);

  const persistSnapshot = useCallback(
    async (meta: ThreadMeta, snapshot: UiChatMessage[]) => {
      const nonEmpty = snapshot.filter(
        (m) => m.content.trim().length > 0 || (m.toolSteps && m.toolSteps.length > 0)
      );
      if (nonEmpty.length === 0) return;

      try {
        const payload: StoredChatThread = {
          id: meta.id,
          title: meta.title,
          createdAt: meta.createdAt,
          updatedAt: Date.now(),
          messages: nonEmpty,
        };
        const summary = await invoke<ChatThreadSummary>("save_chat_thread", {
          thread: payload,
        });
        if (activeThreadMetaRef.current.id === meta.id) {
          activeThreadMetaRef.current = { ...meta, title: summary.title };
        }
        upsertThreadSummary(summary);
      } catch {
        // Non-blocking background persistence
      }
    },
    [upsertThreadSummary]
  );

  useEffect(() => {
    let disposed = false;
    const unlisteners: Array<() => void> = [];

    async function setup() {
      const unDl = await listen<DownloadProgressPayload>("model-download-progress", (e) => {
        if (disposed) return;
        const p = e.payload;
        setDownloadedBytes(p.downloaded);
        if (p.total > 0) setTotalBytes(p.total);
        setSpeedBps(p.speed_bps);
        setDownloadStatus(p.status);
        if (p.status === "error" && p.message) {
          setError(toFriendlyError(p.message));
        }
      });
      if (disposed) {
        unDl();
        return;
      }
      unlisteners.push(unDl);

      const unSidecar = await listen<SidecarStatusPayload>("sidecar-status", (e) => {
        if (disposed) return;
        setServerStatus(e.payload.status);
        if (e.payload.status === "error" && e.payload.message) {
          setError(toFriendlyError(e.payload.message));
        }
      });
      if (disposed) {
        unSidecar();
        return;
      }
      unlisteners.push(unSidecar);

      const unTool = await listen<ToolActivityPayload>("chat-tool-activity", (e) => {
        if (disposed) return;
        const { request_id, step_id, label, status } = e.payload;
        if (activeRequestIdRef.current !== request_id) return;

        updateMessages((prev) =>
          prev.map((m) => {
            if (m.id !== request_id) return m;
            const existing = m.toolSteps ?? [];
            const found = existing.some((s) => s.stepId === step_id);
            const nextSteps = found
              ? existing.map((s) => (s.stepId === step_id ? { stepId: step_id, label, status } : s))
              : [...existing, { stepId: step_id, label, status }];
            return { ...m, toolSteps: nextSteps };
          })
        );
      });
      if (disposed) {
        unTool();
        return;
      }
      unlisteners.push(unTool);

      const unChat = await listen<ChatStreamPayload>("chat-stream", (e) => {
        if (disposed) return;
        const { request_id, delta, done, error: streamErr } = e.payload;
        if (activeRequestIdRef.current !== request_id) return;

        if (delta) {
          updateMessages((prev) =>
            prev.map((m) => (m.id === request_id ? { ...m, content: m.content + delta } : m))
          );
        }
        if (streamErr) setError(toFriendlyError(streamErr));
        if (done) {
          activeRequestIdRef.current = null;
          setIsStreaming(false);
          void persistSnapshot(activeThreadMetaRef.current, messagesRef.current);
        }
      });
      if (disposed) {
        unChat();
        return;
      }
      unlisteners.push(unChat);

      const unTimer = await listen<TimerUpdatePayload>("timer-updated", (e) => {
        if (disposed) return;
        const t = e.payload;
        setTimers((prev) => {
          const exists = prev.some((x) => x.id === t.id);
          return exists ? prev.map((x) => (x.id === t.id ? t : x)) : [...prev, t];
        });
      });
      if (disposed) {
        unTimer();
        return;
      }
      unlisteners.push(unTimer);

      try {
        const [boot, savedThreads] = await Promise.all([
          invoke<AppBootstrap>("get_initial_state"),
          invoke<ChatThreadSummary[]>("list_chat_threads").catch(() => []),
        ]);
        if (disposed) return;
        setModelReady(boot.model_ready);
        setTotalBytes(boot.total_bytes);
        setDownloadedBytes(boot.downloaded_bytes);
        setServerStatus(boot.server_status);
        setThreads(savedThreads);
        if (boot.last_error) setError(toFriendlyError(boot.last_error));
      } catch (err) {
        if (!disposed) setError(toFriendlyError(String(err)));
      } finally {
        if (!disposed) setLoadingInit(false);
      }
    }

    setup();
    return () => {
      disposed = true;
      unlisteners.forEach((fn) => fn());
    };
  }, [persistSnapshot, updateMessages]);

  const startOrResumeDownload = useCallback(async () => {
    setError(null);
    setIsDownloading(true);
    setDownloadStatus("downloading");
    try {
      await invoke("download_model");
      setServerStatus("ready");
      setModelReady(true);
    } catch (err) {
      const msg = String(err);
      if (!msg.toLowerCase().includes("paused")) {
        setError(toFriendlyError(msg));
      }
    } finally {
      setIsDownloading(false);
      setSpeedBps(0);
    }
  }, []);

  const pauseDownload = useCallback(async () => {
    try {
      await invoke("cancel_download");
    } catch (err) {
      setError(toFriendlyError(String(err)));
    }
  }, []);

  const reconnectAssistant = useCallback(async () => {
    setError(null);
    try {
      await invoke("ensure_sidecar_running");
      setServerStatus("ready");
    } catch (err) {
      setError(toFriendlyError(String(err)));
    }
  }, []);

  const startNewChat = useCallback(async () => {
    if (isStreaming) {
      activeRequestIdRef.current = null;
      await invoke("stop_chat_stream").catch(() => {});
      await persistSnapshot(activeThreadMetaRef.current, messagesRef.current);
      setIsStreaming(false);
    }

    if (messagesRef.current.length === 0) {
      setError(null);
      return;
    }

    const fresh = createFreshMeta();
    activeThreadMetaRef.current = fresh;
    setActiveThreadId(fresh.id);
    updateMessages(() => []);
    setError(null);
  }, [isStreaming, persistSnapshot, updateMessages]);

  const selectThread = useCallback(
    async (threadId: string) => {
      if (threadId === activeThreadMetaRef.current.id) return;

      if (isStreaming) {
        activeRequestIdRef.current = null;
        await invoke("stop_chat_stream").catch(() => {});
        await persistSnapshot(activeThreadMetaRef.current, messagesRef.current);
        setIsStreaming(false);
      }

      setError(null);
      try {
        const loaded = await invoke<StoredChatThread>("load_chat_thread", { threadId });
        activeThreadMetaRef.current = {
          id: loaded.id,
          title: loaded.title,
          createdAt: loaded.createdAt,
        };
        setActiveThreadId(loaded.id);
        updateMessages(() => loaded.messages);
      } catch (err) {
        setError(toFriendlyError(String(err)));
      }
    },
    [isStreaming, persistSnapshot, updateMessages]
  );

  const renameThread = useCallback(
    async (threadId: string, title: string) => {
      try {
        const summary = await invoke<ChatThreadSummary>("rename_chat_thread", {
          threadId,
          title,
        });
        if (activeThreadMetaRef.current.id === threadId) {
          activeThreadMetaRef.current = {
            ...activeThreadMetaRef.current,
            title: summary.title,
          };
        }
        upsertThreadSummary(summary);
      } catch (err) {
        setError(toFriendlyError(String(err)));
      }
    },
    [upsertThreadSummary]
  );

  const deleteThread = useCallback(
    async (threadId: string) => {
      const deletingActive = activeThreadMetaRef.current.id === threadId;
      if (deletingActive && isStreaming) {
        activeRequestIdRef.current = null;
        await invoke("stop_chat_stream").catch(() => {});
        setIsStreaming(false);
      }

      try {
        await invoke("delete_chat_thread", { threadId });
        setThreads((prev) => prev.filter((t) => t.id !== threadId));

        if (deletingActive) {
          const fresh = createFreshMeta();
          activeThreadMetaRef.current = fresh;
          setActiveThreadId(fresh.id);
          updateMessages(() => []);
        }
      } catch (err) {
        setError(toFriendlyError(String(err)));
      }
    },
    [isStreaming, updateMessages]
  );

  const sendMessage = useCallback(
    async (rawText: string, attachedFiles: AttachedFile[] = []) => {
      const text = rawText.trim();
      if ((!text && attachedFiles.length === 0) || isStreaming) return;

      setError(null);
      const currentMeta = activeThreadMetaRef.current;

      const visiblePrompt =
        text || `Analyze attached ${attachedFiles.length === 1 ? "file" : "files"}`;

      let fullApiContent = visiblePrompt;
      if (attachedFiles.length > 0) {
        const fileBlocks = attachedFiles
          .map((f) => `--- Attached File: ${f.name} ---\n${f.content}`)
          .join("\n\n");
        fullApiContent = `${visiblePrompt}\n\n${fileBlocks}`;
      }

      const userMsgForUi: UiChatMessage = {
        id: crypto.randomUUID(),
        role: "user",
        content: visiblePrompt,
        attachments: attachedFiles.length > 0 ? attachedFiles.map((f) => f.name) : undefined,
      };

      const assistantId = crypto.randomUUID();
      const assistantPlaceholder: UiChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        toolSteps: [],
      };

      const priorNonEmpty = messagesRef.current.filter((m) => m.content.trim().length > 0);
      const historyForApi = [
        ...priorNonEmpty.map(({ role, content }) => ({ role, content })),
        { role: "user" as const, content: fullApiContent },
      ];

      activeRequestIdRef.current = assistantId;
      updateMessages(() => [...priorNonEmpty, userMsgForUi, assistantPlaceholder]);
      setIsStreaming(true);

      void persistSnapshot(currentMeta, [...priorNonEmpty, userMsgForUi]);

      try {
        await invoke("send_chat_stream", {
          requestId: assistantId,
          threadId: currentMeta.id,
          messages: historyForApi,
          allowOnlineTools,
          responseStyle: assistantMode,
          language: language.name,
          userName: userName || null,
        });
      } catch (err) {
        if (activeRequestIdRef.current === assistantId) {
          activeRequestIdRef.current = null;
        }
        setError(toFriendlyError(String(err)));
        setIsStreaming(false);
        updateMessages((prev) =>
          prev.filter((m) => !(m.id === assistantId && m.content.trim().length === 0))
        );
      }
    },
    [
      allowOnlineTools,
      assistantMode,
      isStreaming,
      language.name,
      persistSnapshot,
      updateMessages,
      userName,
    ]
  );

  const stopGeneration = useCallback(async () => {
    activeRequestIdRef.current = null;
    try {
      await invoke("stop_chat_stream");
    } finally {
      setIsStreaming(false);
      void persistSnapshot(activeThreadMetaRef.current, messagesRef.current);
    }
  }, [persistSnapshot]);

  const dismissTimer = useCallback((id: number) => {
    setTimers((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const toggleOnlineTools = useCallback(() => {
    setAllowOnlineTools((prev) => !prev);
  }, []);

  const reportClientError = useCallback((summary: string, detail?: string) => {
    setError({ summary, detail: detail ?? summary });
  }, []);

  const dismissError = useCallback(() => setError(null), []);

  return {
    loadingInit,
    modelReady,
    downloadedBytes,
    totalBytes,
    speedBps,
    downloadStatus,
    isDownloading,
    serverStatus,
    allowOnlineTools,
    assistantMode,
    setAssistantMode,
    language,
    setLanguage,
    userName,
    saveUserProfile,
    error,
    threads,
    activeThreadId,
    messages,
    isStreaming,
    timers,
    startOrResumeDownload,
    pauseDownload,
    reconnectAssistant,
    startNewChat,
    selectThread,
    renameThread,
    deleteThread,
    sendMessage,
    stopGeneration,
    dismissTimer,
    toggleOnlineTools,
    reportClientError,
    dismissError,
  };
}
