import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type {
  AppBootstrap,
  ChatStreamPayload,
  DownloadProgressPayload,
  FriendlyError,
  ServerStatus,
  SidecarStatusPayload,
  ToolActivityPayload,
  UiChatMessage,
} from "../types";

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
        "Your computer may be low on storage space. Free up around 3 GB of disk space and try again.",
      detail: raw,
    };
  }
  if (lower.includes("binary missing") || lower.includes("llama-server")) {
    return {
      summary: "The background assistant engine could not be started on this device.",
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
  const [error, setError] = useState<FriendlyError | null>(null);

  const [messages, setMessages] = useState<UiChatMessage[]>([]);
  const messagesRef = useRef<UiChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);

  const updateMessages = useCallback(
    (updater: (prev: UiChatMessage[]) => UiChatMessage[]) => {
      setMessages((prev) => {
        const next = updater(prev);
        messagesRef.current = next;
        return next;
      });
    },
    []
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
        if (delta) {
          updateMessages((prev) =>
            prev.map((m) => (m.id === request_id ? { ...m, content: m.content + delta } : m))
          );
        }
        if (streamErr) setError(toFriendlyError(streamErr));
        if (done) setIsStreaming(false);
      });
      if (disposed) {
        unChat();
        return;
      }
      unlisteners.push(unChat);

      try {
        const boot = await invoke<AppBootstrap>("get_initial_state");
        if (disposed) return;
        setModelReady(boot.model_ready);
        setTotalBytes(boot.total_bytes);
        setDownloadedBytes(boot.downloaded_bytes);
        setServerStatus(boot.server_status);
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
  }, [updateMessages]);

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

  const sendMessage = useCallback(
    async (rawText: string) => {
      const text = rawText.trim();
      if (!text || isStreaming) return;

      setError(null);
      const userMsg: UiChatMessage = {
        id: crypto.randomUUID(),
        role: "user",
        content: text,
      };
      const assistantId = crypto.randomUUID();
      const assistantPlaceholder: UiChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        toolSteps: [],
      };

      // Read live ref and exclude any empty cancelled assistant bubbles before sending history
      const priorNonEmpty = messagesRef.current.filter((m) => m.content.trim().length > 0);
      const historyForApi = [...priorNonEmpty, userMsg].map(({ role, content }) => ({
        role,
        content,
      }));

      updateMessages(() => [...priorNonEmpty, userMsg, assistantPlaceholder]);
      setIsStreaming(true);

      try {
        await invoke("send_chat_stream", {
          requestId: assistantId,
          messages: historyForApi,
          allowOnlineTools,
        });
      } catch (err) {
        setError(toFriendlyError(String(err)));
        setIsStreaming(false);
        updateMessages((prev) =>
          prev.filter((m) => !(m.id === assistantId && m.content.trim().length === 0))
        );
      }
    },
    [allowOnlineTools, isStreaming, updateMessages]
  );

  const stopGeneration = useCallback(async () => {
    try {
      await invoke("stop_chat_stream");
    } finally {
      setIsStreaming(false);
    }
  }, []);

  const clearChat = useCallback(async () => {
    if (!isStreaming) {
      updateMessages(() => []);
      setError(null);
      try {
        await invoke("clear_chat_memory");
      } catch {
        // Non-blocking cleanup
      }
    }
  }, [isStreaming, updateMessages]);

  const toggleOnlineTools = useCallback(() => {
    setAllowOnlineTools((prev) => !prev);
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
    error,
    messages,
    isStreaming,
    startOrResumeDownload,
    pauseDownload,
    reconnectAssistant,
    sendMessage,
    stopGeneration,
    clearChat,
    toggleOnlineTools,
    dismissError,
  };
}
