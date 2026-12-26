import { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type {
  AppBootstrap,
  ChatStreamPayload,
  DownloadProgressPayload,
  ServerStatus,
  SidecarStatusPayload,
  UiChatMessage,
} from "../types";

export function useLocalAi() {
  const [loadingInit, setLoadingInit] = useState(true);
  const [modelReady, setModelReady] = useState(false);
  const [displayName, setDisplayName] = useState("Gemma 4 E2B Instruct");
  const [downloadedBytes, setDownloadedBytes] = useState(0);
  const [totalBytes, setTotalBytes] = useState(0);
  const [speedBps, setSpeedBps] = useState(0);
  const [downloadStatus, setDownloadStatus] = useState<string>("idle");
  const [isDownloading, setIsDownloading] = useState(false);

  const [serverStatus, setServerStatus] = useState<ServerStatus>("stopped");
  const [port, setPort] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [messages, setMessages] = useState<UiChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);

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
          setError(p.message);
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
        if (e.payload.port !== null) setPort(e.payload.port);
        if (e.payload.status === "error" && e.payload.message) {
          setError(e.payload.message);
        }
      });
      if (disposed) {
        unSidecar();
        return;
      }
      unlisteners.push(unSidecar);

      const unChat = await listen<ChatStreamPayload>("chat-stream", (e) => {
        if (disposed) return;
        const { request_id, delta, done, error: streamErr } = e.payload;
        if (delta) {
          setMessages((prev) =>
            prev.map((m) => (m.id === request_id ? { ...m, content: m.content + delta } : m))
          );
        }
        if (streamErr) setError(streamErr);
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
        setDisplayName(boot.display_name);
        setTotalBytes(boot.total_bytes);
        setDownloadedBytes(boot.downloaded_bytes);
        setServerStatus(boot.server_status);
        setPort(boot.port);
        if (boot.last_error) setError(boot.last_error);
      } catch (err) {
        if (!disposed) setError(String(err));
      } finally {
        if (!disposed) setLoadingInit(false);
      }
    }

    setup();
    return () => {
      disposed = true;
      unlisteners.forEach((fn) => fn());
    };
  }, []);

  const startOrResumeDownload = useCallback(async () => {
    setError(null);
    setIsDownloading(true);
    setDownloadStatus("downloading");
    try {
      const activePort = await invoke<number>("download_model");
      setPort(activePort);
      setServerStatus("ready");
      setModelReady(true);
    } catch (err) {
      const msg = String(err);
      if (!msg.toLowerCase().includes("paused")) {
        setError(msg);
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
      setError(String(err));
    }
  }, []);

  const wakeServer = useCallback(async () => {
    setError(null);
    try {
      const activePort = await invoke<number>("ensure_sidecar_running");
      setPort(activePort);
      setServerStatus("ready");
    } catch (err) {
      setError(String(err));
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
      };

      const historyForApi = [...messages, userMsg].map(({ role, content }) => ({
        role,
        content,
      }));

      setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
      setIsStreaming(true);

      try {
        await invoke("send_chat_stream", {
          requestId: assistantId,
          messages: historyForApi,
        });
      } catch (err) {
        setError(String(err));
        setIsStreaming(false);
        // Remove empty assistant bubble if startup or request failed before streaming any tokens
        setMessages((prev) =>
          prev.filter((m) => !(m.id === assistantId && m.content.length === 0))
        );
      }
    },
    [isStreaming, messages]
  );

  const stopGeneration = useCallback(async () => {
    try {
      await invoke("stop_chat_stream");
    } finally {
      setIsStreaming(false);
    }
  }, []);

  const clearChat = useCallback(() => {
    if (!isStreaming) {
      setMessages([]);
      setError(null);
    }
  }, [isStreaming]);

  const dismissError = useCallback(() => setError(null), []);

  return {
    loadingInit,
    modelReady,
    displayName,
    downloadedBytes,
    totalBytes,
    speedBps,
    downloadStatus,
    isDownloading,
    serverStatus,
    port,
    error,
    messages,
    isStreaming,
    startOrResumeDownload,
    pauseDownload,
    wakeServer,
    sendMessage,
    stopGeneration,
    clearChat,
    dismissError,
  };
}
