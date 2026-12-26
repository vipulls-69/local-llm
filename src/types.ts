export type ServerStatus = "stopped" | "starting" | "ready" | "sleeping" | "error";

export interface AppBootstrap {
  model_ready: boolean;
  model_id: string;
  display_name: string;
  total_bytes: number;
  downloaded_bytes: number;
  server_status: ServerStatus;
  port: number | null;
  last_error: string | null;
}

export interface DownloadProgressPayload {
  file: string;
  downloaded: number;
  total: number;
  speed_bps: number;
  status: "downloading" | "verifying" | "paused" | "ready" | "error";
  message?: string | null;
}

export interface SidecarStatusPayload {
  status: ServerStatus;
  port: number | null;
  message?: string | null;
}

export interface ChatStreamPayload {
  request_id: string;
  delta: string;
  done: boolean;
  error?: string | null;
}

export interface UiChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
}
