export type ServerStatus = "stopped" | "starting" | "ready" | "sleeping" | "error";

export type AssistantModeId = "everyday" | "quick" | "detailed" | "writing";

export interface LanguageOption {
  code: string;
  flag: string;
  name: string;
}

export interface AttachedFile {
  id: string;
  name: string;
  content: string;
  sizeLabel: string;
}

export interface AppBootstrap {
  model_ready: boolean;
  total_bytes: number;
  downloaded_bytes: number;
  server_status: ServerStatus;
  last_error: string | null;
}

export interface DownloadProgressPayload {
  downloaded: number;
  total: number;
  speed_bps: number;
  status: "downloading" | "verifying" | "paused" | "ready" | "error";
  message?: string | null;
}

export interface SidecarStatusPayload {
  status: ServerStatus;
  message?: string | null;
}

export interface ChatStreamPayload {
  request_id: string;
  delta: string;
  done: boolean;
  error?: string | null;
}

export interface ToolActivityPayload {
  request_id: string;
  step_id: string;
  label: string;
  status: "running" | "done";
}

export interface ToolStep {
  stepId: string;
  label: string;
  status: "running" | "done";
}

export interface FriendlyError {
  summary: string;
  detail: string;
}

export interface UiChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  attachments?: string[];
  toolSteps?: ToolStep[];
}

export interface StoredChatThread {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: UiChatMessage[];
}

export interface ChatThreadSummary {
  id: string;
  title: string;
  preview: string;
  updatedAt: number;
  messageCount: number;
}

export interface TimerUpdatePayload {
  id: number;
  label: string;
  remaining_secs: number;
  done: boolean;
}
