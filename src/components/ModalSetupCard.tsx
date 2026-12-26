import { useState } from "react";
import type { FriendlyError } from "../types";

interface Props {
  downloadedBytes: number;
  totalBytes: number;
  speedBps: number;
  downloadStatus: string;
  isDownloading: boolean;
  error: FriendlyError | null;
  onStartOrResume: () => void;
  onPause: () => void;
}

function formatSize(bytes: number): string {
  if (bytes <= 0) return "0 MB";
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(1)} GB`;
  return `${Math.round(bytes / (1024 * 1024))} MB`;
}

function formatEta(remainingBytes: number, speedBps: number): string | null {
  if (speedBps <= 0 || remainingBytes <= 0) return null;
  const secs = Math.ceil(remainingBytes / speedBps);
  if (secs < 60) return `About ${secs}s left`;
  const mins = Math.ceil(secs / 60);
  return `About ${mins} min left`;
}

export function ModelSetupCard({
  downloadedBytes,
  totalBytes,
  speedBps,
  downloadStatus,
  isDownloading,
  error,
  onStartOrResume,
  onPause,
}: Props) {
  const [showTechDetail, setShowTechDetail] = useState(false);

  const pct =
    totalBytes > 0 ? Math.min(100, Math.round((downloadedBytes / totalBytes) * 100)) : 0;
  const hasPartial = downloadedBytes > 0 && downloadedBytes < totalBytes;
  const eta = isDownloading ? formatEta(totalBytes - downloadedBytes, speedBps) : null;

  return (
    <div className="setup-shell">
      <div className="setup-card">
        <span className="pill">One-Time Setup</span>
        <h1>Welcome to your Personal Assistant</h1>
        <p className="muted">
          Download the offline assistant pack ({formatSize(totalBytes)}) once to get started. After
          setup, your chats, notes, and calculations run privately right on your computer.
        </p>

        <div className="benefit-list">
          <div className="benefit-item">
            <strong>Private by design</strong>
            <span>Your conversations and saved notes stay on your computer.</span>
          </div>
          <div className="benefit-item">
            <strong>Works offline</strong>
            <span>Everyday writing, date &amp; time, math, and reminders work without Wi-Fi.</span>
          </div>
          <div className="benefit-item">
            <strong>Gentle on battery &amp; memory</strong>
            <span>Automatically rests in the background when you aren't chatting.</span>
          </div>
        </div>

        {(isDownloading || hasPartial || downloadStatus === "verifying") && (
          <div className="progress-box">
            <div className="progress-meta">
              <span>
                {downloadStatus === "verifying"
                  ? "Finishing setup and checking files..."
                  : `${formatSize(downloadedBytes)} of ${formatSize(totalBytes)} (${pct}%)`}
              </span>
              <span>
                {eta
                  ? eta
                  : isDownloading && speedBps > 0
                  ? `${(speedBps / (1024 * 1024)).toFixed(1)} MB/s`
                  : ""}
              </span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${pct}%` }} />
            </div>
          </div>
        )}

        {error && (
          <div className="error-banner">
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
        )}

        <div className="actions">
          {!isDownloading ? (
            <button className="btn-primary btn-full" onClick={onStartOrResume}>
              {hasPartial
                ? `Continue Setup (${pct}%)`
                : error
                ? "Try Again"
                : "Set Up Assistant"}
            </button>
          ) : (
            <button
              className="btn-secondary btn-full"
              onClick={onPause}
              disabled={downloadStatus === "verifying"}
            >
              Pause Download
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
