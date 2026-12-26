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
  if (secs < 60) return `~${secs}s left`;
  const mins = Math.ceil(secs / 60);
  return `~${mins} min left`;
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
    <div className="craft-root">
      <div className="ambient-glow" aria-hidden="true" />

      <div className="setup-shell">
        <div className="setup-card">
          <div className="brand-logo-row">
            <span className="craft-logo-box" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <circle cx="8.2" cy="12" r="4.2" fill="white" />
                <circle cx="15.8" cy="12" r="4.2" fill="white" />
              </svg>
            </span>
            <span className="craft-brand-text">CraftGPT</span>
          </div>

          <h1>Set up your private assistant</h1>
          <p className="muted">
            Download the offline assistant engine ({formatSize(totalBytes)}) once. Everything runs
            locally on your computer with zero subscriptions.
          </p>

          {(isDownloading || hasPartial || downloadStatus === "verifying") && (
            <div className="progress-box">
              <div className="progress-meta">
                <span>
                  {downloadStatus === "verifying"
                    ? "Finishing setup and verifying files..."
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
              <button className="btn-dark btn-full" onClick={onStartOrResume}>
                {hasPartial ? `Continue Setup (${pct}%)` : error ? "Try Again" : "Download & Start"}
              </button>
            ) : (
              <button
                className="btn-pill btn-full"
                onClick={onPause}
                disabled={downloadStatus === "verifying"}
              >
                Pause Download
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
