interface Props {
  displayName: string;
  downloadedBytes: number;
  totalBytes: number;
  speedBps: number;
  downloadStatus: string;
  isDownloading: boolean;
  error: string | null;
  onStartOrResume: () => void;
  onPause: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 MB";
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ModelSetupCard({
  displayName,
  downloadedBytes,
  totalBytes,
  speedBps,
  downloadStatus,
  isDownloading,
  error,
  onStartOrResume,
  onPause,
}: Props) {
  const pct =
    totalBytes > 0 ? Math.min(100, Math.round((downloadedBytes / totalBytes) * 100)) : 0;
  const hasPartial = downloadedBytes > 0 && downloadedBytes < totalBytes;

  return (
    <div className="setup-shell">
      <div className="setup-card">
        <span className="pill">First-Time Local Setup</span>
        <h1>Download {displayName}</h1>
        <p className="muted">
          Everything runs privately on your device. Download the verified model once (~
          {formatBytes(totalBytes)}) and your local AI server starts automatically.
        </p>

        {(isDownloading || hasPartial || downloadStatus === "verifying") && (
          <div className="progress-box">
            <div className="progress-meta">
              <span>
                {downloadStatus === "verifying"
                  ? "Verifying SHA-256 integrity..."
                  : `${formatBytes(downloadedBytes)} / ${formatBytes(totalBytes)} (${pct}%)`}
              </span>
              {isDownloading && speedBps > 0 && (
                <span>{(speedBps / (1024 * 1024)).toFixed(1)} MB/s</span>
              )}
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${pct}%` }} />
            </div>
          </div>
        )}

        {error && <div className="error-banner">{error}</div>}

        <div className="actions">
          {!isDownloading ? (
            <button className="btn-primary" onClick={onStartOrResume}>
              {hasPartial ? `Resume Download (${pct}%)` : error ? "Retry Download" : "Download Model"}
            </button>
          ) : (
            <button
              className="btn-secondary"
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
