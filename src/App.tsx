import { ChatView } from "./components/ChatView";
import { ModelSetupCard } from "./components/ModelSetupCard";
import { useLocalAi } from "./hooks/useLocalAi";
import "./styles.css";

export default function App() {
  const ai = useLocalAi();

  if (ai.loadingInit) {
    return <div className="loading-screen">Checking local AI model...</div>;
  }

  if (!ai.modelReady) {
    return (
      <ModelSetupCard
        displayName={ai.displayName}
        downloadedBytes={ai.downloadedBytes}
        totalBytes={ai.totalBytes}
        speedBps={ai.speedBps}
        downloadStatus={ai.downloadStatus}
        isDownloading={ai.isDownloading}
        error={ai.error}
        onStartOrResume={ai.startOrResumeDownload}
        onPause={ai.pauseDownload}
      />
    );
  }

  return (
    <ChatView
      displayName={ai.displayName}
      serverStatus={ai.serverStatus}
      port={ai.port}
      messages={ai.messages}
      isStreaming={ai.isStreaming}
      error={ai.error}
      onSend={ai.sendMessage}
      onStop={ai.stopGeneration}
      onClear={ai.clearChat}
      onWakeServer={ai.wakeServer}
      onDismissError={ai.dismissError}
    />
  );
}
