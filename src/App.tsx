import { ChatView } from "./components/ChatView";
import { ModelSetupCard } from "./components/ModelSetupCard";
import { useLocalAi } from "./hooks/useLocalAi";
import "./styles.css";

export default function App() {
  const ai = useLocalAi();

  if (ai.loadingInit) {
    return (
      <div className="craft-root">
        <div className="ambient-glow" aria-hidden="true" />
        <div className="loading-screen">Opening CraftGPT...</div>
      </div>
    );
  }

  if (!ai.modelReady) {
    return (
      <ModelSetupCard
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
      serverStatus={ai.serverStatus}
      allowOnlineTools={ai.allowOnlineTools}
      assistantMode={ai.assistantMode}
      onSelectMode={ai.setAssistantMode}
      language={ai.language}
      onSelectLanguage={ai.setLanguage}
      userName={ai.userName}
      onSaveUserName={ai.saveUserProfile}
      threads={ai.threads}
      activeThreadId={ai.activeThreadId}
      messages={ai.messages}
      isStreaming={ai.isStreaming}
      error={ai.error}
      timers={ai.timers}
      onSend={ai.sendMessage}
      onStop={ai.stopGeneration}
      onNewChat={ai.startNewChat}
      onSelectThread={ai.selectThread}
      onRenameThread={ai.renameThread}
      onDeleteThread={ai.deleteThread}
      onReconnect={ai.reconnectAssistant}
      onToggleOnlineTools={ai.toggleOnlineTools}
      onDismissTimer={ai.dismissTimer}
      onReportError={ai.reportClientError}
      onDismissError={ai.dismissError}
    />
  );
}
