import { ChatView } from "./components/ChatView";
import { ModelSetupCard } from "./components/ModelSetupCard";
import { useLocalAi } from "./hooks/useLocalAi";
import "./styles.css";

export default function App() {
  const ai = useLocalAi();

  if (ai.loadingInit) {
    return <div className="loading-screen">Opening your assistant...</div>;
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
      threads={ai.threads}
      activeThreadId={ai.activeThreadId}
      messages={ai.messages}
      isStreaming={ai.isStreaming}
      error={ai.error}
      tasks={ai.tasks}
      notes={ai.notes}
      timers={ai.timers}
      onSend={ai.sendMessage}
      onStop={ai.stopGeneration}
      onNewChat={ai.startNewChat}
      onSelectThread={ai.selectThread}
      onRenameThread={ai.renameThread}
      onDeleteThread={ai.deleteThread}
      onReconnect={ai.reconnectAssistant}
      onToggleOnlineTools={ai.toggleOnlineTools}
      onDismissError={ai.dismissError}
      onAddTask={ai.addTaskManual}
      onToggleTask={ai.toggleTaskManual}
      onDeleteTask={ai.deleteTaskManual}
      onClearCompletedTasks={ai.clearCompletedTasks}
      onAddNote={ai.addNoteManual}
      onDeleteNote={ai.deleteNoteManual}
      onDismissTimer={ai.dismissTimer}
    />
  );
}
