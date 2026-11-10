import { useCallback, useEffect, useState } from 'react';
import { checkHealth } from './api/client';
import { Header } from './components/Header';
import { SettingsPanel } from './components/SettingsPanel';
import { MessageList } from './components/MessageList';
import { ErrorBanner } from './components/ErrorBanner';
import { ChatInput } from './components/ChatInput';
import { useChat } from './hooks/useChat';

export default function App() {
  const {
    messages,
    isLoading,
    isStreaming,
    error,
    settings,
    workspaces,
    selectedWorkspaceId,
    setSelectedWorkspaceId,
    refreshWorkspaces,
    totalTokensUsed,
    activeModel,
    sendMessage,
    stopGeneration,
    retryLastMessage,
    clearChat,
    dismissError,
    updateSettings,
  } = useChat();

  const [healthStatus, setHealthStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);

  const fetchHealthStatus = useCallback(async (): Promise<'online' | 'offline'> => {
    try {
      const res = await checkHealth();
      return res && res.status === 'ok' ? 'online' : 'offline';
    } catch {
      return 'offline';
    }
  }, []);

  const performHealthCheck = useCallback(async () => {
    setHealthStatus('checking');
    const nextStatus = await fetchHealthStatus();
    setHealthStatus(nextStatus);
    if (nextStatus === 'online') {
      void refreshWorkspaces();
    }
  }, [fetchHealthStatus, refreshWorkspaces]);

  useEffect(() => {
    let active = true;
    void fetchHealthStatus().then((nextStatus) => {
      if (active) {
        setHealthStatus(nextStatus);
        if (nextStatus === 'online') {
          void refreshWorkspaces();
        }
      }
    });
    return () => {
      active = false;
    };
  }, [fetchHealthStatus, refreshWorkspaces]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-indigo-500 selection:text-white">
      <Header
        healthStatus={healthStatus}
        onRefreshHealth={performHealthCheck}
        activeModel={activeModel}
        totalTokensUsed={totalTokensUsed}
        isSettingsOpen={isSettingsOpen}
        onToggleSettings={() => setIsSettingsOpen((prev) => !prev)}
        onClearChat={clearChat}
        hasMessages={messages.length > 0}
        workspaces={workspaces}
        selectedWorkspaceId={selectedWorkspaceId}
        onSelectWorkspace={setSelectedWorkspaceId}
        isStreaming={isStreaming}
      />

      <SettingsPanel
        isOpen={isSettingsOpen}
        settings={settings}
        onUpdateSettings={updateSettings}
      />

      <MessageList messages={messages} isLoading={isLoading} />

      <ErrorBanner
        error={error}
        onRetry={retryLastMessage}
        onDismiss={dismissError}
        isRetrying={isLoading}
      />

      <ChatInput
        onSendMessage={sendMessage}
        isLoading={isLoading}
        isStreaming={isStreaming}
        onStopGeneration={stopGeneration}
      />
    </div>
  );
}
