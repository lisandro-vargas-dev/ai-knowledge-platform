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
    error,
    settings,
    totalTokensUsed,
    activeModel,
    sendMessage,
    retryLastMessage,
    clearChat,
    dismissError,
    updateSettings,
  } = useChat();

  const [healthStatus, setHealthStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);

  const performHealthCheck = useCallback(async () => {
    setHealthStatus('checking');
    try {
      const res = await checkHealth();
      if (res && res.status === 'ok') {
        setHealthStatus('online');
      } else {
        setHealthStatus('offline');
      }
    } catch {
      setHealthStatus('offline');
    }
  }, []);

  useEffect(() => {
    performHealthCheck();
  }, [performHealthCheck]);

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

      <ChatInput onSendMessage={sendMessage} isLoading={isLoading} />
    </div>
  );
}
