import { useCallback, useEffect, useRef, useState } from 'react';
import { checkHealth } from './api/client';
import { AuthModal } from './components/Auth/AuthModal';
import { Header } from './components/Header';
import { SettingsPanel } from './components/SettingsPanel';
import { MessageList } from './components/MessageList';
import { ErrorBanner } from './components/ErrorBanner';
import { ChatInput } from './components/ChatInput';
import { ConversationList } from './components/Sidebar/ConversationList';
import { DocumentManagerModal } from './components/Documents/DocumentManagerModal';
import { ChunkViewerModal } from './components/Documents/ChunkViewerModal';
import { CreateWorkspaceModal } from './components/Workspaces/CreateWorkspaceModal';
import { useAuth } from './context/useAuth';
import { useChat } from './hooks/useChat';
import { DEFAULT_CHUNK_PAGE_SIZE, useDocuments } from './hooks/useDocuments';

export default function App() {
  const {
    isAuthenticated,
    sessionExpiredMessage,
    clearSessionExpiredMessage,
  } = useAuth();
  const {
    messages,
    isLoading,
    isStreaming,
    isLoadingConversations,
    isLoadingConversation,
    error,
    settings,
    searchMode,
    setSearchMode,
    workspaces,
    selectedWorkspaceId,
    setSelectedWorkspaceId,
    createWorkspace,
    refreshWorkspaces,
    conversations,
    activeConversationId,
    refreshConversations,
    loadConversation,
    startNewChat,
    renameConversation,
    removeConversation,
    totalTokensUsed,
    activeModel,
    sendMessage,
    stopGeneration,
    retryLastMessage,
    clearChat,
    resetSessionData,
    dismissError,
    updateSettings,
  } = useChat();

  const [healthStatus, setHealthStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isDocumentsOpen, setIsDocumentsOpen] = useState(false);
  const [isAuthModalOpen, setIsAuthModalOpen] = useState(false);
  const [isCreateWorkspaceOpen, setIsCreateWorkspaceOpen] = useState(false);

  const selectedWorkspaceIdRef = useRef(selectedWorkspaceId);
  const wasAuthenticatedRef = useRef(isAuthenticated);
  const hasLoadedAuthenticatedDataRef = useRef(false);

  const {
    documents,
    isLoading: isLoadingDocuments,
    isUploading: isUploadingDocuments,
    uploadProgress,
    duplicateConflict,
    deletingDocumentId,
    deletedDocumentIds,
    error: documentsError,
    inspectedDocumentId,
    highlightedChunkIndex,
    chunksData,
    isLoadingChunks,
    chunksError,
    refreshDocuments,
    uploadFiles,
    replaceDuplicateUpload,
    dismissDuplicateConflict,
    removeDocument,
    inspectChunks,
    inspectCitation,
    closeChunkViewer,
    clearError: clearDocumentsError,
    clearChunksError,
  } = useDocuments(selectedWorkspaceId);

  const selectedWorkspace = workspaces.find((ws) => ws.id === selectedWorkspaceId);

  const fetchHealthStatus = useCallback(async (): Promise<'online' | 'offline'> => {
    try {
      const res = await checkHealth();
      return res && (res.status === 'healthy' || res.status === 'ok') ? 'online' : 'offline';
    } catch {
      return 'offline';
    }
  }, []);

  const performHealthCheck = useCallback(async () => {
    setHealthStatus('checking');
    const nextStatus = await fetchHealthStatus();
    setHealthStatus(nextStatus);
  }, [fetchHealthStatus]);

  useEffect(() => {
    selectedWorkspaceIdRef.current = selectedWorkspaceId;
  }, [selectedWorkspaceId]);

  useEffect(() => {
    let active = true;
    void fetchHealthStatus().then((nextStatus) => {
      if (active) {
        setHealthStatus(nextStatus);
      }
    });
    return () => {
      active = false;
    };
  }, [fetchHealthStatus]);

  useEffect(() => {
    if (healthStatus === 'online' && isAuthenticated) {
      if (!hasLoadedAuthenticatedDataRef.current) {
        hasLoadedAuthenticatedDataRef.current = true;
        void refreshWorkspaces();
        void refreshConversations(selectedWorkspaceIdRef.current || undefined);
      }
    } else if (!isAuthenticated) {
      hasLoadedAuthenticatedDataRef.current = false;
    }
  }, [healthStatus, isAuthenticated, refreshWorkspaces, refreshConversations]);

  useEffect(() => {
    if (wasAuthenticatedRef.current && !isAuthenticated) {
      resetSessionData();
      setIsDocumentsOpen(false);
      setIsCreateWorkspaceOpen(false);
    }
    wasAuthenticatedRef.current = isAuthenticated;
  }, [isAuthenticated, resetSessionData]);

  return (
    <div className="h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-indigo-500 selection:text-white overflow-hidden">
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
        onOpenCreateWorkspace={() => {
          if (!isAuthenticated) {
            setIsAuthModalOpen(true);
            return;
          }
          setIsCreateWorkspaceOpen(true);
        }}
        searchMode={searchMode}
        onSelectSearchMode={setSearchMode}
        documentCount={documents.length}
        onOpenDocuments={() => setIsDocumentsOpen(true)}
        isStreaming={isStreaming}
        isSidebarOpen={isSidebarOpen}
        onToggleSidebar={() => setIsSidebarOpen((prev) => !prev)}
        onOpenAuthModal={() => setIsAuthModalOpen(true)}
      />

      <SettingsPanel
        isOpen={isSettingsOpen}
        settings={settings}
        onUpdateSettings={updateSettings}
      />

      <div className="flex-1 flex min-h-0 overflow-hidden">
        <ConversationList
          conversations={conversations}
          activeConversationId={activeConversationId}
          isLoading={isLoadingConversations}
          isOpen={isSidebarOpen}
          disabled={isStreaming}
          onToggleOpen={() => setIsSidebarOpen(false)}
          onSelectConversation={(id) => void loadConversation(id)}
          onNewChat={startNewChat}
          onRenameConversation={renameConversation}
          onDeleteConversation={removeConversation}
        />

        <main className="flex-1 flex flex-col min-w-0 min-h-0">
          <MessageList
            messages={messages}
            isLoading={isLoading}
            isLoadingConversation={isLoadingConversation}
            removedDocumentIds={deletedDocumentIds}
            onInspectCitation={(source) =>
              inspectCitation(source.document_id, {
                limit: DEFAULT_CHUNK_PAGE_SIZE,
                targetChunkIndex: source.chunk_index,
              })
            }
          />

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
        </main>
      </div>

      <DocumentManagerModal
        isOpen={isDocumentsOpen && Boolean(selectedWorkspaceId)}
        workspaceName={selectedWorkspace?.name}
        documents={documents}
        isLoading={isLoadingDocuments}
        isUploading={isUploadingDocuments}
        uploadProgress={uploadProgress}
        duplicateConflict={duplicateConflict}
        onReplaceDuplicate={replaceDuplicateUpload}
        onDismissDuplicateConflict={dismissDuplicateConflict}
        deletingDocumentId={deletingDocumentId}
        error={documentsError}
        inspectedDocumentId={inspectedDocumentId}
        highlightedChunkIndex={highlightedChunkIndex}
        chunksData={chunksData}
        isLoadingChunks={isLoadingChunks}
        chunksError={chunksError}
        onClose={() => {
          closeChunkViewer();
          clearDocumentsError();
          setIsDocumentsOpen(false);
        }}
        onRefresh={() => void refreshDocuments()}
        onUploadFiles={uploadFiles}
        onDeleteDocument={removeDocument}
        onInspectChunks={inspectChunks}
        onCloseChunkViewer={closeChunkViewer}
        onClearError={clearDocumentsError}
        onClearChunksError={clearChunksError}
      />

      {!(isDocumentsOpen && Boolean(selectedWorkspaceId)) && (
        <ChunkViewerModal
          isOpen={inspectedDocumentId !== null}
          chunksData={chunksData}
          targetChunkIndex={highlightedChunkIndex}
          isLoading={isLoadingChunks}
          error={chunksError}
          onClose={closeChunkViewer}
          onClearError={clearChunksError}
          onPageChange={(nextOffset) => {
            if (inspectedDocumentId) {
              void inspectChunks(
                inspectedDocumentId,
                chunksData?.limit ?? DEFAULT_CHUNK_PAGE_SIZE,
                nextOffset,
              );
            }
          }}
        />
      )}

      <AuthModal
        isOpen={isAuthModalOpen || Boolean(sessionExpiredMessage)}
        onClose={() => {
          setIsAuthModalOpen(false);
          clearSessionExpiredMessage();
        }}
      />

      <CreateWorkspaceModal
        isOpen={isCreateWorkspaceOpen}
        onClose={() => setIsCreateWorkspaceOpen(false)}
        onCreateWorkspace={async (name, description) => {
          const created = await createWorkspace(name, description);
          setSelectedWorkspaceId(created.id);
        }}
      />
    </div>
  );
}
