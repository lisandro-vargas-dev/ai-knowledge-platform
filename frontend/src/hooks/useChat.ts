import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ApiError,
  createChatCompletion,
  createWorkspace as apiCreateWorkspace,
  listWorkspaces,
  streamRAGResponse,
} from '../api/client';
import {
  deleteConversation as apiDeleteConversation,
  getConversation as apiGetConversation,
  listConversations as apiListConversations,
  updateConversation as apiUpdateConversation,
} from '../services/conversationApi';
import type {
  ApiChatMessage,
  ChatCompletionRequest,
  ChatSettings,
  SearchMode,
  UIMessage,
  WorkspaceItem,
} from '../types/chat';
import type { Conversation } from '../types/conversation';

const DEFAULT_SETTINGS: ChatSettings = {
  systemPrompt: 'You are a helpful, accurate AI assistant.',
  model: '',
  temperature: 0.7,
  maxTokens: 1024,
};

const SEARCH_MODE_STORAGE_KEY = 'ai_knowledge_platform_search_mode';
const DEFAULT_SEARCH_MODE: SearchMode = 'hybrid';

function isSearchMode(value: unknown): value is SearchMode {
  return value === 'hybrid' || value === 'semantic' || value === 'lexical';
}

function readStoredSearchMode(): SearchMode {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      const stored = window.localStorage.getItem(SEARCH_MODE_STORAGE_KEY);
      if (isSearchMode(stored)) {
        return stored;
      }
    }
  } catch {
    // Ignore storage read errors in restricted environments.
  }
  return DEFAULT_SEARCH_MODE;
}

function generateId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `msg-${Date.now()}-${Math.random().toString(36).substring(2, 9)}`;
}

export function useChat() {
  const [messages, setMessages] = useState<UIMessage[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [error, setError] = useState<ApiError | null>(null);
  const [lastFailedInput, setLastFailedInput] = useState<string | null>(null);
  const [settings, setSettings] = useState<ChatSettings>(DEFAULT_SETTINGS);
  const [workspaces, setWorkspaces] = useState<WorkspaceItem[]>([]);
  const [selectedWorkspaceId, setSelectedWorkspaceId] = useState<string>('');
  const [searchMode, setSearchModeState] = useState<SearchMode>(() => readStoredSearchMode());
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [isLoadingConversations, setIsLoadingConversations] = useState<boolean>(false);
  const [isLoadingConversation, setIsLoadingConversation] = useState<boolean>(false);
  const abortControllerRef = useRef<AbortController | null>(null);
  const getConversationAbortRef = useRef<AbortController | null>(null);
  const selectedWorkspaceIdRef = useRef<string>(selectedWorkspaceId);
  const executionSeqRef = useRef<number>(0);
  const conversationLoadSeqRef = useRef<number>(0);
  const conversationsListSeqRef = useRef<number>(0);
  const workspacesListSeqRef = useRef<number>(0);

  useEffect(() => {
    selectedWorkspaceIdRef.current = selectedWorkspaceId;
  }, [selectedWorkspaceId]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
      getConversationAbortRef.current?.abort();
      getConversationAbortRef.current = null;
    };
  }, []);

  const totalTokensUsed = useMemo(() => {
    return messages.reduce(
      (acc, msg) => acc + (msg.usage?.total_tokens ?? msg.metrics?.total_tokens ?? 0),
      0,
    );
  }, [messages]);

  const activeModel = useMemo(() => {
    if (settings.model.trim()) {
      return settings.model.trim();
    }
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].model) {
        return messages[i].model as string;
      }
    }
    return null;
  }, [messages, settings.model]);

  const refreshWorkspaces = useCallback(async () => {
    const seq = ++workspacesListSeqRef.current;
    try {
      const response = await listWorkspaces();
      if (seq === workspacesListSeqRef.current && response && Array.isArray(response.items)) {
        setWorkspaces(response.items);
      }
    } catch {
      // Keep current workspace list if backend is offline or unavailable.
    }
  }, []);

  const refreshConversations = useCallback(async (workspaceId?: string) => {
    const seq = ++conversationsListSeqRef.current;
    setIsLoadingConversations(true);
    try {
      const items = await apiListConversations(workspaceId || undefined);
      if (seq === conversationsListSeqRef.current && Array.isArray(items)) {
        setConversations(items);
      }
    } catch {
      // Keep current conversation list if backend is offline or unavailable.
    } finally {
      if (seq === conversationsListSeqRef.current) {
        setIsLoadingConversations(false);
      }
    }
  }, []);

  const stopGeneration = useCallback(() => {
    executionSeqRef.current += 1;
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    setIsStreaming(false);
    setIsLoading(false);
    setMessages((prev) =>
      prev.map((msg) => (msg.isStreaming ? { ...msg, isStreaming: false } : msg)),
    );
  }, []);

  const startNewChat = useCallback(() => {
    conversationLoadSeqRef.current += 1;
    getConversationAbortRef.current?.abort();
    getConversationAbortRef.current = null;
    stopGeneration();
    setIsLoadingConversation(false);
    setMessages([]);
    setActiveConversationId(null);
    setError(null);
    setLastFailedInput(null);
  }, [stopGeneration]);

  const selectWorkspace = useCallback(
    (workspaceId: string) => {
      if (workspaceId !== selectedWorkspaceId) {
        selectedWorkspaceIdRef.current = workspaceId;
        conversationLoadSeqRef.current += 1;
        getConversationAbortRef.current?.abort();
        getConversationAbortRef.current = null;
        stopGeneration();
        setIsLoadingConversation(false);
        setMessages([]);
        setActiveConversationId(null);
        setError(null);
        setLastFailedInput(null);
      }
      setSelectedWorkspaceId(workspaceId);
      void refreshConversations(workspaceId || undefined);
    },
    [selectedWorkspaceId, stopGeneration, refreshConversations],
  );

  const createWorkspace = useCallback(
    async (name: string, description?: string | null): Promise<WorkspaceItem> => {
      const created = await apiCreateWorkspace({
        name: name.trim(),
        description: description?.trim() ? description.trim() : null,
      });
      setWorkspaces((prev) => [created, ...prev.filter((ws) => ws.id !== created.id)]);
      return created;
    },
    [],
  );

  const loadConversation = useCallback(
    async (conversationId: string) => {
      const seq = ++conversationLoadSeqRef.current;
      getConversationAbortRef.current?.abort();
      const controller = new AbortController();
      getConversationAbortRef.current = controller;
      stopGeneration();
      setIsLoadingConversation(true);
      setError(null);
      setLastFailedInput(null);

      try {
        const detail = await apiGetConversation(conversationId, controller.signal);
        if (controller.signal.aborted || seq !== conversationLoadSeqRef.current) {
          return;
        }
        setActiveConversationId(detail.id);
        const targetWorkspaceId = detail.workspace_id ?? '';
        if (targetWorkspaceId !== selectedWorkspaceId) {
          selectedWorkspaceIdRef.current = targetWorkspaceId;
          setSelectedWorkspaceId(targetWorkspaceId);
          void refreshConversations(targetWorkspaceId || undefined);
        }
        const hydratedMessages: UIMessage[] = detail.messages
          .filter((msg) => msg.role === 'user' || msg.role === 'assistant')
          .map((msg) => ({
            id: msg.id,
            role: msg.role === 'user' ? 'user' : 'assistant',
            content: msg.content,
            createdAt: msg.created_at,
            sources: msg.citations && msg.citations.length > 0 ? msg.citations : undefined,
            metrics: msg.metrics ?? undefined,
          }));
        setMessages(hydratedMessages);
      } catch (err) {
        if (
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === 'AbortError') ||
          seq !== conversationLoadSeqRef.current
        ) {
          return;
        }
        const apiErr =
          err instanceof ApiError
            ? err
            : new ApiError(0, 'Failed to load conversation', err instanceof Error ? err.message : String(err));
        setError(apiErr);
      } finally {
        if (getConversationAbortRef.current === controller) {
          getConversationAbortRef.current = null;
        }
        if (!controller.signal.aborted && seq === conversationLoadSeqRef.current) {
          setIsLoadingConversation(false);
        }
      }
    },
    [selectedWorkspaceId, stopGeneration, refreshConversations],
  );

  const renameConversation = useCallback(
    async (conversationId: string, title: string) => {
      const trimmed = title.trim();
      if (!trimmed) {
        return;
      }
      try {
        const updated = await apiUpdateConversation(conversationId, { title: trimmed });
        setConversations((prev) =>
          prev.map((conv) => (conv.id === conversationId ? updated : conv)),
        );
      } catch (err) {
        const apiErr =
          err instanceof ApiError
            ? err
            : new ApiError(0, 'Failed to rename conversation', err instanceof Error ? err.message : String(err));
        setError(apiErr);
      }
    },
    [],
  );

  const removeConversation = useCallback(
    async (conversationId: string) => {
      try {
        await apiDeleteConversation(conversationId);
        setConversations((prev) => prev.filter((conv) => conv.id !== conversationId));
        if (activeConversationId === conversationId) {
          startNewChat();
        }
      } catch (err) {
        const apiErr =
          err instanceof ApiError
            ? err
            : new ApiError(0, 'Failed to delete conversation', err instanceof Error ? err.message : String(err));
        setError(apiErr);
      }
    },
    [activeConversationId, startNewChat],
  );

  const executeCompletion = useCallback(
    async (history: UIMessage[]) => {
      const seq = ++executionSeqRef.current;
      const controller = new AbortController();
      abortControllerRef.current = controller;
      setIsLoading(true);
      setError(null);

      const apiMessages: ApiChatMessage[] = [];
      const trimmedSystem = settings.systemPrompt.trim();
      if (trimmedSystem) {
        apiMessages.push({ role: 'system', content: trimmedSystem });
      }

      for (const m of history) {
        apiMessages.push({ role: m.role, content: m.content });
      }

      const request: ChatCompletionRequest = {
        messages: apiMessages,
        model: settings.model.trim() || undefined,
        temperature: settings.temperature,
        max_tokens: settings.maxTokens >= 1 ? settings.maxTokens : 1024,
      };

      try {
        const response = await createChatCompletion(request);
        if (controller.signal.aborted || seq !== executionSeqRef.current) {
          return;
        }
        const assistantMessage: UIMessage = {
          id: generateId(),
          role: 'assistant',
          content: response.message,
          createdAt: new Date().toISOString(),
          model: response.model,
          usage: response.usage,
        };
        setMessages([...history, assistantMessage]);
        setLastFailedInput(null);
      } catch (err) {
        if (controller.signal.aborted || seq !== executionSeqRef.current) {
          return;
        }
        const apiErr =
          err instanceof ApiError
            ? err
            : new ApiError(0, 'Unexpected error', err instanceof Error ? err.message : String(err));
        setError(apiErr);
        const lastMsg = history[history.length - 1];
        if (lastMsg && lastMsg.role === 'user') {
          setLastFailedInput(lastMsg.content);
        }
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          setIsLoading(false);
        }
      }
    },
    [settings],
  );

  const executeRAGStream = useCallback(
    async (history: UIMessage[], question: string, workspaceId: string) => {
      const assistantId = generateId();
      const seq = ++executionSeqRef.current;
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setIsLoading(true);
      setIsStreaming(true);
      setError(null);

      const streamingPlaceholder: UIMessage = {
        id: assistantId,
        role: 'assistant',
        content: '',
        createdAt: new Date().toISOString(),
        model: settings.model.trim() || undefined,
        sources: [],
        isStreaming: true,
      };

      setMessages([...history, streamingPlaceholder]);

      let streamErrored = false;
      const isActiveExecution = () =>
        !controller.signal.aborted &&
        seq === executionSeqRef.current &&
        selectedWorkspaceIdRef.current === workspaceId;

      try {
        await streamRAGResponse(workspaceId, question, {
          conversation_id: activeConversationId ?? undefined,
          search_mode: searchMode,
          model: settings.model.trim() || undefined,
          temperature: settings.temperature,
          max_tokens: settings.maxTokens >= 1 ? settings.maxTokens : 1024,
          signal: controller.signal,
          onConversationId: (convId) => {
            if (!isActiveExecution()) {
              return;
            }
            setActiveConversationId(convId);
          },
          onSources: (sources) => {
            if (!isActiveExecution()) {
              return;
            }
            setMessages((prev) =>
              prev.map((msg) => (msg.id === assistantId ? { ...msg, sources } : msg)),
            );
          },
          onToken: (token) => {
            if (!isActiveExecution()) {
              return;
            }
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantId ? { ...msg, content: msg.content + token } : msg,
              ),
            );
          },
          onMetrics: (metrics) => {
            if (!isActiveExecution()) {
              return;
            }
            setMessages((prev) =>
              prev.map((msg) => (msg.id === assistantId ? { ...msg, metrics } : msg)),
            );
          },
          onDone: () => {
            if (!isActiveExecution()) {
              return;
            }
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantId ? { ...msg, isStreaming: false } : msg,
              ),
            );
            setLastFailedInput(null);
            void refreshConversations(workspaceId);
          },
          onError: (errMessage) => {
            if (!isActiveExecution()) {
              return;
            }
            streamErrored = true;
            setError(new ApiError(502, errMessage, null, true));
            setLastFailedInput(question);
            setMessages((prev) =>
              prev
                .filter(
                  (msg) =>
                    !(
                      msg.id === assistantId &&
                      !msg.content &&
                      (!msg.sources || msg.sources.length === 0)
                    ),
                )
                .map((msg) => (msg.id === assistantId ? { ...msg, isStreaming: false } : msg)),
            );
          },
        });

        if (isActiveExecution() && !streamErrored) {
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantId && msg.isStreaming
                ? { ...msg, isStreaming: false }
                : msg,
            ),
          );
        }
      } catch (err) {
        if (!isActiveExecution()) {
          return;
        }
        const apiErr =
          err instanceof ApiError
            ? err
            : new ApiError(0, 'Unexpected error', err instanceof Error ? err.message : String(err));
        setError(apiErr);
        setLastFailedInput(question);
        setMessages((prev) =>
          prev
            .filter(
              (msg) =>
                !(
                  msg.id === assistantId &&
                  !msg.content &&
                  (!msg.sources || msg.sources.length === 0)
                ),
            )
            .map((msg) => (msg.id === assistantId ? { ...msg, isStreaming: false } : msg)),
        );
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          setIsStreaming(false);
          setIsLoading(false);
        }
      }
    },
    [settings, searchMode, activeConversationId, refreshConversations],
  );

  const sendMessage = useCallback(
    async (content: string) => {
      const trimmed = content.trim();
      if (!trimmed || isLoading || isStreaming) {
        return;
      }

      const userMessage: UIMessage = {
        id: generateId(),
        role: 'user',
        content: trimmed,
        createdAt: new Date().toISOString(),
      };

      const newHistory = [...messages, userMessage];
      setMessages(newHistory);

      if (selectedWorkspaceId) {
        await executeRAGStream(newHistory, trimmed, selectedWorkspaceId);
      } else {
        await executeCompletion(newHistory);
      }
    },
    [messages, isLoading, isStreaming, selectedWorkspaceId, executeRAGStream, executeCompletion],
  );

  const retryLastMessage = useCallback(async () => {
    if (isLoading || isStreaming) {
      return;
    }

    if (messages.length > 0 && messages[messages.length - 1].role === 'user') {
      const lastUserMsg = messages[messages.length - 1];
      if (selectedWorkspaceId) {
        await executeRAGStream(messages, lastUserMsg.content, selectedWorkspaceId);
      } else {
        await executeCompletion(messages);
      }
      return;
    }

    if (
      selectedWorkspaceId &&
      messages.length >= 2 &&
      messages[messages.length - 1].role === 'assistant' &&
      messages[messages.length - 2].role === 'user' &&
      lastFailedInput
    ) {
      const historyWithoutFailedAssistant = messages.slice(0, -1);
      await executeRAGStream(
        historyWithoutFailedAssistant,
        lastFailedInput,
        selectedWorkspaceId,
      );
      return;
    }

    if (lastFailedInput) {
      await sendMessage(lastFailedInput);
    }
  }, [
    isLoading,
    isStreaming,
    messages,
    lastFailedInput,
    selectedWorkspaceId,
    executeRAGStream,
    executeCompletion,
    sendMessage,
  ]);

  const clearChat = useCallback(() => {
    startNewChat();
  }, [startNewChat]);

  const resetSessionData = useCallback(() => {
    selectedWorkspaceIdRef.current = '';
    conversationLoadSeqRef.current += 1;
    conversationsListSeqRef.current += 1;
    workspacesListSeqRef.current += 1;
    getConversationAbortRef.current?.abort();
    getConversationAbortRef.current = null;
    stopGeneration();
    setIsLoadingConversation(false);
    setIsLoadingConversations(false);
    setWorkspaces([]);
    setSelectedWorkspaceId('');
    setConversations([]);
    setActiveConversationId(null);
    setMessages([]);
    setError(null);
    setLastFailedInput(null);
  }, [stopGeneration]);

  const dismissError = useCallback(() => {
    setError(null);
  }, []);

  const updateSettings = useCallback((partial: Partial<ChatSettings>) => {
    setSettings((prev) => ({ ...prev, ...partial }));
  }, []);

  const setSearchMode = useCallback((mode: SearchMode) => {
    setSearchModeState(mode);
    try {
      if (typeof window !== 'undefined' && window.localStorage) {
        window.localStorage.setItem(SEARCH_MODE_STORAGE_KEY, mode);
      }
    } catch {
      // Ignore storage write errors in restricted environments.
    }
  }, []);

  return {
    messages,
    isLoading,
    isStreaming,
    isLoadingConversations,
    isLoadingConversation,
    error,
    lastFailedInput,
    settings,
    searchMode,
    setSearchMode,
    workspaces,
    selectedWorkspaceId,
    setSelectedWorkspaceId: selectWorkspace,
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
  };
}
