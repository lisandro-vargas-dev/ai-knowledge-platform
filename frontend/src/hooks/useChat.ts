import { useCallback, useMemo, useRef, useState } from 'react';
import {
  ApiError,
  createChatCompletion,
  listWorkspaces,
  streamRAGResponse,
} from '../api/client';
import type {
  ApiChatMessage,
  ChatCompletionRequest,
  ChatSettings,
  UIMessage,
  WorkspaceItem,
} from '../types/chat';

const DEFAULT_SETTINGS: ChatSettings = {
  systemPrompt: 'You are a helpful, accurate AI assistant.',
  model: '',
  temperature: 0.7,
  maxTokens: 1024,
};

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
  const abortControllerRef = useRef<AbortController | null>(null);

  const totalTokensUsed = useMemo(() => {
    return messages.reduce((acc, msg) => acc + (msg.usage?.total_tokens ?? 0), 0);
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
    try {
      const response = await listWorkspaces();
      if (response && Array.isArray(response.items)) {
        setWorkspaces(response.items);
      }
    } catch {
      // Keep current workspace list if backend is offline or unavailable.
    }
  }, []);

  const stopGeneration = useCallback(() => {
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

  const executeCompletion = useCallback(
    async (history: UIMessage[]) => {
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
        setIsLoading(false);
      }
    },
    [settings],
  );

  const executeRAGStream = useCallback(
    async (history: UIMessage[], question: string, workspaceId: string) => {
      const assistantId = generateId();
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

      try {
        await streamRAGResponse(workspaceId, question, {
          model: settings.model.trim() || undefined,
          temperature: settings.temperature,
          max_tokens: settings.maxTokens >= 1 ? settings.maxTokens : 1024,
          signal: controller.signal,
          onSources: (sources) => {
            if (controller.signal.aborted) {
              return;
            }
            setMessages((prev) =>
              prev.map((msg) => (msg.id === assistantId ? { ...msg, sources } : msg)),
            );
          },
          onToken: (token) => {
            if (controller.signal.aborted) {
              return;
            }
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantId ? { ...msg, content: msg.content + token } : msg,
              ),
            );
          },
          onDone: () => {
            if (controller.signal.aborted) {
              return;
            }
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantId ? { ...msg, isStreaming: false } : msg,
              ),
            );
            setLastFailedInput(null);
          },
          onError: (errMessage) => {
            if (controller.signal.aborted) {
              return;
            }
            streamErrored = true;
            setError(new ApiError(502, errMessage, null, true));
            setLastFailedInput(question);
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantId ? { ...msg, isStreaming: false } : msg,
              ),
            );
          },
        });

        if (!controller.signal.aborted && !streamErrored) {
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantId && msg.isStreaming
                ? { ...msg, isStreaming: false }
                : msg,
            ),
          );
        }
      } catch (err) {
        if (controller.signal.aborted) {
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
        }
        setIsStreaming(false);
        setIsLoading(false);
      }
    },
    [settings],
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
    stopGeneration();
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

  return {
    messages,
    isLoading,
    isStreaming,
    error,
    lastFailedInput,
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
  };
}
