import { useCallback, useMemo, useState } from 'react';
import { ApiError, createChatCompletion } from '../api/client';
import type {
  ApiChatMessage,
  ChatCompletionRequest,
  ChatSettings,
  UIMessage,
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
  const [error, setError] = useState<ApiError | null>(null);
  const [lastFailedInput, setLastFailedInput] = useState<string | null>(null);
  const [settings, setSettings] = useState<ChatSettings>(DEFAULT_SETTINGS);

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

  const sendMessage = useCallback(
    async (content: string) => {
      const trimmed = content.trim();
      if (!trimmed || isLoading) {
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
      await executeCompletion(newHistory);
    },
    [messages, isLoading, executeCompletion],
  );

  const retryLastMessage = useCallback(async () => {
    if (isLoading) {
      return;
    }

    if (messages.length > 0 && messages[messages.length - 1].role === 'user') {
      await executeCompletion(messages);
      return;
    }

    if (lastFailedInput) {
      await sendMessage(lastFailedInput);
    }
  }, [isLoading, messages, lastFailedInput, executeCompletion, sendMessage]);

  const clearChat = useCallback(() => {
    setMessages([]);
    setError(null);
    setLastFailedInput(null);
  }, []);

  const dismissError = useCallback(() => {
    setError(null);
  }, []);

  const updateSettings = useCallback((partial: Partial<ChatSettings>) => {
    setSettings((prev) => ({ ...prev, ...partial }));
  }, []);

  return {
    messages,
    isLoading,
    error,
    lastFailedInput,
    settings,
    totalTokensUsed,
    activeModel,
    sendMessage,
    retryLastMessage,
    clearChat,
    dismissError,
    updateSettings,
  };
}
