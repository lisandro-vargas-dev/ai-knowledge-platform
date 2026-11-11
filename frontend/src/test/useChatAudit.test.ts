import { act, renderHook, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import * as apiClient from '../api/client';
import { useChat } from '../hooks/useChat';
import * as conversationApi from '../services/conversationApi';
import type { StreamRAGOptions } from '../types/chat';

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>();
  return {
    ...actual,
    createChatCompletion: vi.fn(),
    listWorkspaces: vi.fn(),
    streamRAGResponse: vi.fn(),
  };
});

vi.mock('../services/conversationApi', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../services/conversationApi')>();
  return {
    ...actual,
    listConversations: vi.fn(),
    getConversation: vi.fn(),
    updateConversation: vi.fn(),
    deleteConversation: vi.fn(),
  };
});

describe('useChat Audit Hardening — Workspace Switching & Stream Cancellation', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    vi.mocked(conversationApi.listConversations).mockResolvedValue([]);
  });

  it('aborts active stream and clears messages when switching workspaces even when activeConversationId is null', async () => {
    let capturedSignal: AbortSignal | undefined;
    let resolveStream: () => void = () => {};

    vi.mocked(apiClient.streamRAGResponse).mockImplementationOnce(
      async (_wsId, _q, options) => {
        capturedSignal = options?.signal;
        options?.onToken?.('In-flight ws-a token');
        await new Promise<void>((resolve) => {
          resolveStream = resolve;
          options?.signal?.addEventListener('abort', () => resolve(), { once: true });
        });
      },
    );

    const { result } = renderHook(() => useChat());

    act(() => {
      result.current.setSelectedWorkspaceId('ws-a');
    });

    let sendPromise!: Promise<void>;
    act(() => {
      sendPromise = result.current.sendMessage('Query in workspace A');
    });

    await waitFor(() => {
      expect(result.current.isStreaming).toBe(true);
      expect(result.current.activeConversationId).toBeNull();
    });
    expect(result.current.messages).toHaveLength(2);

    // Switch to ws-b while stream is in flight and before conversationId arrived
    act(() => {
      result.current.setSelectedWorkspaceId('ws-b');
    });

    expect(capturedSignal?.aborted).toBe(true);
    expect(result.current.selectedWorkspaceId).toBe('ws-b');
    expect(result.current.activeConversationId).toBeNull();
    expect(result.current.messages).toEqual([]);
    expect(result.current.isStreaming).toBe(false);

    act(() => {
      resolveStream();
    });
    await act(async () => {
      await sendPromise;
    });

    expect(result.current.messages).toEqual([]);
    expect(conversationApi.listConversations).toHaveBeenCalledWith('ws-b');
  });

  it('aborts active stream immediately on thread switch and prevents late tokens or finally from clobbering new state', async () => {
    let stream1Options: StreamRAGOptions | undefined;
    let resolveStream1: () => void = () => {};

    vi.mocked(apiClient.streamRAGResponse)
      .mockImplementationOnce(async (_wsId, _q, options) => {
        stream1Options = options;
        options?.onToken?.('Stream 1 partial');
        await new Promise<void>((resolve) => {
          resolveStream1 = resolve;
        });
      })
      .mockImplementationOnce(async () => {
        await new Promise<void>(() => {});
      });

    vi.mocked(conversationApi.getConversation).mockResolvedValueOnce({
      id: 'conv-2',
      workspace_id: 'ws-2',
      title: 'Target Thread',
      created_at: '2026-11-10T10:00:00Z',
      updated_at: '2026-11-10T10:00:00Z',
      messages: [
        {
          id: 'm1',
          conversation_id: 'conv-2',
          role: 'user',
          content: 'Historical prompt',
          citations: null,
          created_at: '2026-11-10T10:00:00Z',
        },
        {
          id: 'm2',
          conversation_id: 'conv-2',
          role: 'assistant',
          content: 'Historical answer',
          citations: null,
          created_at: '2026-11-10T10:01:00Z',
        },
      ],
    });

    const { result } = renderHook(() => useChat());
    act(() => {
      result.current.setSelectedWorkspaceId('ws-1');
    });

    let stream1Promise!: Promise<void>;
    act(() => {
      stream1Promise = result.current.sendMessage('First stream');
    });

    await waitFor(() => {
      expect(result.current.isStreaming).toBe(true);
    });

    // Switch conversation mid-stream
    await act(async () => {
      await result.current.loadConversation('conv-2');
    });

    expect(stream1Options?.signal?.aborted).toBe(true);
    expect(result.current.activeConversationId).toBe('conv-2');
    expect(result.current.selectedWorkspaceId).toBe('ws-2');
    expect(result.current.messages.map((m) => m.content)).toEqual([
      'Historical prompt',
      'Historical answer',
    ]);

    // Late tokens from aborted stream 1 must be ignored
    act(() => {
      stream1Options?.onToken?.('BLEEDING TOKEN');
      stream1Options?.onDone?.({ finish_reason: 'stop' });
    });
    expect(result.current.messages.map((m) => m.content)).toEqual([
      'Historical prompt',
      'Historical answer',
    ]);

    // Start a second stream on conv-2 BEFORE stream 1's promise finishes settling
    act(() => {
      void result.current.sendMessage('Second stream');
    });
    await waitFor(() => {
      expect(result.current.isStreaming).toBe(true);
    });

    // Now settle stream 1 — its finally block must NOT clobber stream 2's isStreaming
    act(() => {
      resolveStream1();
    });
    await act(async () => {
      await stream1Promise;
    });

    expect(result.current.isStreaming).toBe(true);
    expect(result.current.isLoading).toBe(true);
  });

  it('ignores stale loadConversation response if user clicked startNewChat before it resolved', async () => {
    let resolveSlowGet: (value: any) => void = () => {};
    vi.mocked(conversationApi.getConversation).mockReturnValueOnce(
      new Promise((resolve) => {
        resolveSlowGet = resolve;
      }),
    );

    const { result } = renderHook(() => useChat());

    let loadPromise!: Promise<void>;
    act(() => {
      loadPromise = result.current.loadConversation('conv-slow');
    });
    expect(result.current.isLoadingConversation).toBe(true);

    // User immediately clicks New Chat
    act(() => {
      result.current.startNewChat();
    });
    expect(result.current.isLoadingConversation).toBe(false);

    // Slow conversation fetch resolves afterwards -> must be ignored
    await act(async () => {
      resolveSlowGet({
        id: 'conv-slow',
        workspace_id: 'ws-1',
        title: 'Slow Thread',
        created_at: '2026-11-10T10:00:00Z',
        updated_at: '2026-11-10T10:00:00Z',
        messages: [
          {
            id: 'm1',
            conversation_id: 'conv-slow',
            role: 'user',
            content: 'Stale message',
            citations: null,
            created_at: '2026-11-10T10:00:00Z',
          },
        ],
      });
      await loadPromise;
    });

    expect(result.current.activeConversationId).toBeNull();
    expect(result.current.messages).toEqual([]);
  });
});
