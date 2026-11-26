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

  it('wires onMetrics during RAG stream and hydrates persisted metrics in loadConversation', async () => {
    const streamedMetrics = {
      dense_retrieval_ms: 10.0,
      lexical_retrieval_ms: 5.0,
      rerank_ms: 1.0,
      total_retrieval_ms: 16.5,
      ttft_ms: 30.0,
      llm_generation_ms: 100.0,
      total_duration_ms: 130.0,
      prompt_tokens: 80,
      completion_tokens: 20,
      total_tokens: 100,
      tokens_per_second: 200.0,
      chunks_retrieved: 2,
      search_mode: 'hybrid',
    };

    vi.mocked(apiClient.streamRAGResponse).mockImplementationOnce(
      async (_wsId, _q, options) => {
        options?.onConversationId?.('conv-metrics-1');
        options?.onToken?.('Answer text.');
        options?.onMetrics?.(streamedMetrics);
        options?.onDone?.({ finish_reason: 'stop' });
      },
    );

    const { result } = renderHook(() => useChat());
    act(() => {
      result.current.setSelectedWorkspaceId('ws-1');
    });

    await act(async () => {
      await result.current.sendMessage('Test telemetry');
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[1].metrics).toEqual(streamedMetrics);
    expect(result.current.totalTokensUsed).toBe(100);

    const historicalMetrics = { ...streamedMetrics, total_tokens: 240, search_mode: 'lexical' };
    vi.mocked(conversationApi.getConversation).mockResolvedValueOnce({
      id: 'conv-metrics-hist',
      workspace_id: 'ws-1',
      title: 'Historical Telemetry',
      created_at: '2026-11-11T00:00:00Z',
      updated_at: '2026-11-11T00:00:00Z',
      messages: [
        {
          id: 'u1',
          conversation_id: 'conv-metrics-hist',
          role: 'user',
          content: 'Q',
          citations: null,
          metrics: null,
          created_at: '2026-11-11T00:00:00Z',
        },
        {
          id: 'a1',
          conversation_id: 'conv-metrics-hist',
          role: 'assistant',
          content: 'A',
          citations: null,
          metrics: historicalMetrics,
          created_at: '2026-11-11T00:00:01Z',
        },
      ],
    });

    await act(async () => {
      await result.current.loadConversation('conv-metrics-hist');
    });

    expect(result.current.messages[0].metrics).toBeUndefined();
    expect(result.current.messages[1].metrics).toEqual(historicalMetrics);
    expect(result.current.totalTokensUsed).toBe(240);
  });

  it('aborts in-flight getConversation on startNewChat/unmount and ignores stale listWorkspaces after resetSessionData', async () => {
    let capturedConvSignal: AbortSignal | undefined;
    let rejectConv: (err: unknown) => void = () => {};
    let resolveWorkspaces: (value: any) => void = () => {};

    vi.mocked(conversationApi.getConversation).mockImplementationOnce(
      (_id, signal) => {
        capturedConvSignal = signal;
        return new Promise((_resolve, reject) => {
          rejectConv = reject;
        });
      },
    );
    vi.mocked(apiClient.listWorkspaces).mockReturnValueOnce(
      new Promise((resolve) => {
        resolveWorkspaces = resolve;
      }),
    );

    const { result, unmount } = renderHook(() => useChat());

    let wsPromise!: Promise<void>;
    let convPromise!: Promise<void>;
    act(() => {
      wsPromise = result.current.refreshWorkspaces();
      convPromise = result.current.loadConversation('conv-abort-1');
    });

    expect(capturedConvSignal?.aborted).toBe(false);

    // Clicking startNewChat aborts the in-flight getConversation fetch
    act(() => {
      result.current.startNewChat();
    });
    expect(capturedConvSignal?.aborted).toBe(true);

    // Resetting session data before listWorkspaces resolves prevents stale workspace hydration
    act(() => {
      result.current.resetSessionData();
    });

    await act(async () => {
      rejectConv(new DOMException('The operation was aborted.', 'AbortError'));
      resolveWorkspaces({
        items: [
          {
            id: 'ws-stale',
            name: 'Stale Tenant WS',
            created_at: '2026-11-11T00:00:00Z',
            updated_at: '2026-11-11T00:00:00Z',
          },
        ],
        total: 1,
        limit: 50,
        offset: 0,
      });
      await Promise.all([wsPromise, convPromise]);
    });

    expect(result.current.workspaces).toEqual([]);
    expect(result.current.error).toBeNull();

    // Unmounting while a stream is active aborts the active stream
    let unmountSignal: AbortSignal | undefined;
    vi.mocked(apiClient.streamRAGResponse).mockImplementationOnce(
      async (_wsId, _q, options) => {
        unmountSignal = options?.signal;
        await new Promise<void>(() => {});
      },
    );

    act(() => {
      result.current.setSelectedWorkspaceId('ws-unmount');
    });
    act(() => {
      void result.current.sendMessage('In-flight before unmount');
    });
    await waitFor(() => {
      expect(unmountSignal).toBeDefined();
    });
    expect(unmountSignal?.aborted).toBe(false);
    unmount();
    expect(unmountSignal?.aborted).toBe(true);
  });
});


describe('useChat Direct Completion Cancellation & Error Placeholder Cleanup', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    vi.mocked(conversationApi.listConversations).mockResolvedValue([]);
  });

  it('ignores late direct completion response when user calls stopGeneration or clearChat mid-flight', async () => {
    let resolveCompletion!: (value: {
      message: string;
      model: string;
      usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
    }) => void;

    vi.mocked(apiClient.createChatCompletion).mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveCompletion = resolve;
        }),
    );

    const { result } = renderHook(() => useChat());

    let sendPromise!: Promise<void>;
    act(() => {
      sendPromise = result.current.sendMessage('Direct question before stop');
    });

    await waitFor(() => {
      expect(result.current.isLoading).toBe(true);
    });

    act(() => {
      result.current.stopGeneration();
      result.current.clearChat();
    });

    await act(async () => {
      resolveCompletion({
        message: 'Stale late response',
        model: 'gpt-4o-mini',
        usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
      });
      await sendPromise;
    });

    expect(result.current.messages).toEqual([]);
    expect(result.current.isLoading).toBe(false);
  });

  it('removes empty assistant streaming placeholder when SSE emits error before any tokens arrive', async () => {
    vi.mocked(apiClient.streamRAGResponse).mockImplementationOnce(
      async (_wsId, _q, options) => {
        options?.onError?.('Upstream provider failed before first token');
      },
    );

    const { result } = renderHook(() => useChat());
    act(() => {
      result.current.setSelectedWorkspaceId('ws-err');
    });

    await act(async () => {
      await result.current.sendMessage('Trigger stream error');
    });

    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].role).toBe('user');
    expect(result.current.error?.message).toBe('Upstream provider failed before first token');
    expect(result.current.lastFailedInput).toBe('Trigger stream error');
  });
});
