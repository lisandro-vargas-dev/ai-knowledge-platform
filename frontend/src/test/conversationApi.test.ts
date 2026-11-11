import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '../api/client';
import {
  createConversation,
  deleteConversation,
  getConversation,
  getConversationMessages,
  listConversations,
  updateConversation,
} from '../services/conversationApi';

describe('conversationApi client', () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it('lists conversations with optional workspace filter and pagination', async () => {
    const mockConversations = [
      {
        id: 'conv-1',
        workspace_id: 'ws-1',
        title: 'Mars Notes',
        created_at: '2026-11-10T10:00:00Z',
        updated_at: '2026-11-10T10:05:00Z',
      },
    ];
    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockConversations,
    });

    const result = await listConversations('ws-1', 25, 5);
    expect(result).toEqual(mockConversations);
    expect(globalThis.fetch).toHaveBeenCalledWith(
      '/api/conversations?limit=25&offset=5&workspace_id=ws-1',
      undefined,
    );
  });

  it('gets conversation detail with messages and citations', async () => {
    const detail = {
      id: 'conv-1',
      workspace_id: 'ws-1',
      title: 'Mars Notes',
      created_at: '2026-11-10T10:00:00Z',
      updated_at: '2026-11-10T10:05:00Z',
      messages: [
        {
          id: 'msg-1',
          conversation_id: 'conv-1',
          role: 'user',
          content: 'What is Olympus Mons?',
          citations: null,
          created_at: '2026-11-10T10:00:00Z',
        },
      ],
    };
    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => detail,
    });

    const result = await getConversation('conv-1');
    expect(result).toEqual(detail);
    expect(globalThis.fetch).toHaveBeenCalledWith('/api/conversations/conv-1', undefined);
  });

  it('creates, updates, and deletes a conversation', async () => {
    const created = {
      id: 'conv-2',
      workspace_id: 'ws-1',
      title: 'New Conversation',
      created_at: '2026-11-10T11:00:00Z',
      updated_at: '2026-11-10T11:00:00Z',
    };
    const updated = { ...created, title: 'Renamed Thread' };

    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 201,
        json: async () => created,
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => updated,
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 204,
      });

    expect(
      await createConversation({ workspace_id: 'ws-1', title: 'New Conversation' }),
    ).toEqual(created);
    expect(globalThis.fetch).toHaveBeenNthCalledWith(1, '/api/conversations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workspace_id: 'ws-1', title: 'New Conversation' }),
    });

    expect(await updateConversation('conv-2', { title: 'Renamed Thread' })).toEqual(updated);
    expect(globalThis.fetch).toHaveBeenNthCalledWith(2, '/api/conversations/conv-2', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: 'Renamed Thread' }),
    });

    await expect(deleteConversation('conv-2')).resolves.toBeUndefined();
    expect(globalThis.fetch).toHaveBeenNthCalledWith(3, '/api/conversations/conv-2', {
      method: 'DELETE',
    });
  });

  it('fetches messages for a conversation and maps HTTP/network errors to ApiError', async () => {
    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => [],
      })
      .mockResolvedValueOnce({
        ok: false,
        status: 404,
        json: async () => ({ detail: "Conversation 'missing' not found." }),
      })
      .mockRejectedValueOnce(new TypeError('Network unreachable'));

    expect(await getConversationMessages('conv-1', 50)).toEqual([]);
    expect(globalThis.fetch).toHaveBeenNthCalledWith(
      1,
      '/api/conversations/conv-1/messages?limit=50',
      undefined,
    );

    await expect(getConversation('missing')).rejects.toMatchObject({
      status: 404,
      message: "Conversation 'missing' not found.",
    });

    await expect(listConversations()).rejects.toBeInstanceOf(ApiError);
  });

  it('forwards AbortSignal in getConversation and preserves AbortError', async () => {
    const controller = new AbortController();
    globalThis.fetch = vi
      .fn()
      .mockRejectedValueOnce(new DOMException('Aborted', 'AbortError'));
    controller.abort();

    await expect(getConversation('conv-1', controller.signal)).rejects.toMatchObject({
      name: 'AbortError',
    });
    expect(globalThis.fetch).toHaveBeenCalledWith('/api/conversations/conv-1', {
      signal: controller.signal,
    });
  });
});
