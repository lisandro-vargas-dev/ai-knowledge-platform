import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AUTH_TOKEN_STORAGE_KEY,
  AUTH_UNAUTHORIZED_EVENT,
  ApiError,
  createChatCompletion,
  getStoredToken,
  listWorkspaces,
  setStoredToken,
  streamRAGResponse,
} from '../api/client';
import { getCurrentUser, login, register } from '../services/authApi';
import { listConversations } from '../services/conversationApi';
import { fetchWorkspaceDocuments } from '../services/documentApi';

describe('authApi & JWT Interceptor', () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it('registers a user and returns User payload', async () => {
    const userPayload = {
      id: 'user-1',
      email: 'alice@example.com',
      role: 'user',
      is_active: true,
      created_at: '2026-11-11T10:00:00Z',
    };

    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: true,
      status: 201,
      json: async () => userPayload,
    });

    const user = await register({ email: 'alice@example.com', password: 'Password123!' });
    expect(user).toEqual(userPayload);
    expect(globalThis.fetch).toHaveBeenCalledWith('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email: 'alice@example.com', password: 'Password123!' }),
    });
  });

  it('logs in and propagates ApiError on 401 without broadcasting session expiry', async () => {
    const authPayload = {
      access_token: 'header.payload.sig',
      token_type: 'bearer',
      user: {
        id: 'user-1',
        email: 'alice@example.com',
        role: 'user',
        is_active: true,
        created_at: '2026-11-11T10:00:00Z',
      },
    };

    const unauthorizedListener = vi.fn();
    window.addEventListener(AUTH_UNAUTHORIZED_EVENT, unauthorizedListener);

    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => authPayload,
      })
      .mockResolvedValueOnce({
        ok: false,
        status: 401,
        json: async () => ({ detail: 'Invalid email or password.' }),
      });

    const res = await login({ email: 'alice@example.com', password: 'Password123!' });
    expect(res).toEqual(authPayload);

    await expect(
      login({ email: 'alice@example.com', password: 'WrongPassword' }),
    ).rejects.toMatchObject({
      status: 401,
      message: 'Invalid email or password.',
    });
    expect(unauthorizedListener).not.toHaveBeenCalled();

    window.removeEventListener(AUTH_UNAUTHORIZED_EVENT, unauthorizedListener);
  });

  it('fetches current user via getCurrentUser', async () => {
    const me = {
      id: 'user-1',
      email: 'alice@example.com',
      role: 'user',
      is_active: true,
      created_at: '2026-11-11T10:00:00Z',
    };
    setStoredToken('stored-jwt-abc');

    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => me,
    });

    const result = await getCurrentUser();
    expect(result).toEqual(me);
    expect(globalThis.fetch).toHaveBeenCalledWith('/api/auth/me', {
      headers: { Authorization: 'Bearer stored-jwt-abc' },
    });
  });

  it('injects Authorization Bearer token on REST and SSE requests when token is in localStorage', async () => {
    setStoredToken('jwt-token-xyz');

    const encoder = new TextEncoder();
    const sseStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('event: done\ndata: {"finish_reason":"stop"}\n\n'));
        controller.close();
      },
    });

    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ items: [], total: 0, limit: 50, offset: 0 }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ message: 'Hi', model: 'gpt-4o-mini', usage: null }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        body: sseStream,
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => [],
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ items: [], total: 0, limit: 100, offset: 0 }),
      });

    await listWorkspaces();
    expect(globalThis.fetch).toHaveBeenNthCalledWith(1, '/api/workspaces?limit=50&offset=0', {
      headers: { Authorization: 'Bearer jwt-token-xyz' },
    });

    await createChatCompletion({ messages: [{ role: 'user', content: 'Hello' }] });
    expect(globalThis.fetch).toHaveBeenNthCalledWith(
      2,
      '/api/chat/completions',
      expect.objectContaining({
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer jwt-token-xyz',
        },
      }),
    );

    await streamRAGResponse('ws-1', 'Query');
    expect(globalThis.fetch).toHaveBeenNthCalledWith(
      3,
      '/api/workspaces/ws-1/rag/stream',
      expect.objectContaining({
        headers: {
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
          'Cache-Control': 'no-cache',
          Authorization: 'Bearer jwt-token-xyz',
        },
      }),
    );

    await listConversations();
    expect(globalThis.fetch).toHaveBeenNthCalledWith(4, '/api/conversations?limit=50&offset=0', {
      headers: { Authorization: 'Bearer jwt-token-xyz' },
    });

    await fetchWorkspaceDocuments('ws-1');
    expect(globalThis.fetch).toHaveBeenNthCalledWith(
      5,
      '/api/workspaces/ws-1/documents?limit=100&offset=0',
      {
        headers: { Authorization: 'Bearer jwt-token-xyz' },
      },
    );
  });

  it('clears stored token and broadcasts auth:unauthorized when protected API returns HTTP 401', async () => {
    window.localStorage.setItem(AUTH_TOKEN_STORAGE_KEY, 'expired-jwt');
    const unauthorizedListener = vi.fn();
    window.addEventListener(AUTH_UNAUTHORIZED_EVENT, unauthorizedListener);

    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: false,
      status: 401,
      json: async () => ({ detail: 'Token has expired.' }),
    });

    await expect(listWorkspaces()).rejects.toBeInstanceOf(ApiError);
    expect(getStoredToken()).toBeNull();
    expect(unauthorizedListener).toHaveBeenCalledTimes(1);

    window.removeEventListener(AUTH_UNAUTHORIZED_EVENT, unauthorizedListener);
  });
});
