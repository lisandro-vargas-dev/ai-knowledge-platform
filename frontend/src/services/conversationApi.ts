import { ApiError, apiFetch, parseErrorResponse } from '../api/client';
import type {
  ChatMessage,
  Conversation,
  ConversationDetail,
  CreateConversationPayload,
  UpdateConversationPayload,
} from '../types/conversation';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await apiFetch(`${API_BASE_URL}${path}`, init);
  } catch (err) {
    throw new ApiError(
      0,
      'Failed to connect to backend service',
      err instanceof Error ? err.message : String(err),
      true,
    );
  }

  if (!response.ok) {
    let data: unknown;
    try {
      data = await response.json();
    } catch {
      data = null;
    }
    throw parseErrorResponse(response.status, data);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export async function listConversations(
  workspaceId?: string,
  limit = 50,
  offset = 0,
): Promise<Conversation[]> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  if (workspaceId) {
    params.set('workspace_id', workspaceId);
  }
  return requestJson<Conversation[]>(`/conversations?${params.toString()}`);
}

export async function getConversation(conversationId: string): Promise<ConversationDetail> {
  return requestJson<ConversationDetail>(
    `/conversations/${encodeURIComponent(conversationId)}`,
  );
}

export async function createConversation(
  payload: CreateConversationPayload = {},
): Promise<Conversation> {
  return requestJson<Conversation>('/conversations', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export async function updateConversation(
  conversationId: string,
  payload: UpdateConversationPayload,
): Promise<Conversation> {
  return requestJson<Conversation>(
    `/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
  );
}

export async function deleteConversation(conversationId: string): Promise<void> {
  await requestJson<void>(`/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
  });
}

export async function getConversationMessages(
  conversationId: string,
  limit = 100,
): Promise<ChatMessage[]> {
  const params = new URLSearchParams({ limit: String(limit) });
  return requestJson<ChatMessage[]>(
    `/conversations/${encodeURIComponent(conversationId)}/messages?${params.toString()}`,
  );
}
