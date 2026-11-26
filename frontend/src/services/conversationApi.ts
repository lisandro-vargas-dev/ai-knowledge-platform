import { requestApiJson } from '../api/client';
import type {
  ChatMessage,
  Conversation,
  ConversationDetail,
  CreateConversationPayload,
  UpdateConversationPayload,
} from '../types/conversation';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

export async function listConversations(
  workspaceId?: string,
  limit = 50,
  offset = 0,
  signal?: AbortSignal,
): Promise<Conversation[]> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  if (workspaceId) {
    params.set('workspace_id', workspaceId);
  }
  return requestApiJson<Conversation[]>(
    `${API_BASE_URL}/conversations?${params.toString()}`,
    signal ? { signal } : undefined,
  );
}

export async function getConversation(
  conversationId: string,
  signal?: AbortSignal,
): Promise<ConversationDetail> {
  return requestApiJson<ConversationDetail>(
    `${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}`,
    signal ? { signal } : undefined,
  );
}

export async function createConversation(
  payload: CreateConversationPayload = {},
): Promise<Conversation> {
  return requestApiJson<Conversation>(`${API_BASE_URL}/conversations`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export async function updateConversation(
  conversationId: string,
  payload: UpdateConversationPayload,
): Promise<Conversation> {
  return requestApiJson<Conversation>(
    `${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
  );
}

export async function deleteConversation(conversationId: string): Promise<void> {
  await requestApiJson<void>(`${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
  });
}

export async function getConversationMessages(
  conversationId: string,
  limit = 100,
): Promise<ChatMessage[]> {
  const params = new URLSearchParams({ limit: String(limit) });
  return requestApiJson<ChatMessage[]>(
    `${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}/messages?${params.toString()}`,
  );
}
