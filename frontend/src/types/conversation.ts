import type { Citation, RAGMetrics, RAGSourceCitation, SearchMode } from './chat';

export type { Citation, RAGMetrics, SearchMode };

export interface Conversation {
  id: string;
  workspace_id: string | null;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  citations: RAGSourceCitation[] | null;
  metrics?: RAGMetrics | null;
  created_at: string;
}

export interface ConversationDetail extends Conversation {
  messages: ChatMessage[];
}

export interface CreateConversationPayload {
  title?: string;
  workspace_id?: string | null;
}

export interface UpdateConversationPayload {
  title?: string;
}

export interface ConversationRAGQueryParams {
  question: string;
  conversation_id?: string | null;
  search_mode?: SearchMode;
}
