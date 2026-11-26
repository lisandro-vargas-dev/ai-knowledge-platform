export type MessageRole = 'system' | 'user' | 'assistant';

export type SearchMode = 'hybrid' | 'semantic' | 'lexical';

export interface ApiChatMessage {
  role: MessageRole;
  content: string;
}

export interface ChatCompletionRequest {
  messages: ApiChatMessage[];
  model?: string | null;
  temperature?: number | null;
  max_tokens?: number | null;
}

export interface UsageInfo {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface ChatCompletionResponse {
  message: string;
  model: string;
  usage: UsageInfo | null;
}

export interface DatabaseHealth {
  status: string;
  dialect: string;
  vector_extension: string;
  error?: string | null;
}

export interface HealthResponse {
  status: string;
  version?: string;
  environment?: string;
  timestamp?: string;
  database?: DatabaseHealth;
  detail?: string;
}

export interface BackendErrorPayload {
  error?: string;
  detail?:
    | string
    | Array<{ msg?: string }>
    | {
        message?: string;
        code?: string;
        existing_document_id?: string;
        filename?: string;
        [key: string]: unknown;
      }
    | null;
}

export interface RAGSourceCitation {
  chunk_id: string;
  document_id: string;
  document_name: string;
  chunk_index: number;
  content: string;
  similarity_score: number;
  match_type?: SearchMode;
  combined_score?: number;
  dense_score?: number | null;
  lexical_score?: number | null;
  dense_rank?: number | null;
  lexical_rank?: number | null;
  metadata_json?: Record<string, unknown> | null;
}

export interface RAGQueryRequest {
  question: string;
  conversation_id?: string | null;
  top_k?: number;
  score_threshold?: number;
  search_mode?: SearchMode;
  model?: string | null;
  temperature?: number | null;
  max_tokens?: number | null;
}

export interface StreamDoneMeta {
  finish_reason: string;
}

export interface RAGMetrics {
  dense_retrieval_ms: number;
  lexical_retrieval_ms: number;
  rerank_ms: number;
  total_retrieval_ms: number;
  ttft_ms: number;
  llm_generation_ms: number;
  total_duration_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  tokens_per_second: number;
  chunks_retrieved: number;
  search_mode: 'hybrid' | 'semantic' | 'lexical' | string;
  query_type?: string;
  planner_mode?: string;
  sub_queries?: string[];
  planning_ms?: number;
  candidates_retrieved?: number;
  reranked_count?: number;
  neighbor_expanded_count?: number;
  chunk_zero_injected?: boolean;
  invalid_citations_stripped?: number;
}

export interface StreamRAGOptions {
  conversation_id?: string | null;
  top_k?: number;
  score_threshold?: number;
  search_mode?: SearchMode;
  model?: string | null;
  temperature?: number | null;
  max_tokens?: number | null;
  signal?: AbortSignal;
  onConversationId?: (conversationId: string) => void;
  onSources?: (sources: RAGSourceCitation[]) => void;
  onToken?: (token: string) => void;
  onMetrics?: (metrics: RAGMetrics) => void;
  onDone?: (meta: StreamDoneMeta) => void;
  onError?: (error: string) => void;
}

export interface WorkspaceItem {
  id: string;
  owner_id?: string | null;
  name: string;
  description?: string | null;
  created_at: string;
  updated_at: string;
}

export interface WorkspaceCreateRequest {
  name: string;
  description?: string | null;
}

export interface WorkspaceListResponse {
  items: WorkspaceItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface UIMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  createdAt: string;
  model?: string;
  usage?: UsageInfo | null;
  sources?: RAGSourceCitation[];
  metrics?: RAGMetrics | null;
  isStreaming?: boolean;
}

export interface ChatSettings {
  systemPrompt: string;
  model: string;
  temperature: number;
  maxTokens: number;
}
