export type MessageRole = 'system' | 'user' | 'assistant';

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

export interface HealthResponse {
  status: string;
}

export interface BackendErrorPayload {
  error?: string;
  detail?: string | Array<{ msg?: string }> | null;
}

export interface UIMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  createdAt: string;
  model?: string;
  usage?: UsageInfo | null;
}

export interface ChatSettings {
  systemPrompt: string;
  model: string;
  temperature: number;
  maxTokens: number;
}
