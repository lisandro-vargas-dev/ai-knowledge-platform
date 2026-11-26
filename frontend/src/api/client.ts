import type {
  BackendErrorPayload,
  ChatCompletionRequest,
  ChatCompletionResponse,
  HealthResponse,
  RAGMetrics,
  RAGQueryRequest,
  RAGSourceCitation,
  StreamRAGOptions,
  WorkspaceCreateRequest,
  WorkspaceItem,
  WorkspaceListResponse,
} from '../types/chat';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

export const AUTH_TOKEN_STORAGE_KEY = 'ai_knowledge_platform_token';
export const AUTH_UNAUTHORIZED_EVENT = 'auth:unauthorized';

export interface ApiFetchOptions extends RequestInit {
  skipAuth?: boolean;
  skipUnauthorizedBroadcast?: boolean;
}

export function getStoredToken(): string | null {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      const token = window.localStorage.getItem(AUTH_TOKEN_STORAGE_KEY);
      return token && token.trim() ? token : null;
    }
  } catch {
    // Ignore storage read errors in restricted environments.
  }
  return null;
}

export function setStoredToken(token: string): void {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.setItem(AUTH_TOKEN_STORAGE_KEY, token);
    }
  } catch {
    // Ignore storage write errors in restricted environments.
  }
}

export function clearStoredToken(): void {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.removeItem(AUTH_TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage delete errors in restricted environments.
  }
}

export function broadcastUnauthorized(detail = 'Session expired'): void {
  try {
    if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
      window.dispatchEvent(new CustomEvent(AUTH_UNAUTHORIZED_EVENT, { detail: { message: detail } }));
    }
  } catch {
    // Ignore event dispatch errors in non-DOM test environments.
  }
}

function mergeAuthorizationHeader(
  existing: HeadersInit | undefined,
  token: string,
): HeadersInit {
  if (!existing) {
    return { Authorization: `Bearer ${token}` };
  }
  if (existing instanceof Headers) {
    const merged = new Headers(existing);
    if (!merged.has('Authorization')) {
      merged.set('Authorization', `Bearer ${token}`);
    }
    return merged;
  }
  if (Array.isArray(existing)) {
    const hasAuth = existing.some(([key]) => key.toLowerCase() === 'authorization');
    return hasAuth ? existing : [...existing, ['Authorization', `Bearer ${token}`]];
  }
  const hasAuth = Object.keys(existing).some((key) => key.toLowerCase() === 'authorization');
  return hasAuth ? existing : { ...existing, Authorization: `Bearer ${token}` };
}

export async function apiFetch(input: string, options?: ApiFetchOptions): Promise<Response> {
  const { skipAuth = false, skipUnauthorizedBroadcast = false, ...rest } = options ?? {};
  const token = skipAuth ? null : getStoredToken();

  let fetchInit: RequestInit | undefined;
  if (options === undefined) {
    fetchInit = token ? { headers: { Authorization: `Bearer ${token}` } } : undefined;
  } else if (token) {
    fetchInit = {
      ...rest,
      headers: mergeAuthorizationHeader(rest.headers, token),
    };
  } else {
    const hasKeys = Object.keys(rest).length > 0;
    fetchInit = hasKeys ? rest : undefined;
  }

  const response = await fetch(input, fetchInit);
  if (response.status === 401 && !skipUnauthorizedBroadcast) {
    clearStoredToken();
    broadcastUnauthorized(
      token ? 'Your session has expired. Please sign in again.' : 'Please sign in to continue.',
    );
  }
  return response;
}

export interface ApiErrorConflictMeta {
  existingDocumentId?: string;
  existingFilename?: string;
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string | null;
  readonly isRetryable: boolean;
  readonly existingDocumentId?: string;
  readonly existingFilename?: string;

  constructor(
    status: number,
    message: string,
    detail: string | null = null,
    isRetryable?: boolean,
    conflictMeta?: ApiErrorConflictMeta,
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.isRetryable = isRetryable ?? (status === 0 || [429, 502, 503, 504].includes(status));
    this.existingDocumentId = conflictMeta?.existingDocumentId;
    this.existingFilename = conflictMeta?.existingFilename;
  }
}

function getFallbackMessage(status: number): string {
  switch (status) {
    case 401:
      return 'Authentication error — check backend API key configuration.';
    case 409:
      return 'Document already exists in this workspace.';
    case 413:
      return 'Uploaded file exceeds the maximum allowed size of 20 MB.';
    case 422:
      return 'Invalid request parameters.';
    case 429:
      return 'Rate limit exceeded — upstream LLM provider is busy.';
    case 500:
      return 'Internal server error — failed to process request.';
    case 502:
      return 'Upstream LLM provider error.';
    case 503:
      return 'LLM service unavailable. The application may still be starting.';
    case 504:
      return 'LLM provider timed out.';
    default:
      return `Unexpected error (HTTP ${status}).`;
  }
}

export function parseErrorResponse(status: number, data: unknown): ApiError {
  let message = getFallbackMessage(status);
  let detail: string | null = null;
  let conflictMeta: ApiErrorConflictMeta | undefined;

  if (typeof data === 'object' && data !== null) {
    const payload = data as BackendErrorPayload;
    if (typeof payload.error === 'string' && payload.error.trim()) {
      message = payload.error;
    }

    if (typeof payload.detail === 'string' && payload.detail.trim()) {
      detail = payload.detail;
      if (!payload.error) {
        message = payload.detail;
      }
    } else if (Array.isArray(payload.detail)) {
      const messages = payload.detail
        .map((item) => (typeof item === 'object' && item?.msg ? item.msg : JSON.stringify(item)))
        .filter(Boolean);
      if (messages.length > 0) {
        detail = messages.join('; ');
      }
    } else if (typeof payload.detail === 'object' && payload.detail !== null) {
      const detailObj = payload.detail;
      const objMsg =
        typeof detailObj.message === 'string' && detailObj.message.trim()
          ? detailObj.message.trim()
          : '';
      const existingFilename =
        typeof detailObj.filename === 'string' && detailObj.filename.trim()
          ? detailObj.filename.trim()
          : undefined;
      const existingDocumentId =
        typeof detailObj.existing_document_id === 'string' && detailObj.existing_document_id.trim()
          ? detailObj.existing_document_id.trim()
          : undefined;

      if (existingDocumentId || existingFilename) {
        conflictMeta = { existingDocumentId, existingFilename };
      }
      if (objMsg) {
        detail = objMsg;
        if (!payload.error) {
          message = objMsg;
        }
      } else if (existingFilename) {
        detail = `"${existingFilename}" already exists in this workspace.`;
        if (!payload.error) {
          message = detail;
        }
      }
    }
  }

  const isRetryable = status === 0 || [429, 502, 503, 504].includes(status);
  return new ApiError(status, message, detail, isRetryable, conflictMeta);
}

export function isAbortError(err: unknown, signal?: AbortSignal | null): boolean {
  if (signal?.aborted) {
    return true;
  }
  return err instanceof DOMException && err.name === 'AbortError';
}

export async function checkHealth(): Promise<HealthResponse> {
  try {
    const response = await fetch(`${API_BASE_URL}/health`);
    if (!response.ok) {
      let data: unknown;
      try {
        data = await response.json();
      } catch {
        data = null;
      }
      throw parseErrorResponse(response.status, data);
    }
    return (await response.json()) as HealthResponse;
  } catch (err) {
    if (err instanceof ApiError) {
      throw err;
    }
    throw new ApiError(
      0,
      'Failed to connect to backend service',
      err instanceof Error ? err.message : String(err),
      true,
    );
  }
}

export async function requestApiJson<T>(url: string, options?: ApiFetchOptions): Promise<T> {
  let response: Response;
  try {
    response = await apiFetch(url, options);
  } catch (err) {
    if (isAbortError(err, options?.signal)) {
      throw err;
    }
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

export async function createChatCompletion(
  payload: ChatCompletionRequest,
  signal?: AbortSignal,
): Promise<ChatCompletionResponse> {
  return requestApiJson<ChatCompletionResponse>(`${API_BASE_URL}/chat/completions`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
    ...(signal ? { signal } : {}),
  });
}

export async function listWorkspaces(
  limit = 50,
  offset = 0,
): Promise<WorkspaceListResponse> {
  return requestApiJson<WorkspaceListResponse>(
    `${API_BASE_URL}/workspaces?limit=${limit}&offset=${offset}`,
  );
}

export async function createWorkspace(
  payload: WorkspaceCreateRequest,
): Promise<WorkspaceItem> {
  return requestApiJson<WorkspaceItem>(`${API_BASE_URL}/workspaces`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });
}

export interface ParsedSSEFrame {
  event: string;
  data: string;
}

export function parseSSEFrame(rawFrame: string): ParsedSSEFrame | null {
  let eventName = 'message';
  const dataLines: string[] = [];

  for (const line of rawFrame.split(/\r?\n/)) {
    if (!line || line.startsWith(':')) {
      continue;
    }
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim() || 'message';
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).replace(/^ /, ''));
    }
  }

  if (dataLines.length === 0) {
    return null;
  }

  return {
    event: eventName,
    data: dataLines.join('\n'),
  };
}

function dispatchSSEFrame(
  rawFrame: string,
  options: StreamRAGOptions,
): 'done' | 'error' | null {
  const parsed = parseSSEFrame(rawFrame);
  if (!parsed) {
    return null;
  }

  if (parsed.event === 'metrics') {
    try {
      const parsedMetrics = JSON.parse(parsed.data) as RAGMetrics;
      if (parsedMetrics && typeof parsedMetrics === 'object') {
        options.onMetrics?.(parsedMetrics);
      }
    } catch (err) {
      console.warn('Failed to parse SSE metrics payload:', err);
    }
    return null;
  }

  let payload: Record<string, unknown>;
  try {
    payload = JSON.parse(parsed.data) as Record<string, unknown>;
  } catch (err) {
    options.onError?.(
      err instanceof Error ? `Invalid stream payload: ${err.message}` : 'Invalid stream payload',
    );
    return 'error';
  }

  switch (parsed.event) {
    case 'sources': {
      const sources = Array.isArray(payload.sources)
        ? (payload.sources as RAGSourceCitation[])
        : [];
      options.onSources?.(sources);
      return null;
    }
    case 'token': {
      if (typeof payload.token === 'string') {
        options.onToken?.(payload.token);
      }
      return null;
    }
    case 'done': {
      const finishReason =
        typeof payload.finish_reason === 'string' ? payload.finish_reason : 'stop';
      options.onDone?.({ finish_reason: finishReason });
      return 'done';
    }
    case 'error': {
      const errorMessage =
        typeof payload.error === 'string' ? payload.error : 'Streaming generation failed';
      options.onError?.(errorMessage);
      return 'error';
    }
    default:
      return null;
  }
}

export async function streamRAGResponse(
  workspaceId: string,
  question: string,
  options: StreamRAGOptions = {},
): Promise<void> {
  if (options.signal?.aborted) {
    return;
  }

  const requestBody: RAGQueryRequest = {
    question,
    conversation_id: options.conversation_id,
    top_k: options.top_k,
    score_threshold: options.score_threshold,
    search_mode: options.search_mode,
    model: options.model,
    temperature: options.temperature,
    max_tokens: options.max_tokens,
  };

  let response: Response;
  try {
    response = await apiFetch(
      `${API_BASE_URL}/workspaces/${encodeURIComponent(workspaceId)}/rag/stream`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
          'Cache-Control': 'no-cache',
        },
        body: JSON.stringify(requestBody),
        signal: options.signal,
      },
    );
  } catch (err) {
    if (isAbortError(err, options.signal)) {
      return;
    }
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

  if (!response.body) {
    throw new ApiError(502, 'Streaming response body is unavailable.', null, true);
  }

  const conversationIdHeader = response.headers?.get?.('X-Conversation-Id');
  if (conversationIdHeader) {
    options.onConversationId?.(conversationIdHeader);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let receivedTerminalEvent = false;
  const frameSeparator = /\r?\n\r?\n/;

  const drainBuffer = () => {
    let match: RegExpExecArray | null;
    while ((match = frameSeparator.exec(buffer)) !== null) {
      const rawFrame = buffer.slice(0, match.index);
      buffer = buffer.slice(match.index + match[0].length);
      if (rawFrame.trim()) {
        const outcome = dispatchSSEFrame(rawFrame, options);
        if (outcome === 'done' || outcome === 'error') {
          receivedTerminalEvent = true;
        }
      }
    }
  };

  const handleAbort = () => {
    void reader.cancel().catch(() => {});
  };
  options.signal?.addEventListener('abort', handleAbort, { once: true });

  try {
    while (true) {
      if (options.signal?.aborted) {
        break;
      }
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      drainBuffer();
    }

    if (!options.signal?.aborted) {
      buffer += decoder.decode();
      drainBuffer();
      if (buffer.trim()) {
        const outcome = dispatchSSEFrame(buffer, options);
        if (outcome === 'done' || outcome === 'error') {
          receivedTerminalEvent = true;
        }
      }
      if (!receivedTerminalEvent) {
        throw new ApiError(
          0,
          'Stream ended prematurely before completion',
          'Server closed SSE connection before emitting a terminal event.',
          true,
        );
      }
    }
  } catch (err) {
    if (isAbortError(err, options.signal)) {
      return;
    }
    throw err instanceof ApiError
      ? err
      : new ApiError(
          0,
          'Stream reading interrupted',
          err instanceof Error ? err.message : String(err),
          true,
        );
  } finally {
    options.signal?.removeEventListener('abort', handleAbort);
    try {
      reader.releaseLock();
    } catch {
      // Reader lock already released or stream closed.
    }
  }
}
