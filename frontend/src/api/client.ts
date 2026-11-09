import type {
  BackendErrorPayload,
  ChatCompletionRequest,
  ChatCompletionResponse,
  HealthResponse,
} from '../types/chat';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string | null;
  readonly isRetryable: boolean;

  constructor(status: number, message: string, detail: string | null = null, isRetryable?: boolean) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.isRetryable = isRetryable ?? (status === 0 || [429, 502, 503, 504].includes(status));
  }
}

function getFallbackMessage(status: number): string {
  switch (status) {
    case 401:
      return 'Authentication error — check backend API key configuration.';
    case 422:
      return 'Invalid request parameters.';
    case 429:
      return 'Rate limit exceeded — upstream LLM provider is busy.';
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
    }
  }

  const isRetryable = status === 0 || [429, 502, 503, 504].includes(status);
  return new ApiError(status, message, detail, isRetryable);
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

export async function createChatCompletion(
  payload: ChatCompletionRequest,
): Promise<ChatCompletionResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    });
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

  return (await response.json()) as ChatCompletionResponse;
}
