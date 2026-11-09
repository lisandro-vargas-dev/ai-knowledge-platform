import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ApiError,
  checkHealth,
  createChatCompletion,
  parseErrorResponse,
} from '../api/client';

describe('API Client & Error Handling', () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  describe('parseErrorResponse', () => {
    it('handles backend ErrorResponse with error and detail', () => {
      const err = parseErrorResponse(401, {
        error: 'Authentication failed',
        detail: 'Invalid API key',
      });
      expect(err).toBeInstanceOf(ApiError);
      expect(err.status).toBe(401);
      expect(err.message).toBe('Authentication failed');
      expect(err.detail).toBe('Invalid API key');
      expect(err.isRetryable).toBe(false);
    });

    it('handles 429 Rate Limit Error', () => {
      const err = parseErrorResponse(429, {
        error: 'Rate limit exceeded',
        detail: 'Quota exhausted',
      });
      expect(err.status).toBe(429);
      expect(err.message).toBe('Rate limit exceeded');
      expect(err.detail).toBe('Quota exhausted');
      expect(err.isRetryable).toBe(true);
    });

    it('handles 503 HTTPException with detail only', () => {
      const err = parseErrorResponse(503, {
        detail: 'LLM service not available. The application may still be starting.',
      });
      expect(err.status).toBe(503);
      expect(err.message).toBe(
        'LLM service not available. The application may still be starting.',
      );
      expect(err.detail).toBe(
        'LLM service not available. The application may still be starting.',
      );
      expect(err.isRetryable).toBe(true);
    });

    it('handles 422 Pydantic validation error array', () => {
      const err = parseErrorResponse(422, {
        detail: [{ msg: 'Field required' }, { msg: 'Input should be a valid string' }],
      });
      expect(err.status).toBe(422);
      expect(err.message).toBe('Invalid request parameters.');
      expect(err.detail).toBe('Field required; Input should be a valid string');
      expect(err.isRetryable).toBe(false);
    });

    it('handles 504 Timeout error', () => {
      const err = parseErrorResponse(504, {
        error: 'LLM request timed out',
        detail: 'Upstream did not respond within 30s',
      });
      expect(err.status).toBe(504);
      expect(err.message).toBe('LLM request timed out');
      expect(err.detail).toBe('Upstream did not respond within 30s');
      expect(err.isRetryable).toBe(true);
    });

    it('handles non-JSON or null payload gracefully', () => {
      const err = parseErrorResponse(502, null);
      expect(err.status).toBe(502);
      expect(err.message).toBe('Upstream LLM provider error.');
      expect(err.detail).toBeNull();
      expect(err.isRetryable).toBe(true);
    });
  });

  describe('checkHealth', () => {
    it('returns HealthResponse on 200 OK', async () => {
      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: true,
        json: async () => ({ status: 'ok' }),
      });

      const res = await checkHealth();
      expect(res).toEqual({ status: 'ok' });
    });

    it('throws ApiError on HTTP failure', async () => {
      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: false,
        status: 500,
        json: async () => ({ error: 'Internal Server Error' }),
      });

      await expect(checkHealth()).rejects.toThrow(ApiError);
    });

    it('throws ApiError on network disconnect', async () => {
      globalThis.fetch = vi.fn().mockRejectedValueOnce(new TypeError('Failed to fetch'));

      await expect(checkHealth()).rejects.toThrow(ApiError);
    });
  });

  describe('createChatCompletion', () => {
    it('sends POST request and returns ChatCompletionResponse', async () => {
      const mockResult = {
        message: 'Hello back',
        model: 'gpt-4o-mini',
        usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
      };

      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: true,
        json: async () => mockResult,
      });

      const res = await createChatCompletion({
        messages: [{ role: 'user', content: 'Hello' }],
      });

      expect(res).toEqual(mockResult);
      expect(globalThis.fetch).toHaveBeenCalledWith('/api/chat/completions', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          messages: [{ role: 'user', content: 'Hello' }],
        }),
      });
    });

    it('throws ApiError with retryable=true on 429', async () => {
      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: false,
        status: 429,
        json: async () => ({
          error: 'Rate limit exceeded',
          detail: 'Quota exhausted',
        }),
      });

      try {
        await createChatCompletion({
          messages: [{ role: 'user', content: 'Hello' }],
        });
        expect.unreachable('Should have thrown');
      } catch (err) {
        expect(err).toBeInstanceOf(ApiError);
        const apiErr = err as ApiError;
        expect(apiErr.status).toBe(429);
        expect(apiErr.isRetryable).toBe(true);
      }
    });
  });
});
