import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ApiError,
  checkHealth,
  createChatCompletion,
  parseErrorResponse,
  parseSSEFrame,
  streamRAGResponse,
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

  describe('parseSSEFrame & streamRAGResponse', () => {
    it('parses event and multi-line data fields from raw SSE frame', () => {
      const parsed = parseSSEFrame(': comment\nevent: token\ndata: {"token":"hi"}\n');
      expect(parsed).toEqual({ event: 'token', data: '{"token":"hi"}' });
      expect(parseSSEFrame(': keepalive')).toBeNull();
    });

    it('decodes sources, split token chunks, and done events across buffer boundaries', async () => {
      const encoder = new TextEncoder();
      const sourceObj = {
        chunk_id: '11111111-1111-1111-1111-111111111111',
        document_id: '22222222-2222-2222-2222-222222222222',
        document_name: 'mars.txt',
        chunk_index: 0,
        content: 'Olympus Mons is tall.',
        similarity_score: 0.94,
      };
      const fullStream = [
        `event: sources\ndata: ${JSON.stringify({ sources: [sourceObj] })}\n\n`,
        'event: token\ndata: {"token":"Hello "}\n\n',
        'event: token\ndata: {"token":"Mars!"}\n\n',
        'event: done\ndata: {"finish_reason":"stop"}\n\n',
      ].join('');

      // Split into intentionally awkward chunk boundaries mid-event and mid-JSON
      const bytes = encoder.encode(fullStream);
      const splitPoints = [18, 47, bytes.length - 25, bytes.length];
      let offset = 0;
      const byteChunks = splitPoints.map((end) => {
        const slice = bytes.slice(offset, end);
        offset = end;
        return slice;
      });

      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          for (const chunk of byteChunks) {
            controller.enqueue(chunk);
          }
          controller.close();
        },
      });

      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: true,
        status: 200,
        body: stream,
      });

      const receivedSources: unknown[] = [];
      const receivedTokens: string[] = [];
      const doneMetas: Array<{ finish_reason: string }> = [];
      const errors: string[] = [];

      await streamRAGResponse('ws-123', 'Tell me about Mars', {
        top_k: 4,
        onSources: (sources) => receivedSources.push(...sources),
        onToken: (token) => receivedTokens.push(token),
        onDone: (meta) => doneMetas.push(meta),
        onError: (err) => errors.push(err),
      });

      expect(globalThis.fetch).toHaveBeenCalledWith(
        '/api/workspaces/ws-123/rag/stream',
        expect.objectContaining({
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Accept: 'text/event-stream',
            'Cache-Control': 'no-cache',
          },
          body: JSON.stringify({ question: 'Tell me about Mars', top_k: 4 }),
        }),
      );
      expect(receivedSources).toEqual([sourceObj]);
      expect(receivedTokens.join('')).toBe('Hello Mars!');
      expect(doneMetas).toEqual([{ finish_reason: 'stop' }]);
      expect(errors).toEqual([]);
    });

    it('invokes onError when backend emits an SSE error event', async () => {
      const encoder = new TextEncoder();
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            encoder.encode('event: error\ndata: {"error":"Stream interrupted"}\n\n'),
          );
          controller.close();
        },
      });

      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: true,
        status: 200,
        body: stream,
      });

      const errors: string[] = [];
      await streamRAGResponse('ws-123', 'Fail', {
        onError: (msg) => errors.push(msg),
      });

      expect(errors).toEqual(['Stream interrupted']);
    });

    it('throws ApiError on non-OK HTTP status before streaming', async () => {
      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: false,
        status: 404,
        json: async () => ({ detail: "Workspace 'missing' not found." }),
      });

      await expect(streamRAGResponse('missing', 'Hello')).rejects.toMatchObject({
        status: 404,
        message: "Workspace 'missing' not found.",
      });
    });

    it('cleanly terminates stream consumption when AbortSignal aborts mid-stream', async () => {
      const encoder = new TextEncoder();
      const abortController = new AbortController();
      let readCount = 0;

      const stream = new ReadableStream<Uint8Array>({
        pull(controller) {
          readCount += 1;
          if (readCount === 1) {
            controller.enqueue(encoder.encode('event: token\ndata: {"token":"First "}\n\n'));
            return;
          }
          // Wait on second pull until cancelled by abort
          return new Promise(() => {});
        },
      });

      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: true,
        status: 200,
        body: stream,
      });

      const tokens: string[] = [];
      const doneCalls: unknown[] = [];
      const errorCalls: unknown[] = [];

      const streamPromise = streamRAGResponse('ws-123', 'Abort test', {
        signal: abortController.signal,
        onToken: (tok) => {
          tokens.push(tok);
          abortController.abort();
        },
        onDone: (meta) => doneCalls.push(meta),
        onError: (err) => errorCalls.push(err),
      });

      await expect(streamPromise).resolves.toBeUndefined();
      expect(tokens).toEqual(['First ']);
      expect(doneCalls).toEqual([]);
      expect(errorCalls).toEqual([]);
    });

    it('returns immediately if AbortSignal is already aborted before request', async () => {
      const abortController = new AbortController();
      abortController.abort();
      globalThis.fetch = vi.fn();

      await expect(
        streamRAGResponse('ws-123', 'Already aborted', {
          signal: abortController.signal,
        }),
      ).resolves.toBeUndefined();

      expect(globalThis.fetch).not.toHaveBeenCalled();
    });

    it('forwards conversation_id in body and emits X-Conversation-Id header callback', async () => {
      const encoder = new TextEncoder();
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode('event: done\ndata: {"finish_reason":"stop"}\n\n'));
          controller.close();
        },
      });

      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: true,
        status: 200,
        headers: new Headers({ 'X-Conversation-Id': 'conv-abc-123' }),
        body: stream,
      });

      const receivedConvIds: string[] = [];
      await streamRAGResponse('ws-123', 'Follow up', {
        conversation_id: 'conv-prev-000',
        onConversationId: (id) => receivedConvIds.push(id),
      });

      expect(globalThis.fetch).toHaveBeenCalledWith(
        '/api/workspaces/ws-123/rag/stream',
        expect.objectContaining({
          body: JSON.stringify({ question: 'Follow up', conversation_id: 'conv-prev-000' }),
        }),
      );
      expect(receivedConvIds).toEqual(['conv-abc-123']);
    });

    it('forwards search_mode in streamRAGResponse request payload when provided', async () => {
      const encoder = new TextEncoder();
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode('event: done\ndata: {"finish_reason":"stop"}\n\n'));
          controller.close();
        },
      });

      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: true,
        status: 200,
        body: stream,
      });

      await streamRAGResponse('ws-123', 'BM25 exact term lookup', {
        search_mode: 'lexical',
        top_k: 5,
      });

      expect(globalThis.fetch).toHaveBeenCalledWith(
        '/api/workspaces/ws-123/rag/stream',
        expect.objectContaining({
          body: JSON.stringify({
            question: 'BM25 exact term lookup',
            top_k: 5,
            search_mode: 'lexical',
          }),
        }),
      );
    });

    it('invokes onMetrics when backend emits an SSE metrics event before done', async () => {
      const encoder = new TextEncoder();
      const sampleMetrics = {
        dense_retrieval_ms: 12.5,
        lexical_retrieval_ms: 4.1,
        rerank_ms: 0.8,
        total_retrieval_ms: 18.0,
        ttft_ms: 35.2,
        llm_generation_ms: 150.0,
        total_duration_ms: 185.2,
        prompt_tokens: 120,
        completion_tokens: 30,
        total_tokens: 150,
        tokens_per_second: 200.0,
        chunks_retrieved: 3,
        search_mode: 'hybrid',
      };

      const fullStream = [
        'event: token\ndata: {"token":"Grounded answer"}\n\n',
        `event: metrics\ndata: ${JSON.stringify(sampleMetrics)}\n\n`,
        'event: done\ndata: {"finish_reason":"stop"}\n\n',
      ].join('');

      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode(fullStream));
          controller.close();
        },
      });

      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: true,
        status: 200,
        body: stream,
      });

      const receivedMetrics: unknown[] = [];
      const doneCalls: unknown[] = [];
      const errors: string[] = [];

      await streamRAGResponse('ws-123', 'Telemetry check', {
        onMetrics: (m) => receivedMetrics.push(m),
        onDone: (meta) => doneCalls.push(meta),
        onError: (err) => errors.push(err),
      });

      expect(receivedMetrics).toEqual([sampleMetrics]);
      expect(doneCalls).toEqual([{ finish_reason: 'stop' }]);
      expect(errors).toEqual([]);
    });

    it('logs warning and ignores malformed SSE metrics payload without breaking stream', async () => {
      const encoder = new TextEncoder();
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const fullStream = [
        'event: token\ndata: {"token":"Hello"}\n\n',
        'event: metrics\ndata: {broken-json\n\n',
        'event: done\ndata: {"finish_reason":"stop"}\n\n',
      ].join('');

      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode(fullStream));
          controller.close();
        },
      });

      globalThis.fetch = vi.fn().mockResolvedValueOnce({
        ok: true,
        status: 200,
        body: stream,
      });

      const receivedMetrics: unknown[] = [];
      const doneCalls: unknown[] = [];
      const errors: string[] = [];

      await streamRAGResponse('ws-123', 'Malformed metrics test', {
        onMetrics: (m) => receivedMetrics.push(m),
        onDone: (meta) => doneCalls.push(meta),
        onError: (err) => errors.push(err),
      });

      expect(receivedMetrics).toEqual([]);
      expect(doneCalls).toEqual([{ finish_reason: 'stop' }]);
      expect(errors).toEqual([]);
      expect(warnSpy).toHaveBeenCalledTimes(1);
      warnSpy.mockRestore();
    });
  });
});


describe('Phase 4 API Hardening — 409 Conflict & Premature SSE EOF', () => {
  const savedFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = savedFetch;
  });

  it('extracts structured existingDocumentId and existingFilename from HTTP 409 conflict payload', () => {
    const err = parseErrorResponse(409, {
      detail: {
        message: 'Document already exists in workspace.',
        existing_document_id: 'doc-dup-42',
        filename: 'manual.pdf',
      },
    });

    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(409);
    expect(err.message).toBe('Document already exists in workspace.');
    expect(err.existingDocumentId).toBe('doc-dup-42');
    expect(err.existingFilename).toBe('manual.pdf');
    expect(err.isRetryable).toBe(false);
  });

  it('throws retryable ApiError when SSE stream closes before emitting done or error event', async () => {
    const encoder = new TextEncoder();
    const partialStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('event: token\ndata: {"token":"Partial text"}\n\n'));
        controller.close();
      },
    });

    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: true,
      status: 200,
      body: partialStream,
    });

    const tokens: string[] = [];
    await expect(
      streamRAGResponse('ws-eof', 'Incomplete stream', {
        onToken: (tok) => tokens.push(tok),
      }),
    ).rejects.toMatchObject({
      status: 0,
      isRetryable: true,
      message: 'Stream ended prematurely before completion',
    });

    expect(tokens).toEqual(['Partial text']);
  });
});
