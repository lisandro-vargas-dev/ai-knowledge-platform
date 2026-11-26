import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '../api/client';
import {
  deleteDocument,
  fetchDocumentChunks,
  fetchWorkspaceDocuments,
  uploadDocuments,
} from '../services/documentApi';

describe('documentApi', () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it('fetches workspace documents with pagination parameters', async () => {
    const items = [
      {
        id: 'doc-1',
        workspace_id: 'ws-1',
        filename: 'guide.pdf',
        file_type: 'pdf',
        content_type: 'application/pdf',
        file_size_bytes: 2048,
        chunk_count: 4,
        status: 'indexed',
        created_at: '2026-11-10T10:00:00Z',
      },
    ];

    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => ({ items, total: 1, limit: 100, offset: 0 }),
    });

    const result = await fetchWorkspaceDocuments('ws-1');
    expect(result).toEqual(items);
    expect(globalThis.fetch).toHaveBeenCalledWith(
      '/api/workspaces/ws-1/documents?limit=100&offset=0',
      undefined,
    );
  });

  it('uploads multiple files as FormData and normalizes array response', async () => {
    const uploadedDocs = [
      {
        id: 'doc-1',
        workspace_id: 'ws-1',
        filename: 'alpha.txt',
        file_type: 'txt',
        content_type: 'text/plain',
        file_size_bytes: 120,
        chunk_count: 1,
        status: 'indexed',
        created_at: '2026-11-10T10:00:00Z',
      },
      {
        id: 'doc-2',
        workspace_id: 'ws-1',
        filename: 'beta.md',
        file_type: 'md',
        content_type: 'text/markdown',
        file_size_bytes: 256,
        chunk_count: 2,
        status: 'indexed',
        created_at: '2026-11-10T10:01:00Z',
      },
    ];

    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: true,
      status: 201,
      json: async () => uploadedDocs,
    });

    const fileA = new File(['hello'], 'alpha.txt', { type: 'text/plain' });
    const fileB = new File(['# title'], 'beta.md', { type: 'text/markdown' });
    const result = await uploadDocuments('ws-1', [fileA, fileB]);

    expect(result).toEqual(uploadedDocs);
    const [url, init] = vi.mocked(globalThis.fetch).mock.calls[0];
    expect(url).toBe('/api/workspaces/ws-1/documents/upload');
    expect(init?.method).toBe('POST');
    expect(init?.body).toBeInstanceOf(FormData);
    if (!(init?.body instanceof FormData)) {
      expect.unreachable('Expected FormData request body');
    }
    const formEntries = init.body.getAll('files');
    expect(formEntries).toHaveLength(2);
  });

  it('deletes a workspace document and handles HTTP 204', async () => {
    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: true,
      status: 204,
    });

    await expect(deleteDocument('ws-1', 'doc-1')).resolves.toBeUndefined();
    expect(globalThis.fetch).toHaveBeenCalledWith(
      '/api/workspaces/ws-1/documents/doc-1',
      { method: 'DELETE' },
    );
  });

  it('fetches paginated document chunks and propagates ApiError on 404', async () => {
    const chunksPayload = {
      document_id: 'doc-1',
      filename: 'guide.pdf',
      total_chunks: 12,
      limit: 5,
      offset: 5,
      chunks: [
        {
          id: 'c-5',
          chunk_index: 5,
          content: 'Chunk content 5',
          character_count: 15,
          has_embedding: true,
          created_at: '2026-11-10T10:00:00Z',
        },
      ],
    };

    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => chunksPayload,
      })
      .mockResolvedValueOnce({
        ok: false,
        status: 404,
        json: async () => ({ detail: "Document 'missing' not found." }),
      });

    const res = await fetchDocumentChunks('doc-1', 5, 5);
    expect(res).toEqual(chunksPayload);
    expect(globalThis.fetch).toHaveBeenNthCalledWith(
      1,
      '/api/documents/doc-1/chunks?limit=5&offset=5',
      undefined,
    );

    await expect(fetchDocumentChunks('missing')).rejects.toBeInstanceOf(ApiError);
  });

  it('forwards AbortSignal to fetch and propagates AbortError untouched', async () => {
    const controller = new AbortController();
    globalThis.fetch = vi.fn().mockRejectedValueOnce(new DOMException('Aborted', 'AbortError'));
    controller.abort();

    await expect(
      fetchDocumentChunks('doc-1', 50, 0, controller.signal),
    ).rejects.toMatchObject({ name: 'AbortError' });

    expect(globalThis.fetch).toHaveBeenCalledWith(
      '/api/documents/doc-1/chunks?limit=50&offset=0',
      { signal: controller.signal },
    );
  });
});


describe('documentApi Duplicate Replacement Support', () => {
  const savedFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = savedFetch;
  });

  it('appends on_duplicate=replace query param when requested', async () => {
    const doc = {
      id: 'doc-replaced-1',
      workspace_id: 'ws-1',
      filename: 'manual.md',
      file_type: 'md',
      content_type: 'text/markdown',
      file_size_bytes: 128,
      chunk_count: 2,
      status: 'indexed',
      created_at: '2026-11-26T10:00:00Z',
    };

    globalThis.fetch = vi.fn().mockResolvedValueOnce({
      ok: true,
      status: 201,
      json: async () => doc,
    });

    const file = new File(['# Replaced'], 'manual.md', { type: 'text/markdown' });
    const res = await uploadDocuments('ws-1', [file], undefined, { onDuplicate: 'replace' });

    expect(res).toEqual([doc]);
    expect(globalThis.fetch).toHaveBeenCalledWith(
      '/api/workspaces/ws-1/documents/upload?on_duplicate=replace',
      expect.objectContaining({ method: 'POST' }),
    );
  });
});
