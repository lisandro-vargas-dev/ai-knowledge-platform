import { act, render, renderHook, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '../api/client';
import { DocumentManagerModal } from '../components/Documents/DocumentManagerModal';
import { useDocuments } from '../hooks/useDocuments';
import * as documentApi from '../services/documentApi';
import type { DocumentChunksResponse } from '../types/document';

vi.mock('../services/documentApi', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../services/documentApi')>();
  return {
    ...actual,
    fetchWorkspaceDocuments: vi.fn(),
    uploadDocuments: vi.fn(),
    deleteDocument: vi.fn(),
    fetchDocumentChunks: vi.fn(),
  };
});

describe('useDocuments & DocumentManagerModal Audit Hardening', () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(documentApi.fetchWorkspaceDocuments).mockResolvedValue([]);
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it('surfaces dismissible HTTP 413, 422, and 500 upload errors in DocumentManagerModal', async () => {
    vi.mocked(documentApi.uploadDocuments)
      .mockRejectedValueOnce(
        new ApiError(
          413,
          'Uploaded file exceeds the maximum allowed size of 20 MB.',
          'Uploaded file exceeds the maximum allowed size of 20 MB.',
          false,
        ),
      )
      .mockRejectedValueOnce(
        new ApiError(
          422,
          'Malformed or corrupted file "broken.pdf"',
          'Malformed or corrupted file "broken.pdf"',
          false,
        ),
      )
      .mockRejectedValueOnce(
        new ApiError(
          500,
          'Internal server error — failed to process request.',
          null,
          false,
        ),
      );

    function Harness() {
      const docs = useDocuments('ws-1');
      return (
        <DocumentManagerModal
          isOpen={true}
          workspaceName="Audit WS"
          documents={docs.documents}
          isLoading={docs.isLoading}
          isUploading={docs.isUploading}
          uploadProgress={docs.uploadProgress}
          deletingDocumentId={docs.deletingDocumentId}
          error={docs.error}
          inspectedDocumentId={docs.inspectedDocumentId}
          chunksData={docs.chunksData}
          isLoadingChunks={docs.isLoadingChunks}
          chunksError={docs.chunksError}
          onClose={vi.fn()}
          onRefresh={() => void docs.refreshDocuments()}
          onUploadFiles={docs.uploadFiles}
          onDeleteDocument={docs.removeDocument}
          onInspectChunks={docs.inspectChunks}
          onCloseChunkViewer={docs.closeChunkViewer}
          onClearError={docs.clearError}
          onClearChunksError={docs.clearChunksError}
        />
      );
    }

    render(<Harness />);

    const validFile = new File(['hello'], 'notes.txt', { type: 'text/plain' });
    const input = screen.getByTestId('document-file-input') as HTMLInputElement;

    // 1. HTTP 413 error
    await userEvent.upload(input, validFile);
    await waitFor(() => {
      expect(screen.getByTestId('document-manager-error')).toHaveTextContent(/20 MB/i);
    });
    await userEvent.click(screen.getByRole('button', { name: /dismiss document error/i }));
    expect(screen.queryByTestId('document-manager-error')).not.toBeInTheDocument();

    // 2. HTTP 422 error
    await userEvent.upload(input, validFile);
    await waitFor(() => {
      expect(screen.getByTestId('document-manager-error')).toHaveTextContent(
        /corrupted file/i,
      );
    });
    await userEvent.click(screen.getByRole('button', { name: /dismiss document error/i }));
    expect(screen.queryByTestId('document-manager-error')).not.toBeInTheDocument();

    // 3. HTTP 500 error
    await userEvent.upload(input, validFile);
    await waitFor(() => {
      expect(screen.getByTestId('document-manager-error')).toHaveTextContent(
        /internal server error/i,
      );
    });
    await userEvent.click(screen.getByRole('button', { name: /dismiss document error/i }));
    expect(screen.queryByTestId('document-manager-error')).not.toBeInTheDocument();
  });

  it('aborts in-flight list, upload, and chunk requests on unmount and avoids unmounted state updates', async () => {
    const listSignals: AbortSignal[] = [];
    const uploadSignals: AbortSignal[] = [];
    const chunkSignals: AbortSignal[] = [];

    let resolveUpload: (value: never[]) => void = () => {};
    let resolveChunks: (value: DocumentChunksResponse) => void = () => {};

    vi.mocked(documentApi.fetchWorkspaceDocuments).mockImplementation(
      async (_wsId, _limit, _offset, signal) => {
        if (signal) {
          listSignals.push(signal);
        }
        return [];
      },
    );
    vi.mocked(documentApi.uploadDocuments).mockImplementationOnce(
      async (_wsId, _files, signal) => {
        if (signal) {
          uploadSignals.push(signal);
        }
        return new Promise((resolve) => {
          resolveUpload = resolve;
        });
      },
    );
    vi.mocked(documentApi.fetchDocumentChunks).mockImplementationOnce(
      async (_docId, _limit, _offset, signal) => {
        if (signal) {
          chunkSignals.push(signal);
        }
        return new Promise((resolve) => {
          resolveChunks = resolve;
        });
      },
    );

    const consoleErrorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});

    const { result, unmount } = renderHook(() => useDocuments('ws-abort'));

    await waitFor(() => {
      expect(listSignals).toHaveLength(1);
    });

    const uploadFile = new File(['body'], 'slow.txt', { type: 'text/plain' });
    let uploadPromise!: Promise<unknown>;
    let chunksPromise!: Promise<void>;

    act(() => {
      uploadPromise = result.current.uploadFiles([uploadFile]);
      chunksPromise = result.current.inspectChunks('doc-1', 50, 0);
    });

    expect(uploadSignals).toHaveLength(1);
    expect(chunkSignals).toHaveLength(1);
    expect(uploadSignals[0].aborted).toBe(false);
    expect(chunkSignals[0].aborted).toBe(false);

    // Unmount hook while upload and chunk fetch are both in-flight
    unmount();

    expect(listSignals[0].aborted).toBe(true);
    expect(uploadSignals[0].aborted).toBe(true);
    expect(chunkSignals[0].aborted).toBe(true);

    // Resolve the dangling promises after unmount -> no errors or warnings
    await act(async () => {
      resolveUpload([]);
      resolveChunks({
        document_id: 'doc-1',
        filename: 'slow.txt',
        total_chunks: 1,
        limit: 50,
        offset: 0,
        chunks: [],
      });
      await Promise.all([uploadPromise, chunksPromise]);
    });

    expect(consoleErrorSpy).not.toHaveBeenCalled();
    consoleErrorSpy.mockRestore();
  });

  it('aborts active chunk fetch when closing ChunkViewerModal mid-request', async () => {
    let chunkSignal: AbortSignal | undefined;
    let rejectChunkFetch: (reason?: unknown) => void = () => {};

    vi.mocked(documentApi.fetchWorkspaceDocuments).mockResolvedValue([]);
    vi.mocked(documentApi.fetchDocumentChunks).mockImplementationOnce(
      async (_docId, _limit, _offset, signal) => {
        chunkSignal = signal;
        return new Promise((_resolve, reject) => {
          rejectChunkFetch = reject;
        });
      },
    );

    const { result } = renderHook(() => useDocuments('ws-chunks'));

    let inspectPromise!: Promise<void>;
    act(() => {
      inspectPromise = result.current.inspectChunks('doc-slow', 50, 0);
    });

    expect(result.current.isLoadingChunks).toBe(true);
    expect(chunkSignal?.aborted).toBe(false);

    act(() => {
      result.current.closeChunkViewer();
    });

    expect(chunkSignal?.aborted).toBe(true);
    expect(result.current.inspectedDocumentId).toBeNull();
    expect(result.current.isLoadingChunks).toBe(false);

    await act(async () => {
      rejectChunkFetch(new DOMException('The operation was aborted.', 'AbortError'));
      await inspectPromise;
    });

    expect(result.current.chunksError).toBeNull();
  });
});


describe('useDocuments Duplicate 409 Conflict & Targeted Citation Jump', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(documentApi.fetchWorkspaceDocuments).mockResolvedValue([]);
  });

  it('shows HTTP 409 conflict banner and retries with onDuplicate=replace when clicking Replace existing', async () => {
    vi.mocked(documentApi.uploadDocuments)
      .mockRejectedValueOnce(
        new ApiError(
          409,
          'Document already exists in workspace.',
          'Document already exists in workspace.',
          false,
          { existingDocumentId: 'doc-old-1', existingFilename: 'spec.pdf' },
        ),
      )
      .mockResolvedValueOnce([
        {
          id: 'doc-new-2',
          workspace_id: 'ws-dup',
          filename: 'spec.pdf',
          file_type: 'pdf',
          content_type: 'application/pdf',
          file_size_bytes: 200,
          chunk_count: 3,
          status: 'indexed',
          created_at: '2026-11-26T10:00:00Z',
        },
      ]);

    function ConflictHarness() {
      const docs = useDocuments('ws-dup');
      return (
        <DocumentManagerModal
          isOpen={true}
          workspaceName="Dup WS"
          documents={docs.documents}
          isLoading={docs.isLoading}
          isUploading={docs.isUploading}
          uploadProgress={docs.uploadProgress}
          duplicateConflict={docs.duplicateConflict}
          onReplaceDuplicate={docs.replaceDuplicateUpload}
          onDismissDuplicateConflict={docs.dismissDuplicateConflict}
          deletingDocumentId={docs.deletingDocumentId}
          error={docs.error}
          inspectedDocumentId={docs.inspectedDocumentId}
          highlightedChunkIndex={docs.highlightedChunkIndex}
          chunksData={docs.chunksData}
          isLoadingChunks={docs.isLoadingChunks}
          chunksError={docs.chunksError}
          onClose={vi.fn()}
          onRefresh={() => void docs.refreshDocuments()}
          onUploadFiles={docs.uploadFiles}
          onDeleteDocument={docs.removeDocument}
          onInspectChunks={docs.inspectChunks}
          onCloseChunkViewer={docs.closeChunkViewer}
          onClearError={docs.clearError}
          onClearChunksError={docs.clearChunksError}
        />
      );
    }

    render(<ConflictHarness />);

    const pdfFile = new File(['%PDF-1.4\ncontent'], 'spec.pdf', { type: 'application/pdf' });
    const input = screen.getByTestId('document-file-input') as HTMLInputElement;
    await userEvent.upload(input, pdfFile);

    await waitFor(() => {
      expect(screen.getByTestId('duplicate-conflict-banner')).toHaveTextContent(
        /Existing file: "spec\.pdf"/,
      );
    });
    // Generic error banner suppressed while duplicate conflict action banner is shown
    expect(screen.queryByTestId('document-manager-error')).not.toBeInTheDocument();

    await userEvent.click(screen.getByTestId('replace-duplicate-button'));

    await waitFor(() => {
      expect(documentApi.uploadDocuments).toHaveBeenNthCalledWith(
        2,
        'ws-dup',
        [pdfFile],
        expect.any(AbortSignal),
        { onDuplicate: 'replace' },
      );
    });
    await waitFor(() => {
      expect(screen.queryByTestId('duplicate-conflict-banner')).not.toBeInTheDocument();
    });
  });

  it('computes exact page offset and highlightedChunkIndex when inspectCitation receives targetChunkIndex', async () => {
    vi.mocked(documentApi.fetchDocumentChunks).mockResolvedValueOnce({
      document_id: 'doc-jump',
      filename: 'book.pdf',
      total_chunks: 120,
      limit: 20,
      offset: 40,
      chunks: [
        {
          id: 'c-45',
          chunk_index: 45,
          content: 'Target chunk 45 text.',
          character_count: 21,
          has_embedding: true,
          created_at: '2026-11-26T10:00:00Z',
        },
      ],
    });

    const { result } = renderHook(() => useDocuments('ws-jump'));

    let outcome: string | undefined;
    await act(async () => {
      outcome = await result.current.inspectCitation('doc-jump', {
        limit: 20,
        targetChunkIndex: 45,
      });
    });

    expect(outcome).toBe('found');
    expect(documentApi.fetchDocumentChunks).toHaveBeenCalledWith(
      'doc-jump',
      20,
      40,
      expect.any(AbortSignal),
    );
    expect(result.current.highlightedChunkIndex).toBe(45);
  });
});
