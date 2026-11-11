import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError } from '../api/client';
import {
  deleteDocument as apiDeleteDocument,
  fetchDocumentChunks as apiFetchDocumentChunks,
  fetchWorkspaceDocuments as apiFetchWorkspaceDocuments,
  uploadDocuments as apiUploadDocuments,
} from '../services/documentApi';
import type {
  DocumentChunksResponse,
  DocumentItem,
  UploadProgressState,
} from '../types/document';

export const ALLOWED_DOCUMENT_EXTENSIONS = ['.pdf', '.txt', '.md'] as const;
export const MAX_DOCUMENT_SIZE_BYTES = 20 * 1024 * 1024; // 20 MB
export const DEFAULT_CHUNK_PAGE_SIZE = 50;

export function getFileExtension(filename: string): string {
  const idx = filename.lastIndexOf('.');
  return idx >= 0 ? filename.slice(idx).toLowerCase() : '';
}

export function validateDocumentFiles(files: File[]): {
  valid: File[];
  errors: string[];
} {
  const valid: File[] = [];
  const errors: string[] = [];

  for (const file of files) {
    const ext = getFileExtension(file.name);
    if (
      !ALLOWED_DOCUMENT_EXTENSIONS.includes(
        ext as (typeof ALLOWED_DOCUMENT_EXTENSIONS)[number],
      )
    ) {
      errors.push(
        `"${file.name}" has unsupported file type. Allowed formats: PDF, TXT, MD.`,
      );
      continue;
    }
    if (file.size === 0) {
      errors.push(`"${file.name}" is empty (0 bytes).`);
      continue;
    }
    if (file.size > MAX_DOCUMENT_SIZE_BYTES) {
      errors.push(`"${file.name}" exceeds the 20 MB maximum file size limit.`);
      continue;
    }
    valid.push(file);
  }

  return { valid, errors };
}

function toErrorMessage(err: unknown, fallback: string): string {
  if (err instanceof ApiError) {
    return err.detail || err.message || fallback;
  }
  return err instanceof Error ? err.message : fallback;
}

export function useDocuments(workspaceId: string) {
  const [prevWorkspaceId, setPrevWorkspaceId] = useState<string>(workspaceId);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(Boolean(workspaceId));
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [uploadProgress, setUploadProgress] = useState<UploadProgressState | null>(null);
  const [deletingDocumentId, setDeletingDocumentId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [inspectedDocumentId, setInspectedDocumentId] = useState<string | null>(null);
  const [chunksData, setChunksData] = useState<DocumentChunksResponse | null>(null);
  const [isLoadingChunks, setIsLoadingChunks] = useState<boolean>(false);
  const [chunksError, setChunksError] = useState<string | null>(null);

  const listSeqRef = useRef<number>(0);
  const chunkSeqRef = useRef<number>(0);

  if (workspaceId !== prevWorkspaceId) {
    setPrevWorkspaceId(workspaceId);
    setDocuments([]);
    setIsLoading(Boolean(workspaceId));
    setError(null);
    setInspectedDocumentId(null);
    setChunksData(null);
    setChunksError(null);
    setUploadProgress(null);
  }

  const refreshDocuments = useCallback(async () => {
    const seq = ++listSeqRef.current;
    if (!workspaceId) {
      setDocuments([]);
      setIsLoading(false);
      setError(null);
      return;
    }

    setIsLoading(true);
    setError(null);
    try {
      const items = await apiFetchWorkspaceDocuments(workspaceId);
      if (seq === listSeqRef.current) {
        setDocuments(items);
      }
    } catch (err) {
      if (seq === listSeqRef.current) {
        setError(toErrorMessage(err, 'Failed to load workspace documents.'));
      }
    } finally {
      if (seq === listSeqRef.current) {
        setIsLoading(false);
      }
    }
  }, [workspaceId]);

  useEffect(() => {
    let active = true;
    const seq = ++listSeqRef.current;
    chunkSeqRef.current += 1;

    if (!workspaceId) {
      return () => {
        active = false;
      };
    }

    void apiFetchWorkspaceDocuments(workspaceId)
      .then((items) => {
        if (active && seq === listSeqRef.current) {
          setDocuments(items);
        }
      })
      .catch((err) => {
        if (active && seq === listSeqRef.current) {
          setError(toErrorMessage(err, 'Failed to load workspace documents.'));
        }
      })
      .finally(() => {
        if (active && seq === listSeqRef.current) {
          setIsLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, [workspaceId]);

  const uploadFiles = useCallback(
    async (files: File[]): Promise<DocumentItem[]> => {
      if (!workspaceId) {
        setError('Please select a workspace before uploading documents.');
        return [];
      }
      if (files.length === 0) {
        return [];
      }

      const { valid, errors } = validateDocumentFiles(files);
      if (valid.length === 0) {
        setError(errors.join(' '));
        return [];
      }

      setIsUploading(true);
      setError(errors.length > 0 ? errors.join(' ') : null);
      setUploadProgress({
        overallProgress: 25,
        items: valid.map((f) => ({
          filename: f.name,
          sizeBytes: f.size,
          status: 'uploading',
          progress: 40,
        })),
      });

      try {
        const uploaded = await apiUploadDocuments(workspaceId, valid);
        setUploadProgress({
          overallProgress: 100,
          items: valid.map((f) => ({
            filename: f.name,
            sizeBytes: f.size,
            status: 'completed',
            progress: 100,
          })),
        });
        await refreshDocuments();
        return uploaded;
      } catch (err) {
        const message = toErrorMessage(err, 'Failed to upload documents.');
        setError(errors.length > 0 ? `${errors.join(' ')} ${message}` : message);
        setUploadProgress({
          overallProgress: 0,
          items: valid.map((f) => ({
            filename: f.name,
            sizeBytes: f.size,
            status: 'error',
            progress: 0,
            error: message,
          })),
        });
        return [];
      } finally {
        setIsUploading(false);
      }
    },
    [workspaceId, refreshDocuments],
  );

  const removeDocument = useCallback(
    async (documentId: string): Promise<boolean> => {
      if (!workspaceId) {
        return false;
      }
      const snapshot = documents;
      setDeletingDocumentId(documentId);
      setError(null);
      setDocuments((prev) => prev.filter((doc) => doc.id !== documentId));

      try {
        await apiDeleteDocument(workspaceId, documentId);
        if (inspectedDocumentId === documentId) {
          chunkSeqRef.current += 1;
          setInspectedDocumentId(null);
          setChunksData(null);
          setChunksError(null);
        }
        return true;
      } catch (err) {
        setDocuments(snapshot);
        setError(toErrorMessage(err, 'Failed to delete document.'));
        return false;
      } finally {
        setDeletingDocumentId(null);
      }
    },
    [workspaceId, documents, inspectedDocumentId],
  );

  const inspectChunks = useCallback(
    async (
      documentId: string,
      limit = DEFAULT_CHUNK_PAGE_SIZE,
      offset = 0,
    ): Promise<void> => {
      const seq = ++chunkSeqRef.current;
      setInspectedDocumentId(documentId);
      setIsLoadingChunks(true);
      setChunksError(null);

      try {
        const response = await apiFetchDocumentChunks(documentId, limit, offset);
        if (seq === chunkSeqRef.current) {
          setChunksData(response);
        }
      } catch (err) {
        if (seq === chunkSeqRef.current) {
          setChunksError(toErrorMessage(err, 'Failed to load document chunks.'));
        }
      } finally {
        if (seq === chunkSeqRef.current) {
          setIsLoadingChunks(false);
        }
      }
    },
    [],
  );

  const closeChunkViewer = useCallback(() => {
    chunkSeqRef.current += 1;
    setInspectedDocumentId(null);
    setChunksData(null);
    setChunksError(null);
    setIsLoadingChunks(false);
  }, []);

  const clearError = useCallback(() => {
    setError(null);
  }, []);

  return {
    documents,
    isLoading,
    isUploading,
    uploadProgress,
    deletingDocumentId,
    error,
    inspectedDocumentId,
    chunksData,
    isLoadingChunks,
    chunksError,
    refreshDocuments,
    uploadFiles,
    removeDocument,
    inspectChunks,
    closeChunkViewer,
    clearError,
  };
}
