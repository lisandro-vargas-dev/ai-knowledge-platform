import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError, isAbortError } from '../api/client';
import {
  deleteDocument as apiDeleteDocument,
  fetchDocumentChunks as apiFetchDocumentChunks,
  fetchWorkspaceDocuments as apiFetchWorkspaceDocuments,
  uploadDocuments as apiUploadDocuments,
} from '../services/documentApi';
import type {
  DocumentChunksResponse,
  DocumentItem,
  DuplicateConflictState,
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
    if (err.detail && err.message && err.detail !== err.message) {
      return `${err.message} (${err.detail})`;
    }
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
  const [duplicateConflict, setDuplicateConflict] = useState<DuplicateConflictState | null>(
    null,
  );
  const [deletingDocumentId, setDeletingDocumentId] = useState<string | null>(null);
  const [deletedDocumentIds, setDeletedDocumentIds] = useState<Set<string>>(() => new Set());
  const [error, setError] = useState<string | null>(null);

  const [inspectedDocumentId, setInspectedDocumentId] = useState<string | null>(null);
  const [highlightedChunkIndex, setHighlightedChunkIndex] = useState<number | null>(null);
  const [chunksData, setChunksData] = useState<DocumentChunksResponse | null>(null);
  const [isLoadingChunks, setIsLoadingChunks] = useState<boolean>(false);
  const [chunksError, setChunksError] = useState<string | null>(null);

  const isMountedRef = useRef<boolean>(true);
  const workspaceIdRef = useRef<string>(workspaceId);
  const listSeqRef = useRef<number>(0);
  const chunkSeqRef = useRef<number>(0);
  const listAbortRef = useRef<AbortController | null>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const deleteAbortRef = useRef<AbortController | null>(null);
  const chunkAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      listAbortRef.current?.abort();
      uploadAbortRef.current?.abort();
      deleteAbortRef.current?.abort();
      chunkAbortRef.current?.abort();
    };
  }, []);

  if (workspaceId !== prevWorkspaceId) {
    setPrevWorkspaceId(workspaceId);
    setDocuments([]);
    setIsLoading(Boolean(workspaceId));
    setIsUploading(false);
    setDeletingDocumentId(null);
    setDeletedDocumentIds(new Set());
    setError(null);
    setDuplicateConflict(null);
    setInspectedDocumentId(null);
    setHighlightedChunkIndex(null);
    setChunksData(null);
    setIsLoadingChunks(false);
    setChunksError(null);
    setUploadProgress(null);
  }

  const refreshDocuments = useCallback(async () => {
    const targetWorkspaceId = workspaceId;
    const seq = ++listSeqRef.current;
    listAbortRef.current?.abort();
    if (!targetWorkspaceId) {
      listAbortRef.current = null;
      if (isMountedRef.current) {
        setDocuments([]);
        setIsLoading(false);
        setError(null);
      }
      return;
    }

    const controller = new AbortController();
    listAbortRef.current = controller;
    setIsLoading(true);
    setError(null);
    try {
      const items = await apiFetchWorkspaceDocuments(
        targetWorkspaceId,
        100,
        0,
        controller.signal,
      );
      if (
        isMountedRef.current &&
        !controller.signal.aborted &&
        workspaceIdRef.current === targetWorkspaceId &&
        seq === listSeqRef.current
      ) {
        setDocuments(items);
      }
    } catch (err) {
      if (isAbortError(err, controller.signal)) {
        return;
      }
      if (
        isMountedRef.current &&
        workspaceIdRef.current === targetWorkspaceId &&
        seq === listSeqRef.current
      ) {
        setError(toErrorMessage(err, 'Failed to load workspace documents.'));
      }
    } finally {
      if (listAbortRef.current === controller) {
        listAbortRef.current = null;
      }
      if (
        isMountedRef.current &&
        !controller.signal.aborted &&
        workspaceIdRef.current === targetWorkspaceId &&
        seq === listSeqRef.current
      ) {
        setIsLoading(false);
      }
    }
  }, [workspaceId]);

  useEffect(() => {
    workspaceIdRef.current = workspaceId;
    let active = true;
    const seq = ++listSeqRef.current;
    chunkSeqRef.current += 1;

    listAbortRef.current?.abort();
    uploadAbortRef.current?.abort();
    deleteAbortRef.current?.abort();
    chunkAbortRef.current?.abort();
    uploadAbortRef.current = null;
    deleteAbortRef.current = null;
    chunkAbortRef.current = null;

    if (!workspaceId) {
      listAbortRef.current = null;
      return () => {
        active = false;
      };
    }

    const controller = new AbortController();
    listAbortRef.current = controller;

    void apiFetchWorkspaceDocuments(workspaceId, 100, 0, controller.signal)
      .then((items) => {
        if (
          active &&
          isMountedRef.current &&
          !controller.signal.aborted &&
          seq === listSeqRef.current
        ) {
          setDocuments(items);
        }
      })
      .catch((err) => {
        if (isAbortError(err, controller.signal)) {
          return;
        }
        if (active && isMountedRef.current && seq === listSeqRef.current) {
          setError(toErrorMessage(err, 'Failed to load workspace documents.'));
        }
      })
      .finally(() => {
        if (listAbortRef.current === controller) {
          listAbortRef.current = null;
        }
        if (
          active &&
          isMountedRef.current &&
          !controller.signal.aborted &&
          seq === listSeqRef.current
        ) {
          setIsLoading(false);
        }
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [workspaceId]);

  const executeUpload = useCallback(
    async (
      valid: File[],
      priorValidationErrors: string[],
      onDuplicate: 'reject' | 'replace' = 'reject',
    ): Promise<DocumentItem[]> => {
      const targetWorkspaceId = workspaceId;
      uploadAbortRef.current?.abort();
      const controller = new AbortController();
      uploadAbortRef.current = controller;

      setIsUploading(true);
      setDuplicateConflict(null);
      setError(priorValidationErrors.length > 0 ? priorValidationErrors.join(' ') : null);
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
        const uploaded =
          onDuplicate === 'replace'
            ? await apiUploadDocuments(targetWorkspaceId, valid, controller.signal, {
                onDuplicate: 'replace',
              })
            : await apiUploadDocuments(targetWorkspaceId, valid, controller.signal);
        if (
          !isMountedRef.current ||
          controller.signal.aborted ||
          workspaceIdRef.current !== targetWorkspaceId
        ) {
          return [];
        }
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
        if (
          isAbortError(err, controller.signal) ||
          !isMountedRef.current ||
          workspaceIdRef.current !== targetWorkspaceId
        ) {
          return [];
        }
        const message = toErrorMessage(err, 'Failed to upload documents.');
        if (err instanceof ApiError && err.status === 409) {
          setDuplicateConflict({
            files: valid,
            existingDocumentId: err.existingDocumentId,
            existingFilename: err.existingFilename,
            message,
          });
        }
        setError(
          priorValidationErrors.length > 0
            ? `${priorValidationErrors.join(' ')} ${message}`
            : message,
        );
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
        if (uploadAbortRef.current === controller) {
          uploadAbortRef.current = null;
        }
        if (
          isMountedRef.current &&
          !controller.signal.aborted &&
          workspaceIdRef.current === targetWorkspaceId
        ) {
          setIsUploading(false);
        }
      }
    },
    [workspaceId, refreshDocuments],
  );

  const uploadFiles = useCallback(
    async (files: File[]): Promise<DocumentItem[]> => {
      const targetWorkspaceId = workspaceId;
      if (!targetWorkspaceId) {
        if (isMountedRef.current) {
          setError('Please select a workspace before uploading documents.');
        }
        return [];
      }
      if (files.length === 0) {
        return [];
      }

      const { valid, errors } = validateDocumentFiles(files);
      if (valid.length === 0) {
        if (isMountedRef.current) {
          setError(errors.join(' '));
        }
        return [];
      }

      return executeUpload(valid, errors, 'reject');
    },
    [workspaceId, executeUpload],
  );

  const replaceDuplicateUpload = useCallback(async (): Promise<DocumentItem[]> => {
    if (!workspaceId || !duplicateConflict || duplicateConflict.files.length === 0) {
      return [];
    }
    return executeUpload(duplicateConflict.files, [], 'replace');
  }, [workspaceId, duplicateConflict, executeUpload]);

  const dismissDuplicateConflict = useCallback(() => {
    setDuplicateConflict(null);
    setError(null);
  }, []);

  const removeDocument = useCallback(
    async (documentId: string): Promise<boolean> => {
      const targetWorkspaceId = workspaceId;
      if (!targetWorkspaceId) {
        return false;
      }

      deleteAbortRef.current?.abort();
      const controller = new AbortController();
      deleteAbortRef.current = controller;

      const snapshot = documents;
      setDeletingDocumentId(documentId);
      setError(null);
      setDocuments((prev) => prev.filter((doc) => doc.id !== documentId));

      try {
        await apiDeleteDocument(targetWorkspaceId, documentId, controller.signal);
        if (
          !isMountedRef.current ||
          controller.signal.aborted ||
          workspaceIdRef.current !== targetWorkspaceId
        ) {
          return false;
        }
        setDeletedDocumentIds((prev) => {
          const next = new Set(prev);
          next.add(documentId);
          return next;
        });
        if (inspectedDocumentId === documentId) {
          chunkSeqRef.current += 1;
          chunkAbortRef.current?.abort();
          chunkAbortRef.current = null;
          setInspectedDocumentId(null);
          setHighlightedChunkIndex(null);
          setChunksData(null);
          setChunksError(null);
          setIsLoadingChunks(false);
        }
        return true;
      } catch (err) {
        if (
          isAbortError(err, controller.signal) ||
          !isMountedRef.current ||
          workspaceIdRef.current !== targetWorkspaceId
        ) {
          return false;
        }
        setDocuments(snapshot);
        setError(toErrorMessage(err, 'Failed to delete document.'));
        return false;
      } finally {
        if (deleteAbortRef.current === controller) {
          deleteAbortRef.current = null;
        }
        if (
          isMountedRef.current &&
          !controller.signal.aborted &&
          workspaceIdRef.current === targetWorkspaceId
        ) {
          setDeletingDocumentId(null);
        }
      }
    },
    [workspaceId, documents, inspectedDocumentId],
  );

  const inspectChunks = useCallback(
    async (
      documentId: string,
      limit = DEFAULT_CHUNK_PAGE_SIZE,
      offset = 0,
      preserveHighlight = false,
    ): Promise<void> => {
      const seq = ++chunkSeqRef.current;
      chunkAbortRef.current?.abort();
      const controller = new AbortController();
      chunkAbortRef.current = controller;

      setInspectedDocumentId(documentId);
      if (!preserveHighlight) {
        setHighlightedChunkIndex(null);
      }
      setIsLoadingChunks(true);
      setChunksError(null);

      try {
        const response = await apiFetchDocumentChunks(
          documentId,
          limit,
          offset,
          controller.signal,
        );
        if (
          isMountedRef.current &&
          !controller.signal.aborted &&
          seq === chunkSeqRef.current
        ) {
          setChunksData(response);
        }
      } catch (err) {
        if (isAbortError(err, controller.signal)) {
          return;
        }
        if (isMountedRef.current && seq === chunkSeqRef.current) {
          setChunksError(toErrorMessage(err, 'Failed to load document chunks.'));
        }
      } finally {
        if (chunkAbortRef.current === controller) {
          chunkAbortRef.current = null;
        }
        if (
          isMountedRef.current &&
          !controller.signal.aborted &&
          seq === chunkSeqRef.current
        ) {
          setIsLoadingChunks(false);
        }
      }
    },
    [],
  );

  const inspectCitation = useCallback(
    async (
      documentId: string,
      limitOrOptions:
        | number
        | { limit?: number; targetChunkIndex?: number | null } = DEFAULT_CHUNK_PAGE_SIZE,
      offsetArg = 0,
    ): Promise<'found' | 'not_found' | 'aborted'> => {
      if (!documentId || deletedDocumentIds.has(documentId)) {
        return 'not_found';
      }

      const limit =
        typeof limitOrOptions === 'number'
          ? limitOrOptions
          : (limitOrOptions.limit ?? DEFAULT_CHUNK_PAGE_SIZE);
      const targetChunkIndex =
        typeof limitOrOptions === 'object' && limitOrOptions !== null
          ? (limitOrOptions.targetChunkIndex ?? null)
          : null;
      const resolvedOffset =
        targetChunkIndex !== null && targetChunkIndex >= 0
          ? Math.floor(targetChunkIndex / limit) * limit
          : offsetArg;

      const seq = ++chunkSeqRef.current;
      chunkAbortRef.current?.abort();
      const controller = new AbortController();
      chunkAbortRef.current = controller;

      try {
        const response = await apiFetchDocumentChunks(
          documentId,
          limit,
          resolvedOffset,
          controller.signal,
        );
        if (
          !isMountedRef.current ||
          controller.signal.aborted ||
          seq !== chunkSeqRef.current
        ) {
          return 'aborted';
        }
        setInspectedDocumentId(documentId);
        setHighlightedChunkIndex(targetChunkIndex);
        setChunksData(response);
        setChunksError(null);
        setIsLoadingChunks(false);
        return 'found';
      } catch (err) {
        if (isAbortError(err, controller.signal)) {
          return 'aborted';
        }
        if (err instanceof ApiError && err.status === 404) {
          if (isMountedRef.current) {
            setDeletedDocumentIds((prev) => {
              const next = new Set(prev);
              next.add(documentId);
              return next;
            });
          }
          return 'not_found';
        }
        throw err;
      } finally {
        if (chunkAbortRef.current === controller) {
          chunkAbortRef.current = null;
        }
      }
    },
    [deletedDocumentIds],
  );

  const closeChunkViewer = useCallback(() => {
    chunkSeqRef.current += 1;
    chunkAbortRef.current?.abort();
    chunkAbortRef.current = null;
    if (!isMountedRef.current) {
      return;
    }
    setInspectedDocumentId(null);
    setHighlightedChunkIndex(null);
    setChunksData(null);
    setChunksError(null);
    setIsLoadingChunks(false);
  }, []);

  const clearError = useCallback(() => {
    setError(null);
    setDuplicateConflict(null);
  }, []);

  const clearChunksError = useCallback(() => {
    setChunksError(null);
  }, []);

  return {
    documents,
    isLoading,
    isUploading,
    uploadProgress,
    duplicateConflict,
    deletingDocumentId,
    deletedDocumentIds,
    error,
    inspectedDocumentId,
    highlightedChunkIndex,
    chunksData,
    isLoadingChunks,
    chunksError,
    refreshDocuments,
    uploadFiles,
    replaceDuplicateUpload,
    dismissDuplicateConflict,
    removeDocument,
    inspectChunks,
    inspectCitation,
    closeChunkViewer,
    clearError,
    clearChunksError,
  };
}
