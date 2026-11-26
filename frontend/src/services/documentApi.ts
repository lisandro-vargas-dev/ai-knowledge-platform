import { requestApiJson } from '../api/client';
import type {
  DocumentChunksResponse,
  DocumentItem,
  DocumentListResponse,
} from '../types/document';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

export interface UploadDocumentsOptions {
  onDuplicate?: 'reject' | 'replace';
}

export async function fetchWorkspaceDocuments(
  workspaceId: string,
  limit = 100,
  offset = 0,
  signal?: AbortSignal,
): Promise<DocumentItem[]> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  const payload = await requestApiJson<DocumentListResponse | DocumentItem[]>(
    `${API_BASE_URL}/workspaces/${encodeURIComponent(workspaceId)}/documents?${params.toString()}`,
    signal ? { signal } : undefined,
  );
  if (Array.isArray(payload)) {
    return payload;
  }
  return Array.isArray(payload.items) ? payload.items : [];
}

export async function uploadDocuments(
  workspaceId: string,
  files: File[],
  signal?: AbortSignal,
  options?: UploadDocumentsOptions,
): Promise<DocumentItem[]> {
  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file);
  }

  const init: RequestInit = {
    method: 'POST',
    body: formData,
  };
  if (signal) {
    init.signal = signal;
  }

  const query = options?.onDuplicate === 'replace' ? '?on_duplicate=replace' : '';
  const payload = await requestApiJson<DocumentItem | DocumentItem[]>(
    `${API_BASE_URL}/workspaces/${encodeURIComponent(workspaceId)}/documents/upload${query}`,
    init,
  );
  return Array.isArray(payload) ? payload : [payload];
}

export async function deleteDocument(
  workspaceId: string,
  documentId: string,
  signal?: AbortSignal,
): Promise<void> {
  const init: RequestInit = {
    method: 'DELETE',
  };
  if (signal) {
    init.signal = signal;
  }

  await requestApiJson<void>(
    `${API_BASE_URL}/workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(documentId)}`,
    init,
  );
}

export async function fetchDocumentChunks(
  documentId: string,
  limit = 50,
  offset = 0,
  signal?: AbortSignal,
): Promise<DocumentChunksResponse> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  return requestApiJson<DocumentChunksResponse>(
    `${API_BASE_URL}/documents/${encodeURIComponent(documentId)}/chunks?${params.toString()}`,
    signal ? { signal } : undefined,
  );
}
