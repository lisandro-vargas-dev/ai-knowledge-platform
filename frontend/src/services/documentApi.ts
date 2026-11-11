import { ApiError, parseErrorResponse } from '../api/client';
import type {
  DocumentChunksResponse,
  DocumentItem,
  DocumentListResponse,
} from '../types/document';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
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

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export async function fetchWorkspaceDocuments(
  workspaceId: string,
  limit = 100,
  offset = 0,
): Promise<DocumentItem[]> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  const payload = await requestJson<DocumentListResponse | DocumentItem[]>(
    `/workspaces/${encodeURIComponent(workspaceId)}/documents?${params.toString()}`,
  );
  if (Array.isArray(payload)) {
    return payload;
  }
  return Array.isArray(payload.items) ? payload.items : [];
}

export async function uploadDocuments(
  workspaceId: string,
  files: File[],
): Promise<DocumentItem[]> {
  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file);
  }

  const payload = await requestJson<DocumentItem | DocumentItem[]>(
    `/workspaces/${encodeURIComponent(workspaceId)}/documents/upload`,
    {
      method: 'POST',
      body: formData,
    },
  );
  return Array.isArray(payload) ? payload : [payload];
}

export async function deleteDocument(
  workspaceId: string,
  documentId: string,
): Promise<void> {
  await requestJson<void>(
    `/workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(documentId)}`,
    {
      method: 'DELETE',
    },
  );
}

export async function fetchDocumentChunks(
  documentId: string,
  limit = 50,
  offset = 0,
): Promise<DocumentChunksResponse> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  return requestJson<DocumentChunksResponse>(
    `/documents/${encodeURIComponent(documentId)}/chunks?${params.toString()}`,
  );
}

export const listDocuments = fetchWorkspaceDocuments;
export const getDocumentChunks = fetchDocumentChunks;
