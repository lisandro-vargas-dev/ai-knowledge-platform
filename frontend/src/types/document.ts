export interface DocumentItem {
  id: string;
  workspace_id: string;
  filename: string;
  file_type: string;
  content_type: string;
  content_hash?: string | null;
  file_size_bytes: number;
  chunk_count: number;
  status: string;
  error_message?: string | null;
  created_at: string;
}

export interface DocumentListResponse {
  items: DocumentItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface DocumentChunkItem {
  id: string;
  chunk_index: number;
  content: string;
  character_count: number;
  has_embedding: boolean;
  metadata_json?: Record<string, unknown> | null;
  created_at: string;
}

export interface DocumentChunksResponse {
  document_id: string;
  filename: string;
  total_chunks: number;
  limit: number;
  offset: number;
  chunks: DocumentChunkItem[];
}

export type UploadFileStatus = 'pending' | 'uploading' | 'completed' | 'error';

export interface UploadProgressItem {
  filename: string;
  sizeBytes: number;
  status: UploadFileStatus;
  progress: number;
  error?: string;
}

export interface UploadProgressState {
  items: UploadProgressItem[];
  overallProgress: number;
}

export interface DuplicateConflictState {
  files: File[];
  existingDocumentId?: string;
  existingFilename?: string;
  message: string;
}
