import React, { useEffect } from 'react';
import { AlertCircle, FolderOpen, RefreshCw, X } from 'lucide-react';
import { DEFAULT_CHUNK_PAGE_SIZE } from '../../hooks/useDocuments';
import type {
  DocumentChunksResponse,
  DocumentItem,
  DuplicateConflictState,
  UploadProgressState,
} from '../../types/document';
import { ChunkViewerModal } from './ChunkViewerModal';
import { DocumentTable } from './DocumentTable';
import { DocumentUploader } from './DocumentUploader';

interface DocumentManagerModalProps {
  isOpen: boolean;
  workspaceName?: string;
  documents: DocumentItem[];
  isLoading: boolean;
  isUploading: boolean;
  uploadProgress: UploadProgressState | null;
  duplicateConflict?: DuplicateConflictState | null;
  onReplaceDuplicate?: () => void | Promise<unknown>;
  onDismissDuplicateConflict?: () => void;
  deletingDocumentId: string | null;
  error: string | null;
  inspectedDocumentId: string | null;
  highlightedChunkIndex?: number | null;
  chunksData: DocumentChunksResponse | null;
  isLoadingChunks: boolean;
  chunksError: string | null;
  onClose: () => void;
  onRefresh: () => void;
  onUploadFiles: (files: File[]) => void | Promise<unknown>;
  onDeleteDocument: (documentId: string) => void | Promise<unknown>;
  onInspectChunks: (
    documentId: string,
    limit?: number,
    offset?: number,
  ) => void | Promise<unknown>;
  onCloseChunkViewer: () => void;
  onClearError: () => void;
  onClearChunksError?: () => void;
}

export const DocumentManagerModal: React.FC<DocumentManagerModalProps> = ({
  isOpen,
  workspaceName,
  documents,
  isLoading,
  isUploading,
  uploadProgress,
  duplicateConflict = null,
  onReplaceDuplicate,
  onDismissDuplicateConflict,
  deletingDocumentId,
  error,
  inspectedDocumentId,
  highlightedChunkIndex = null,
  chunksData,
  isLoadingChunks,
  chunksError,
  onClose,
  onRefresh,
  onUploadFiles,
  onDeleteDocument,
  onInspectChunks,
  onCloseChunkViewer,
  onClearError,
  onClearChunksError,
}) => {
  const isChunkViewerOpen = inspectedDocumentId !== null;

  useEffect(() => {
    if (!isOpen || isChunkViewerOpen) {
      return;
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen, isChunkViewerOpen, onClose]);

  if (!isOpen) {
    return null;
  }

  return (
    <>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="document-manager-title"
        data-testid="document-manager-modal"
        onClick={(e) => {
          if (e.target === e.currentTarget) {
            onClose();
          }
        }}
        className="fixed inset-0 z-40 flex items-center justify-center bg-slate-950/75 backdrop-blur-xs p-4"
      >
        <div className="w-full max-w-4xl max-h-[90vh] flex flex-col rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl overflow-hidden">
          {/* Header */}
          <div className="flex items-center justify-between gap-3 px-5 py-4 border-b border-slate-800 bg-slate-900/95">
            <div className="flex items-center gap-2.5 min-w-0">
              <FolderOpen className="w-5 h-5 text-indigo-400 shrink-0" />
              <div className="min-w-0">
                <h2
                  id="document-manager-title"
                  className="text-sm font-semibold text-white truncate"
                >
                  Workspace Document Manager
                  {workspaceName ? ` — ${workspaceName}` : ''}
                </h2>
                <p className="text-[11px] text-slate-400">
                  Upload, inspect generated chunks, or remove indexed workspace documents.
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={onRefresh}
                disabled={isLoading}
                aria-label="Refresh workspace documents"
                title="Refresh documents"
                className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white border border-slate-700 transition-colors cursor-pointer disabled:opacity-50"
              >
                <RefreshCw
                  className={`w-4 h-4 ${isLoading ? 'animate-spin' : ''}`}
                />
              </button>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close document manager"
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* Content */}
          <div className="flex-1 overflow-y-auto p-5 space-y-5">
            <DocumentUploader
              onUpload={onUploadFiles}
              isUploading={isUploading}
              uploadProgress={uploadProgress}
              duplicateConflict={duplicateConflict}
              onReplaceDuplicate={onReplaceDuplicate}
              onDismissDuplicateConflict={onDismissDuplicateConflict}
            />

            {error && !duplicateConflict && (
              <div
                role="alert"
                data-testid="document-manager-error"
                className="flex items-center justify-between gap-2 rounded-lg border border-rose-800/80 bg-rose-950/50 px-3 py-2 text-xs text-rose-300"
              >
                <div className="flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
                  <span>{error}</span>
                </div>
                <button
                  type="button"
                  onClick={onClearError}
                  aria-label="Dismiss document error"
                  className="text-rose-400 hover:text-white transition-colors cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <h3 className="font-semibold text-slate-200">
                  Indexed Documents ({documents.length})
                </h3>
              </div>
              <DocumentTable
                documents={documents}
                isLoading={isLoading}
                deletingDocumentId={deletingDocumentId}
                onInspectChunks={(docId) =>
                  void onInspectChunks(docId, DEFAULT_CHUNK_PAGE_SIZE, 0)
                }
                onDeleteDocument={onDeleteDocument}
              />
            </div>
          </div>
        </div>
      </div>

      <ChunkViewerModal
        isOpen={isChunkViewerOpen}
        chunksData={chunksData}
        targetChunkIndex={highlightedChunkIndex}
        isLoading={isLoadingChunks}
        error={chunksError}
        onClose={onCloseChunkViewer}
        onClearError={onClearChunksError}
        onPageChange={(nextOffset) => {
          if (inspectedDocumentId) {
            void onInspectChunks(
              inspectedDocumentId,
              chunksData?.limit ?? DEFAULT_CHUNK_PAGE_SIZE,
              nextOffset,
            );
          }
        }}
      />
    </>
  );
};
