import React, { useEffect } from 'react';
import {
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  Cpu,
  FileText,
  Loader2,
  X,
} from 'lucide-react';
import type { DocumentChunksResponse } from '../../types/document';

interface ChunkViewerModalProps {
  isOpen: boolean;
  chunksData: DocumentChunksResponse | null;
  isLoading?: boolean;
  error?: string | null;
  onClose: () => void;
  onPageChange: (nextOffset: number) => void;
  onClearError?: () => void;
}

export const ChunkViewerModal: React.FC<ChunkViewerModalProps> = ({
  isOpen,
  chunksData,
  isLoading = false,
  error = null,
  onClose,
  onPageChange,
  onClearError,
}) => {
  useEffect(() => {
    if (!isOpen) {
      return;
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen, onClose]);

  if (!isOpen) {
    return null;
  }

  const total = chunksData?.total_chunks ?? 0;
  const limit = chunksData?.limit ?? 50;
  const offset = chunksData?.offset ?? 0;
  const chunks = chunksData?.chunks ?? [];
  const hasPrevious = offset > 0;
  const hasNext = offset + limit < total;
  const rangeStart = total === 0 ? 0 : offset + 1;
  const rangeEnd = Math.min(offset + chunks.length, total);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="chunk-viewer-title"
      data-testid="chunk-viewer-modal"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-xs p-4"
    >
      <div className="w-full max-w-3xl max-h-[85vh] flex flex-col rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between gap-3 px-5 py-3.5 border-b border-slate-800 bg-slate-900/95">
          <div className="flex items-center gap-2.5 min-w-0">
            <FileText className="w-4 h-4 text-indigo-400 shrink-0" />
            <h3
              id="chunk-viewer-title"
              className="text-sm font-semibold text-white truncate"
            >
              {chunksData?.filename ? `Chunks — ${chunksData.filename}` : 'Chunk Inspector'}
            </h3>
            {chunksData && (
              <span
                data-testid="chunk-total-badge"
                className="px-2 py-0.5 rounded-full bg-indigo-950 text-indigo-300 border border-indigo-800 text-[11px] font-mono shrink-0"
              >
                {chunksData.total_chunks} total
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close chunk inspector"
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-3">
          {isLoading ? (
            <div
              data-testid="chunks-loading"
              className="flex items-center justify-center gap-2 py-12 text-xs text-slate-400"
            >
              <Loader2 className="w-4 h-4 animate-spin text-indigo-400" />
              <span>Loading document chunks...</span>
            </div>
          ) : error ? (
            <div
              role="alert"
              data-testid="chunks-error"
              className="flex items-start justify-between gap-2 rounded-lg border border-rose-800 bg-rose-950/50 p-3 text-xs text-rose-300"
            >
              <div className="flex items-start gap-2">
                <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                <span>{error}</span>
              </div>
              {onClearError && (
                <button
                  type="button"
                  onClick={onClearError}
                  aria-label="Dismiss chunk error"
                  className="text-rose-400 hover:text-white transition-colors cursor-pointer shrink-0"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          ) : chunks.length === 0 ? (
            <div
              data-testid="chunks-empty"
              className="py-10 text-center text-xs text-slate-500"
            >
              No chunks were generated for this document.
            </div>
          ) : (
            chunks.map((chunk) => (
              <article
                key={chunk.id}
                data-testid="chunk-card"
                className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5 space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                  <span className="font-semibold text-indigo-300 font-mono">
                    Chunk #{chunk.chunk_index}
                  </span>
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-300 font-mono">
                      {chunk.character_count} chars
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] font-medium ${
                        chunk.has_embedding
                          ? 'bg-emerald-950/60 text-emerald-300 border-emerald-800/80'
                          : 'bg-slate-900 text-slate-400 border-slate-800'
                      }`}
                    >
                      <Cpu className="w-3 h-3" />
                      {chunk.has_embedding ? 'Embedded' : 'No Embedding'}
                    </span>
                  </div>
                </div>
                <pre className="whitespace-pre-wrap break-words font-mono text-xs text-slate-200 leading-relaxed">
                  {chunk.content}
                </pre>
              </article>
            ))
          )}
        </div>

        {/* Footer Pagination */}
        <div className="flex items-center justify-between gap-3 px-5 py-3 border-t border-slate-800 bg-slate-900/95 text-xs">
          <span className="text-slate-400 font-mono">
            {total > 0 ? `Showing ${rangeStart}–${rangeEnd} of ${total}` : '0 chunks'}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onPageChange(Math.max(0, offset - limit))}
              disabled={!hasPrevious || isLoading}
              aria-label="Previous chunks page"
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
              <span>Previous</span>
            </button>
            <button
              type="button"
              onClick={() => onPageChange(offset + limit)}
              disabled={!hasNext || isLoading}
              aria-label="Next chunks page"
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <span>Next</span>
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
