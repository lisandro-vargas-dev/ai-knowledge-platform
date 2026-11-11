import React, { useState } from 'react';
import { Eye, FileText, Loader2, Trash2 } from 'lucide-react';
import type { DocumentItem } from '../../types/document';

interface DocumentTableProps {
  documents: DocumentItem[];
  isLoading?: boolean;
  deletingDocumentId?: string | null;
  onInspectChunks: (documentId: string) => void;
  onDeleteDocument: (documentId: string) => void | Promise<unknown>;
}

function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return '0 B';
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const DocumentTable: React.FC<DocumentTableProps> = ({
  documents,
  isLoading = false,
  deletingDocumentId = null,
  onInspectChunks,
  onDeleteDocument,
}) => {
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  if (isLoading && documents.length === 0) {
    return (
      <div
        data-testid="documents-loading"
        className="flex items-center justify-center gap-2 py-8 text-xs text-slate-400"
      >
        <Loader2 className="w-4 h-4 animate-spin text-indigo-400" />
        <span>Loading workspace documents...</span>
      </div>
    );
  }

  if (documents.length === 0) {
    return (
      <div
        data-testid="documents-empty-state"
        className="rounded-xl border border-slate-800 bg-slate-950/50 py-10 px-4 text-center space-y-1.5"
      >
        <FileText className="w-7 h-7 text-slate-600 mx-auto" />
        <p className="text-sm font-medium text-slate-300">No documents uploaded yet</p>
        <p className="text-xs text-slate-500">
          Upload PDF, TXT, or Markdown files above to index them into this workspace.
        </p>
      </div>
    );
  }

  return (
    <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/60">
      <table className="w-full text-left border-collapse text-xs">
        <thead>
          <tr className="border-b border-slate-800 bg-slate-900/80 text-[11px] uppercase tracking-wider text-slate-400">
            <th className="py-2.5 px-3 font-semibold">Document</th>
            <th className="py-2.5 px-3 font-semibold">Type</th>
            <th className="py-2.5 px-3 font-semibold">Size</th>
            <th className="py-2.5 px-3 font-semibold">Chunks</th>
            <th className="py-2.5 px-3 font-semibold">Uploaded</th>
            <th className="py-2.5 px-3 font-semibold text-right">Actions</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-800/80">
          {documents.map((doc) => {
            const isDeleting = deletingDocumentId === doc.id;
            const isConfirming = confirmDeleteId === doc.id;

            return (
              <tr
                key={doc.id}
                data-testid={`document-row-${doc.id}`}
                className="hover:bg-slate-900/50 transition-colors"
              >
                <td className="py-2.5 px-3 max-w-[240px]">
                  <div className="flex items-center gap-2 min-w-0">
                    <FileText className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                    <span
                      className="font-medium text-slate-200 truncate"
                      title={doc.filename}
                    >
                      {doc.filename}
                    </span>
                    {doc.status === 'failed' && (
                      <span className="px-1.5 py-0.5 rounded bg-rose-950 text-rose-300 border border-rose-800 text-[10px] shrink-0">
                        Failed
                      </span>
                    )}
                  </div>
                </td>
                <td className="py-2.5 px-3">
                  <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 font-mono text-[10px] uppercase">
                    {doc.file_type}
                  </span>
                </td>
                <td className="py-2.5 px-3 font-mono text-slate-300">
                  {formatFileSize(doc.file_size_bytes)}
                </td>
                <td className="py-2.5 px-3 font-mono text-slate-300">
                  {doc.chunk_count}
                </td>
                <td className="py-2.5 px-3 text-slate-400 whitespace-nowrap">
                  {new Date(doc.created_at).toLocaleDateString([], {
                    year: 'numeric',
                    month: 'short',
                    day: 'numeric',
                  })}
                </td>
                <td className="py-2.5 px-3 text-right whitespace-nowrap">
                  {isConfirming ? (
                    <div className="inline-flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          setConfirmDeleteId(null);
                          void onDeleteDocument(doc.id);
                        }}
                        aria-label={`Confirm delete ${doc.filename}`}
                        className="px-2 py-1 rounded bg-rose-700 hover:bg-rose-600 text-white text-[11px] font-medium transition-colors cursor-pointer"
                      >
                        Confirm
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        aria-label={`Cancel delete ${doc.filename}`}
                        className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-[11px] transition-colors cursor-pointer"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <div className="inline-flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => onInspectChunks(doc.id)}
                        disabled={isDeleting}
                        aria-label={`Inspect chunks for ${doc.filename}`}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-indigo-300 hover:text-white border border-slate-700 text-[11px] font-medium transition-colors cursor-pointer disabled:opacity-40"
                      >
                        <Eye className="w-3 h-3" />
                        <span>Inspect Chunks</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(doc.id)}
                        disabled={isDeleting}
                        aria-label={`Delete ${doc.filename}`}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-rose-950/70 text-slate-300 hover:text-rose-300 border border-slate-700 hover:border-rose-800 text-[11px] font-medium transition-colors cursor-pointer disabled:opacity-40"
                      >
                        {isDeleting ? (
                          <Loader2 className="w-3 h-3 animate-spin" />
                        ) : (
                          <Trash2 className="w-3 h-3" />
                        )}
                        <span>Delete</span>
                      </button>
                    </div>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
};
