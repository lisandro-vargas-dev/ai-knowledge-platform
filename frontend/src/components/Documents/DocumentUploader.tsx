import React, { useRef, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  FileUp,
  Loader2,
  RefreshCw,
  UploadCloud,
  X,
} from 'lucide-react';
import { validateDocumentFiles } from '../../hooks/useDocuments';
import type { DuplicateConflictState, UploadProgressState } from '../../types/document';

interface DocumentUploaderProps {
  onUpload: (files: File[]) => void | Promise<unknown>;
  isUploading?: boolean;
  uploadProgress?: UploadProgressState | null;
  duplicateConflict?: DuplicateConflictState | null;
  onReplaceDuplicate?: () => void | Promise<unknown>;
  onDismissDuplicateConflict?: () => void;
  disabled?: boolean;
}

export const DocumentUploader: React.FC<DocumentUploaderProps> = ({
  onUpload,
  isUploading = false,
  uploadProgress = null,
  duplicateConflict = null,
  onReplaceDuplicate,
  onDismissDuplicateConflict,
  disabled = false,
}) => {
  const [isDragging, setIsDragging] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleSelectedFiles = (fileList: FileList | File[]) => {
    const incoming = Array.from(fileList);
    if (incoming.length === 0) {
      return;
    }

    const { valid, errors } = validateDocumentFiles(incoming);
    setValidationError(errors.length > 0 ? errors.join(' ') : null);

    if (valid.length > 0) {
      void onUpload(valid);
    }
  };

  const handleDragEnter = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled && !isUploading) {
      setIsDragging(true);
    }
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled && !isUploading && !isDragging) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.currentTarget.contains(e.relatedTarget as Node | null)) {
      return;
    }
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (disabled || isUploading) {
      return;
    }
    if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
      handleSelectedFiles(e.dataTransfer.files);
    }
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleSelectedFiles(e.target.files);
    }
    e.target.value = '';
  };

  return (
    <div className="space-y-3">
      <div
        data-testid="document-dropzone"
        data-dragging={isDragging ? 'true' : 'false'}
        onDragEnter={handleDragEnter}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`rounded-xl border-2 border-dashed p-5 text-center transition-colors ${
          isDragging
            ? 'border-indigo-400 bg-indigo-950/40'
            : 'border-slate-700 bg-slate-950/60 hover:border-slate-600'
        } ${disabled || isUploading ? 'opacity-60 pointer-events-none' : ''}`}
      >
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown"
          aria-label="Upload documents"
          data-testid="document-file-input"
          onChange={handleInputChange}
          disabled={disabled || isUploading}
          className="hidden"
        />

        <div className="flex flex-col items-center gap-2">
          <div
            className={`w-10 h-10 rounded-lg flex items-center justify-center ${
              isDragging
                ? 'bg-indigo-600 text-white'
                : 'bg-slate-800 text-indigo-400 border border-slate-700'
            }`}
          >
            {isUploading ? (
              <Loader2 className="w-5 h-5 animate-spin" />
            ) : (
              <UploadCloud className="w-5 h-5" />
            )}
          </div>

          <div className="space-y-0.5">
            <p className="text-sm font-medium text-slate-200">
              {isDragging
                ? 'Drop files here to ingest'
                : 'Drag and drop files here, or browse'}
            </p>
            <p className="text-xs text-slate-400">
              PDF, TXT, MD up to 20 MB per file
            </p>
          </div>

          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={disabled || isUploading}
            className="mt-1 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium shadow-sm transition-colors cursor-pointer disabled:opacity-50"
          >
            <FileUp className="w-3.5 h-3.5" />
            <span>{isUploading ? 'Uploading...' : 'Select Files'}</span>
          </button>
        </div>
      </div>

      {validationError && (
        <div
          role="alert"
          data-testid="upload-validation-error"
          className="flex items-start justify-between gap-2 rounded-lg border border-rose-800/80 bg-rose-950/50 px-3 py-2 text-xs text-rose-300"
        >
          <div className="flex items-start gap-2">
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
            <span>{validationError}</span>
          </div>
          <button
            type="button"
            onClick={() => setValidationError(null)}
            aria-label="Dismiss upload validation error"
            className="text-rose-400 hover:text-white transition-colors cursor-pointer shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {uploadProgress && uploadProgress.items.length > 0 && (
        <div
          data-testid="upload-progress-list"
          className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3"
        >
          {uploadProgress.items.map((item, index) => (
            <div key={`${item.filename}-${index}`} className="space-y-1 text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-200 font-medium truncate">
                  {item.filename}
                </span>
                <span className="inline-flex items-center gap-1 text-[11px] text-slate-400 shrink-0">
                  {item.status === 'uploading' && (
                    <>
                      <Loader2 className="w-3 h-3 animate-spin text-indigo-400" />
                      <span>Ingesting...</span>
                    </>
                  )}
                  {item.status === 'completed' && (
                    <>
                      <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                      <span className="text-emerald-400">Indexed</span>
                    </>
                  )}
                  {item.status === 'error' && (
                    <span className="text-rose-400" title={item.error}>
                      Failed
                    </span>
                  )}
                </span>
              </div>
              <div
                role="progressbar"
                aria-valuenow={item.progress}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-label={`Upload progress for ${item.filename}`}
                className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden"
              >
                <div
                  className={`h-full transition-all duration-300 ${
                    item.status === 'error'
                      ? 'bg-rose-500'
                      : item.status === 'completed'
                        ? 'bg-emerald-500'
                        : 'bg-indigo-500'
                  }`}
                  style={{ width: `${item.progress}%` }}
                />
              </div>
              {item.status === 'error' && item.error && (
                <p className="text-[11px] text-rose-300 break-words">{item.error}</p>
              )}
            </div>
          ))}
        </div>
      )}

      {duplicateConflict && (
        <div
          role="alert"
          data-testid="duplicate-conflict-banner"
          className="rounded-lg border border-amber-700/80 bg-amber-950/40 px-3 py-2.5 text-xs text-amber-200 space-y-2"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
              <div className="space-y-0.5">
                <p className="font-semibold text-amber-100">
                  Duplicate Document Detected (409 Conflict)
                </p>
                <p className="text-[11px] text-amber-200/90">
                  {duplicateConflict.message}
                  {duplicateConflict.existingFilename
                    ? ` Existing file: "${duplicateConflict.existingFilename}".`
                    : ''}
                </p>
              </div>
            </div>
            {onDismissDuplicateConflict && (
              <button
                type="button"
                onClick={onDismissDuplicateConflict}
                aria-label="Dismiss duplicate conflict"
                className="text-amber-300 hover:text-white transition-colors cursor-pointer shrink-0"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
          <div className="flex items-center justify-end gap-2">
            {onDismissDuplicateConflict && (
              <button
                type="button"
                onClick={onDismissDuplicateConflict}
                disabled={isUploading}
                className="px-2.5 py-1 rounded border border-amber-700/70 bg-slate-900/70 hover:bg-slate-800 text-slate-200 text-[11px] font-medium transition-colors cursor-pointer disabled:opacity-50"
              >
                Cancel
              </button>
            )}
            {onReplaceDuplicate && (
              <button
                type="button"
                data-testid="replace-duplicate-button"
                onClick={() => void onReplaceDuplicate()}
                disabled={isUploading}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-amber-600 hover:bg-amber-500 text-slate-950 text-[11px] font-semibold transition-colors cursor-pointer disabled:opacity-50"
              >
                <RefreshCw className={`w-3 h-3 ${isUploading ? 'animate-spin' : ''}`} />
                <span>Replace existing</span>
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
