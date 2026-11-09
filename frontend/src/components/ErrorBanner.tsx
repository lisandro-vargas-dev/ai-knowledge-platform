import React from 'react';
import { AlertCircle, RefreshCw, X } from 'lucide-react';
import type { ApiError } from '../api/client';

interface ErrorBannerProps {
  error: ApiError | null;
  onRetry: () => void;
  onDismiss: () => void;
  isRetrying?: boolean;
}

export const ErrorBanner: React.FC<ErrorBannerProps> = ({
  error,
  onRetry,
  onDismiss,
  isRetrying = false,
}) => {
  if (!error) {
    return null;
  }

  return (
    <div
      role="alert"
      data-testid="error-banner"
      className="border-t border-rose-800/80 bg-rose-950/80 text-rose-200 px-4 py-3 shadow-lg"
    >
      <div className="max-w-4xl mx-auto flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <div className="flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div className="space-y-1 text-xs sm:text-sm">
            <div className="flex items-center gap-2 flex-wrap">
              {error.status > 0 && (
                <span className="px-1.5 py-0.5 text-xs font-mono font-semibold rounded bg-rose-900 border border-rose-700 text-rose-300">
                  HTTP {error.status}
                </span>
              )}
              <span className="font-semibold text-rose-100">{error.message}</span>
            </div>
            {error.detail && (
              <p className="text-xs text-rose-300 font-mono break-all opacity-90">
                {error.detail}
              </p>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2 self-end sm:self-center shrink-0">
          {error.isRetryable && (
            <button
              type="button"
              onClick={onRetry}
              disabled={isRetrying}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md bg-rose-800 hover:bg-rose-700 text-white transition-colors disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isRetrying ? 'animate-spin' : ''}`} />
              <span>Retry</span>
            </button>
          )}
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss error"
            title="Dismiss error"
            className="p-1 rounded-md text-rose-300 hover:text-white hover:bg-rose-900/50 transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
};
