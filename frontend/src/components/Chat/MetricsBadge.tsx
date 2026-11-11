import React, { useId, useState } from 'react';
import { Activity, ChevronDown, ChevronUp, Coins, Database } from 'lucide-react';
import type { RAGMetrics } from '../../types/chat';

interface MetricsBadgeProps {
  metrics: RAGMetrics;
}

const SEARCH_MODE_META: Record<string, { label: string; className: string }> = {
  hybrid: {
    label: 'Hybrid',
    className: 'bg-indigo-950/80 text-indigo-300 border-indigo-700/70',
  },
  semantic: {
    label: 'Semantic',
    className: 'bg-emerald-950/80 text-emerald-300 border-emerald-700/70',
  },
  lexical: {
    label: 'Lexical',
    className: 'bg-amber-950/80 text-amber-300 border-amber-700/70',
  },
};

function sanitizeNonNegative(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    return 0;
  }
  return value;
}

function sanitizeCount(value: unknown): number {
  return Math.max(0, Math.round(sanitizeNonNegative(value)));
}

function resolveSearchModeBadge(mode: unknown): { label: string; className: string } {
  if (typeof mode === 'string') {
    const normalized = mode.trim().toLowerCase();
    if (normalized in SEARCH_MODE_META) {
      return SEARCH_MODE_META[normalized];
    }
    if (normalized) {
      return {
        label: normalized.charAt(0).toUpperCase() + normalized.slice(1),
        className: 'bg-slate-900 text-slate-300 border-slate-700',
      };
    }
  }
  return {
    label: 'Unknown',
    className: 'bg-slate-900 text-slate-300 border-slate-700',
  };
}

export const MetricsBadge: React.FC<MetricsBadgeProps> = ({ metrics }) => {
  const [isExpanded, setIsExpanded] = useState(false);
  const detailsId = useId();

  const denseRetrievalMs = sanitizeNonNegative(metrics.dense_retrieval_ms);
  const lexicalRetrievalMs = sanitizeNonNegative(metrics.lexical_retrieval_ms);
  const rerankMs = sanitizeNonNegative(metrics.rerank_ms);
  const totalRetrievalMs = sanitizeNonNegative(metrics.total_retrieval_ms);
  const ttftMs = sanitizeNonNegative(metrics.ttft_ms);
  const llmGenerationMs = sanitizeNonNegative(metrics.llm_generation_ms);
  const totalDurationMs = sanitizeNonNegative(metrics.total_duration_ms);
  const promptTokens = sanitizeCount(metrics.prompt_tokens);
  const completionTokens = sanitizeCount(metrics.completion_tokens);
  const totalTokens = sanitizeCount(metrics.total_tokens);
  const tokensPerSecond = sanitizeNonNegative(metrics.tokens_per_second);
  const chunksRetrieved = sanitizeCount(metrics.chunks_retrieved);
  const modeBadge = resolveSearchModeBadge(metrics.search_mode);

  return (
    <div data-testid="metrics-badge" className="pt-2 border-t border-slate-800/80 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-950/70 border border-slate-800/90 px-3 py-1.5 text-[11px]">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <span
            data-testid="metrics-search-mode"
            className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold uppercase tracking-wide shrink-0 ${modeBadge.className}`}
          >
            {modeBadge.label}
          </span>
          <span
            data-testid="metrics-summary"
            className="font-mono text-slate-300 truncate"
          >
            <span aria-hidden="true">⚡ </span>
            {Math.round(totalDurationMs)}ms · TTFT {Math.round(ttftMs)}ms · {totalTokens} tokens (
            {tokensPerSecond.toFixed(1)} tok/s)
          </span>
        </div>

        <button
          type="button"
          onClick={() => setIsExpanded((prev) => !prev)}
          aria-expanded={isExpanded}
          aria-controls={detailsId}
          data-testid="metrics-toggle"
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-slate-700/90 bg-slate-900 hover:bg-slate-800 text-slate-300 hover:text-white text-[10px] font-medium transition-colors cursor-pointer shrink-0"
        >
          <span>{isExpanded ? 'Hide metrics' : 'Metrics'}</span>
          {isExpanded ? (
            <ChevronUp className="w-3 h-3 text-indigo-400" />
          ) : (
            <ChevronDown className="w-3 h-3 text-indigo-400" />
          )}
        </button>
      </div>

      {isExpanded && (
        <div
          id={detailsId}
          data-testid="metrics-details"
          className="rounded-lg bg-slate-950/85 border border-slate-800/90 p-3 text-xs space-y-3"
        >
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {/* Retrieval Pipeline Grid */}
            <div className="rounded-md border border-slate-800/80 bg-slate-900/50 p-2.5 space-y-1.5">
              <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wide text-indigo-300">
                <Database className="w-3 h-3" />
                <span>Retrieval Pipeline</span>
              </div>
              <dl className="grid grid-cols-2 gap-x-2 gap-y-1 text-[11px]">
                <dt className="text-slate-400">Dense Search</dt>
                <dd className="font-mono text-right text-slate-200">
                  {denseRetrievalMs.toFixed(1)} ms
                </dd>
                <dt className="text-slate-400">Lexical (BM25)</dt>
                <dd className="font-mono text-right text-slate-200">
                  {lexicalRetrievalMs.toFixed(1)} ms
                </dd>
                <dt className="text-slate-400">RRF Rerank</dt>
                <dd className="font-mono text-right text-slate-200">
                  {rerankMs.toFixed(1)} ms
                </dd>
                <dt className="text-slate-400">Total Retrieval</dt>
                <dd className="font-mono text-right text-indigo-300 font-medium">
                  {totalRetrievalMs.toFixed(1)} ms
                </dd>
                <dt className="text-slate-400">Injected Chunks</dt>
                <dd className="font-mono text-right text-slate-200">{chunksRetrieved}</dd>
              </dl>
            </div>

            {/* Generation Pipeline Grid */}
            <div className="rounded-md border border-slate-800/80 bg-slate-900/50 p-2.5 space-y-1.5">
              <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wide text-emerald-300">
                <Activity className="w-3 h-3" />
                <span>Generation Pipeline</span>
              </div>
              <dl className="grid grid-cols-2 gap-x-2 gap-y-1 text-[11px]">
                <dt className="text-slate-400">TTFT (Time to First Token)</dt>
                <dd className="font-mono text-right text-slate-200">
                  {ttftMs.toFixed(1)} ms
                </dd>
                <dt className="text-slate-400">LLM Streaming</dt>
                <dd className="font-mono text-right text-slate-200">
                  {llmGenerationMs.toFixed(1)} ms
                </dd>
                <dt className="text-slate-400">Total Pipeline</dt>
                <dd className="font-mono text-right text-emerald-300 font-medium">
                  {totalDurationMs.toFixed(1)} ms
                </dd>
                <dt className="text-slate-400">Speed</dt>
                <dd className="font-mono text-right text-slate-200">
                  {tokensPerSecond.toFixed(1)} tok/s
                </dd>
              </dl>
            </div>
          </div>

          {/* Token Usage Breakdown */}
          <div className="rounded-md border border-slate-800/80 bg-slate-900/50 p-2.5 space-y-1.5">
            <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wide text-amber-300">
              <Coins className="w-3 h-3" />
              <span>Token Usage Breakdown</span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-[11px]">
              <div className="flex items-center justify-between sm:block rounded bg-slate-950/60 px-2 py-1 border border-slate-800/60">
                <span className="text-slate-400 block">Context Prompt Tokens</span>
                <span className="font-mono text-slate-200 font-medium">{promptTokens}</span>
              </div>
              <div className="flex items-center justify-between sm:block rounded bg-slate-950/60 px-2 py-1 border border-slate-800/60">
                <span className="text-slate-400 block">Completion Tokens</span>
                <span className="font-mono text-slate-200 font-medium">{completionTokens}</span>
              </div>
              <div className="flex items-center justify-between sm:block rounded bg-slate-950/60 px-2 py-1 border border-slate-800/60">
                <span className="text-slate-400 block">Total Consumed Tokens</span>
                <span className="font-mono text-amber-300 font-medium">{totalTokens}</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
