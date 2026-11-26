import React, { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import {
  AlertCircle,
  AlertTriangle,
  Bot,
  Cpu,
  Eye,
  FileText,
  Loader2,
  User,
  X,
} from 'lucide-react';
import { ApiError } from '../api/client';
import { fetchDocumentChunks } from '../services/documentApi';
import type { RAGSourceCitation, SearchMode, UIMessage } from '../types/chat';
import type { DocumentChunksResponse } from '../types/document';
import { MetricsBadge } from './Chat/MetricsBadge';

const MATCH_TYPE_BADGES: Record<SearchMode, { label: string; className: string }> = {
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

const ALLOWED_MARKDOWN_ELEMENTS = [
  'p',
  'br',
  'strong',
  'em',
  'del',
  'code',
  'pre',
  'blockquote',
  'ul',
  'ol',
  'li',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'hr',
  'a',
  'table',
  'thead',
  'tbody',
  'tr',
  'th',
  'td',
];

function stripControlChars(value: string): string {
  return Array.from(value)
    .filter((ch) => {
      const code = ch.charCodeAt(0);
      return code > 0x1f && code !== 0x7f;
    })
    .join('');
}

function sanitizeMarkdownUrl(url: string): string {
  const normalized = stripControlChars(url).trim();
  if (!normalized || normalized.startsWith('//')) {
    return '';
  }
  if (
    normalized.startsWith('#') ||
    normalized.startsWith('/') ||
    normalized.startsWith('./') ||
    normalized.startsWith('../')
  ) {
    return normalized;
  }

  try {
    const parsed = new URL(normalized);
    if (
      parsed.protocol === 'http:' ||
      parsed.protocol === 'https:' ||
      parsed.protocol === 'mailto:'
    ) {
      return parsed.toString();
    }
    return '';
  } catch {
    const colonIndex = normalized.indexOf(':');
    if (colonIndex === -1) {
      return normalized;
    }
    const delimiterCandidates = [
      normalized.indexOf('/'),
      normalized.indexOf('?'),
      normalized.indexOf('#'),
    ].filter((idx) => idx !== -1);
    const firstDelimiter =
      delimiterCandidates.length > 0 ? Math.min(...delimiterCandidates) : -1;
    if (firstDelimiter !== -1 && colonIndex > firstDelimiter) {
      return normalized;
    }
    return '';
  }
}

function isHttp404Error(err: unknown): boolean {
  if (err instanceof ApiError) {
    return err.status === 404;
  }
  if (typeof err === 'object' && err !== null && 'status' in err) {
    return (err as { status?: unknown }).status === 404;
  }
  return false;
}

interface MessageItemProps {
  message: UIMessage;
  removedDocumentIds?: ReadonlySet<string>;
  onInspectCitation?: (
    source: RAGSourceCitation,
  ) => Promise<'found' | 'not_found' | 'aborted' | void>;
}

export const MessageItem: React.FC<MessageItemProps> = ({
  message,
  removedDocumentIds,
  onInspectCitation,
}) => {
  const isUser = message.role === 'user';
  const [inspectingKey, setInspectingKey] = useState<string | null>(null);
  const [missingKeys, setMissingKeys] = useState<Record<string, boolean>>({});
  const [inspectErrors, setInspectErrors] = useState<Record<string, string>>({});
  const [inlineChunksByKey, setInlineChunksByKey] = useState<
    Record<string, DocumentChunksResponse>
  >({});

  const isMountedRef = useRef<boolean>(true);
  const inspectAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      inspectAbortRef.current?.abort();
    };
  }, []);

  const handleInspectCitation = async (
    source: RAGSourceCitation,
    citationKey: string,
  ) => {
    if (inlineChunksByKey[citationKey]) {
      setInlineChunksByKey((prev) => {
        const next = { ...prev };
        delete next[citationKey];
        return next;
      });
      return;
    }

    setInspectErrors((prev) => {
      if (!prev[citationKey]) {
        return prev;
      }
      const next = { ...prev };
      delete next[citationKey];
      return next;
    });

    if (!source.document_id || removedDocumentIds?.has(source.document_id)) {
      setMissingKeys((prev) => ({ ...prev, [citationKey]: true }));
      return;
    }

    inspectAbortRef.current?.abort();
    const controller = new AbortController();
    inspectAbortRef.current = controller;
    setInspectingKey(citationKey);

    try {
      if (onInspectCitation) {
        const outcome = await onInspectCitation(source);
        if (!isMountedRef.current || controller.signal.aborted) {
          return;
        }
        if (outcome === 'not_found') {
          setMissingKeys((prev) => ({ ...prev, [citationKey]: true }));
        }
        return;
      }

      const pageOffset =
        typeof source.chunk_index === 'number' && source.chunk_index >= 0
          ? Math.floor(source.chunk_index / 50) * 50
          : 0;
      const response = await fetchDocumentChunks(
        source.document_id,
        50,
        pageOffset,
        controller.signal,
      );
      if (!isMountedRef.current || controller.signal.aborted) {
        return;
      }
      setInlineChunksByKey((prev) => ({ ...prev, [citationKey]: response }));
    } catch (err) {
      if (
        controller.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        return;
      }
      if (!isMountedRef.current) {
        return;
      }
      if (isHttp404Error(err)) {
        setMissingKeys((prev) => ({ ...prev, [citationKey]: true }));
      } else {
        const errorMessage =
          err instanceof ApiError
            ? err.detail || err.message
            : err instanceof Error
              ? err.message
              : 'Unable to inspect source document chunks.';
        setInspectErrors((prev) => ({ ...prev, [citationKey]: errorMessage }));
      }
    } finally {
      if (inspectAbortRef.current === controller) {
        inspectAbortRef.current = null;
      }
      if (isMountedRef.current) {
        setInspectingKey((current) => (current === citationKey ? null : current));
      }
    }
  };

  return (
    <div
      data-testid={`message-${message.role}`}
      className={`flex gap-3 py-4 px-4 rounded-xl transition-colors ${
        isUser
          ? 'bg-indigo-950/30 border border-indigo-900/40 ml-4 md:ml-12'
          : 'bg-slate-900/60 border border-slate-800/80 mr-4 md:mr-12'
      }`}
    >
      {/* Avatar */}
      <div
        className={`w-8 h-8 rounded-lg flex items-center justify-center shrink-0 text-white font-medium shadow-sm ${
          isUser
            ? 'bg-indigo-600 shadow-indigo-600/30'
            : 'bg-slate-700 shadow-slate-700/30 text-indigo-300'
        }`}
      >
        {isUser ? <User className="w-4 h-4" /> : <Bot className="w-4 h-4" />}
      </div>

      {/* Message content */}
      <div className="flex-1 overflow-hidden space-y-2">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span className="font-semibold text-slate-300">
            {isUser ? 'You' : 'Assistant'}
          </span>
          <span className="text-[10px] opacity-70">
            {new Date(message.createdAt).toLocaleTimeString([], {
              hour: '2-digit',
              minute: '2-digit',
            })}
          </span>
        </div>

        <div data-testid="message-markdown-body" className="text-sm text-slate-100 leading-relaxed">
          {isUser ? (
            <p className="whitespace-pre-wrap">{message.content}</p>
          ) : message.content ? (
            <ReactMarkdown
              skipHtml={false}
              allowedElements={ALLOWED_MARKDOWN_ELEMENTS}
              urlTransform={sanitizeMarkdownUrl}
              components={{
                p: ({ children }) => <p className="mb-2 last:mb-0 leading-relaxed">{children}</p>,
                a: ({ href, children }) => {
                  const safeHref = typeof href === 'string' ? sanitizeMarkdownUrl(href) : '';
                  if (!safeHref) {
                    return (
                      <span className="text-slate-300 underline decoration-dotted">
                        {children}
                      </span>
                    );
                  }
                  return (
                    <a
                      href={safeHref}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-indigo-300 underline hover:text-indigo-200 transition-colors"
                    >
                      {children}
                    </a>
                  );
                },
                code: ({ children, className }) => (
                  <code
                    className={`bg-slate-950/80 px-1 py-0.5 rounded font-mono text-xs text-indigo-300 border border-slate-800 ${
                      className ?? ''
                    }`.trim()}
                  >
                    {children}
                  </code>
                ),
                pre: ({ children }) => (
                  <pre className="bg-slate-950 rounded-lg p-3 overflow-x-auto my-2 border border-slate-800 text-xs font-mono text-slate-200">
                    {children}
                  </pre>
                ),
                blockquote: ({ children }) => (
                  <blockquote className="border-l-2 border-indigo-500/60 pl-3 my-2 text-slate-300 italic">
                    {children}
                  </blockquote>
                ),
                ul: ({ children }) => (
                  <ul className="list-disc list-inside mb-2 space-y-1">{children}</ul>
                ),
                ol: ({ children }) => (
                  <ol className="list-decimal list-inside mb-2 space-y-1">{children}</ol>
                ),
                li: ({ children }) => <li className="text-slate-200">{children}</li>,
              }}
            >
              {message.content}
            </ReactMarkdown>
          ) : message.isStreaming ? (
            <span className="inline-flex items-center gap-2 text-xs text-slate-400">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-indigo-400" />
              <span>Streaming response...</span>
            </span>
          ) : null}
          {!isUser && message.isStreaming && message.content && (
            <span
              data-testid="streaming-cursor"
              className="inline-block w-2 h-4 ml-1 align-middle bg-indigo-400 animate-pulse rounded-xs"
            />
          )}
        </div>

        {/* RAG Telemetry & Performance Badge */}
        {!isUser && message.metrics && <MetricsBadge metrics={message.metrics} />}

        {/* Retrieved RAG Source Citations */}
        {!isUser && message.sources && message.sources.length > 0 && (
          <div
            data-testid="message-sources"
            className="pt-2 border-t border-slate-800/80 space-y-2"
          >
            <div className="flex items-center gap-1.5 text-[11px] font-semibold text-indigo-300 uppercase tracking-wide">
              <FileText className="w-3.5 h-3.5" />
              <span>Sources ({message.sources.length})</span>
            </div>
            <div className="grid grid-cols-1 gap-2">
              {message.sources.map((source, index) => {
                const citationKey = `${message.id}-${source.chunk_id}-${index}`;
                const matchBadge = source.match_type
                  ? MATCH_TYPE_BADGES[source.match_type]
                  : undefined;
                const relevanceScore =
                  typeof source.similarity_score === 'number'
                    ? source.similarity_score
                    : typeof source.combined_score === 'number'
                      ? source.combined_score
                      : null;
                const isInspecting = inspectingKey === citationKey;
                const isMissing = Boolean(missingKeys[citationKey]);
                const inspectError = inspectErrors[citationKey];
                const inlineChunks = inlineChunksByKey[citationKey];
                const meta = source.metadata_json ?? null;
                const isFicha =
                  source.chunk_index === 0 ||
                  meta?.chunk_type === 'document_ficha' ||
                  meta?.injected_as_ficha === true;
                const sectionHeading =
                  typeof meta?.section_heading === 'string' && meta.section_heading.trim()
                    ? meta.section_heading.trim()
                    : null;
                const pageNumber =
                  typeof meta?.page_number === 'number' && Number.isFinite(meta.page_number)
                    ? meta.page_number
                    : null;
                const expandedRange =
                  meta?.neighbor_expanded === true &&
                  Array.isArray(meta?.expanded_chunk_range) &&
                  meta.expanded_chunk_range.length === 2
                    ? (meta.expanded_chunk_range as [number, number])
                    : null;

                return (
                  <div
                    key={`${source.chunk_id}-${index}`}
                    data-testid="source-citation-item"
                    className="rounded-lg bg-slate-950/70 border border-slate-800/90 px-3 py-2 text-xs space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-2 text-[11px]">
                      <span className="font-medium text-slate-200 truncate">
                        [Source {index + 1}] {source.document_name}
                        {typeof source.chunk_index === 'number'
                          ? ` (Chunk #${source.chunk_index})`
                          : ''}
                      </span>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {matchBadge && (
                          <span
                            data-testid="source-match-badge"
                            className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold uppercase tracking-wide ${matchBadge.className}`}
                          >
                            {matchBadge.label}
                          </span>
                        )}
                        {relevanceScore !== null && (
                          <span
                            data-testid="source-relevance-score"
                            className="font-mono text-indigo-400"
                            title={
                              typeof source.combined_score === 'number'
                                ? `RRF Score: ${source.combined_score.toFixed(4)}`
                                : undefined
                            }
                          >
                            {(relevanceScore * 100).toFixed(1)}%
                          </span>
                        )}
                        <button
                          type="button"
                          onClick={() => void handleInspectCitation(source, citationKey)}
                          disabled={isInspecting || isMissing}
                          aria-label={`Inspect chunk from ${source.document_name}`}
                          data-testid="inspect-citation-button"
                          className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border border-slate-700 bg-slate-900 hover:bg-slate-800 text-slate-300 hover:text-white text-[10px] font-medium transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          {isInspecting ? (
                            <Loader2 className="w-3 h-3 animate-spin text-indigo-400" />
                          ) : (
                            <Eye className="w-3 h-3 text-indigo-400" />
                          )}
                          <span>
                            {isInspecting
                              ? 'Loading...'
                              : isMissing
                                ? 'Removed'
                                : inlineChunks
                                  ? 'Hide chunk'
                                  : 'Inspect chunk'}
                          </span>
                        </button>
                      </div>
                    </div>
                    {(isFicha || sectionHeading || pageNumber !== null || expandedRange) && (
                      <div
                        data-testid="source-metadata-pills"
                        className="flex flex-wrap items-center gap-1.5 text-[10px]"
                      >
                        {isFicha && (
                          <span
                            data-testid="source-ficha-badge"
                            className="px-1.5 py-0.5 rounded bg-amber-950/70 border border-amber-700/70 text-amber-300 font-medium"
                          >
                            Document Sheet
                          </span>
                        )}
                        {sectionHeading && (
                          <span
                            data-testid="source-section-badge"
                            className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-700/80 text-slate-300 truncate max-w-[260px]"
                            title={sectionHeading}
                          >
                            {sectionHeading}
                          </span>
                        )}
                        {pageNumber !== null && (
                          <span
                            data-testid="source-page-badge"
                            className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-400 font-mono"
                          >
                            Page {pageNumber}
                          </span>
                        )}
                        {expandedRange && (
                          <span
                            data-testid="source-window-badge"
                            className="px-1.5 py-0.5 rounded bg-indigo-950/60 border border-indigo-800/70 text-indigo-300 font-mono"
                          >
                            Window #{expandedRange[0]}–#{expandedRange[1]}
                          </span>
                        )}
                      </div>
                    )}
                    <p className="text-[11px] text-slate-400 line-clamp-2 leading-relaxed">
                      {source.content}
                    </p>

                    {isMissing && (
                      <div
                        role="status"
                        data-testid="citation-removed-notice"
                        className="flex items-center gap-1.5 rounded-md border border-amber-800/70 bg-amber-950/40 px-2.5 py-1.5 text-[11px] text-amber-200"
                      >
                        <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                        <span>Source document has been removed from workspace</span>
                      </div>
                    )}

                    {inspectError && (
                      <div
                        role="alert"
                        data-testid="citation-inspect-error"
                        className="flex items-center justify-between gap-2 rounded-md border border-rose-800/70 bg-rose-950/40 px-2.5 py-1.5 text-[11px] text-rose-200"
                      >
                        <div className="flex items-center gap-1.5">
                          <AlertCircle className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                          <span>{inspectError}</span>
                        </div>
                        <button
                          type="button"
                          onClick={() =>
                            setInspectErrors((prev) => {
                              const next = { ...prev };
                              delete next[citationKey];
                              return next;
                            })
                          }
                          aria-label="Dismiss citation error"
                          className="text-rose-400 hover:text-white transition-colors cursor-pointer shrink-0"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </div>
                    )}

                    {inlineChunks && (
                      <div
                        data-testid="citation-inline-preview"
                        className="rounded-md border border-slate-800 bg-slate-900/90 p-2.5 space-y-1.5 text-[11px]"
                      >
                        <div className="flex items-center justify-between text-slate-300 font-medium">
                          <span>
                            {inlineChunks.filename} ({inlineChunks.total_chunks} chunks)
                          </span>
                          <button
                            type="button"
                            onClick={() =>
                              setInlineChunksByKey((prev) => {
                                const next = { ...prev };
                                delete next[citationKey];
                                return next;
                              })
                            }
                            aria-label="Close chunk preview"
                            className="text-slate-400 hover:text-white transition-colors cursor-pointer"
                          >
                            <X className="w-3 h-3" />
                          </button>
                        </div>
                        {inlineChunks.chunks.length === 0 ? (
                          <p className="text-slate-500">No chunks found for this document.</p>
                        ) : (
                          <div className="max-h-40 overflow-y-auto space-y-1.5">
                            {inlineChunks.chunks.map((chunk) => (
                              <div
                                key={chunk.id}
                                className={`rounded border px-2 py-1.5 ${
                                  chunk.chunk_index === source.chunk_index
                                    ? 'border-indigo-700/80 bg-indigo-950/30'
                                    : 'border-slate-800 bg-slate-950/70'
                                }`}
                              >
                                <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono text-indigo-300 mb-0.5">
                                  <span>Chunk #{chunk.chunk_index}</span>
                                  {(chunk.chunk_index === 0 ||
                                    chunk.metadata_json?.chunk_type === 'document_ficha') && (
                                    <span className="px-1 py-0.2 rounded bg-amber-950/70 border border-amber-700/70 text-amber-300 font-sans">
                                      Document Sheet
                                    </span>
                                  )}
                                </div>
                                <pre className="whitespace-pre-wrap break-words font-mono text-[11px] text-slate-200">
                                  {chunk.content}
                                </pre>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Assistant telemetry footer */}
        {!isUser && (message.model || message.usage) && (
          <div
            data-testid="assistant-telemetry"
            className="pt-2 border-t border-slate-800/80 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-400 font-mono"
          >
            {message.model && (
              <span className="inline-flex items-center gap-1 text-slate-300">
                <Cpu className="w-3 h-3 text-indigo-400" />
                {message.model}
              </span>
            )}
            {message.usage && (
              <span>
                Prompt: {message.usage.prompt_tokens} · Completion:{' '}
                {message.usage.completion_tokens} · Total:{' '}
                {message.usage.total_tokens} tokens
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
