import React from 'react';
import ReactMarkdown from 'react-markdown';
import { Bot, Cpu, FileText, Loader2, User } from 'lucide-react';
import type { SearchMode, UIMessage } from '../types/chat';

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

interface MessageItemProps {
  message: UIMessage;
}

export const MessageItem: React.FC<MessageItemProps> = ({ message }) => {
  const isUser = message.role === 'user';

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

        <div className="text-sm text-slate-100 leading-relaxed">
          {isUser ? (
            <p className="whitespace-pre-wrap">{message.content}</p>
          ) : message.content ? (
            <ReactMarkdown
              components={{
                p: ({ children }) => <p className="mb-2 last:mb-0 leading-relaxed">{children}</p>,
                code: ({ children, ...props }) => (
                  <code
                    className="bg-slate-950/80 px-1 py-0.5 rounded font-mono text-xs text-indigo-300 border border-slate-800"
                    {...props}
                  >
                    {children}
                  </code>
                ),
                pre: ({ children }) => (
                  <pre className="bg-slate-950 rounded-lg p-3 overflow-x-auto my-2 border border-slate-800 text-xs font-mono text-slate-200">
                    {children}
                  </pre>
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
                const matchBadge = source.match_type
                  ? MATCH_TYPE_BADGES[source.match_type]
                  : undefined;
                const relevanceScore =
                  typeof source.similarity_score === 'number'
                    ? source.similarity_score
                    : typeof source.combined_score === 'number'
                      ? source.combined_score
                      : null;

                return (
                  <div
                    key={`${source.chunk_id}-${index}`}
                    data-testid="source-citation-item"
                    className="rounded-lg bg-slate-950/70 border border-slate-800/90 px-3 py-2 text-xs space-y-1"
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
                      </div>
                    </div>
                    <p className="text-[11px] text-slate-400 line-clamp-2 leading-relaxed">
                      {source.content}
                    </p>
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
