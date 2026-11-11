import React, { useEffect, useRef } from 'react';
import { Bot, Info, Loader2, Sparkles } from 'lucide-react';
import { MessageItem } from './MessageItem';
import type { RAGSourceCitation, UIMessage } from '../types/chat';

interface MessageListProps {
  messages: UIMessage[];
  isLoading: boolean;
  isLoadingConversation?: boolean;
  removedDocumentIds?: ReadonlySet<string>;
  onInspectCitation?: (
    source: RAGSourceCitation,
  ) => Promise<'found' | 'not_found' | 'aborted' | void>;
}

export const MessageList: React.FC<MessageListProps> = ({
  messages,
  isLoading,
  isLoadingConversation = false,
  removedDocumentIds,
  onInspectCitation,
}) => {
  const bottomRef = useRef<HTMLDivElement>(null);
  const hasStreamingMessage = messages.some((message) => message.isStreaming);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  return (
    <div className="flex-1 overflow-y-auto px-4 py-6">
      <div className="max-w-4xl mx-auto space-y-4">
        {isLoadingConversation ? (
          <div
            data-testid="conversation-loading"
            className="my-12 flex items-center justify-center gap-2 text-xs text-slate-400"
          >
            <Loader2 className="w-4 h-4 animate-spin text-indigo-400" />
            <span>Loading conversation history...</span>
          </div>
        ) : messages.length === 0 ? (
          <div
            data-testid="empty-state"
            className="my-12 text-center max-w-lg mx-auto p-6 rounded-2xl bg-slate-900/40 border border-slate-800 space-y-4"
          >
            <div className="w-12 h-12 rounded-xl bg-indigo-950 border border-indigo-800 text-indigo-400 mx-auto flex items-center justify-center">
              <Sparkles className="w-6 h-6" />
            </div>
            <div className="space-y-1">
              <h2 className="text-base font-semibold text-white">
                Direct &amp; Persistent RAG Chat
              </h2>
              <p className="text-xs text-slate-400 leading-relaxed">
                Connect and converse directly with the configured language model via our FastAPI backend.
              </p>
            </div>

            <div className="text-left text-xs text-slate-400 bg-slate-950/70 p-3 rounded-lg border border-slate-800/80 flex items-start gap-2.5">
              <Info className="w-4 h-4 text-indigo-400 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <span className="font-semibold text-slate-300">Milestone 9 — Persistent Multi-turn RAG:</span>
                <p className="text-[11px] leading-normal text-slate-400">
                  Select a workspace to stream grounded RAG answers with sliding-window multi-turn memory, persisted conversation threads, and historical source citations.
                </p>
              </div>
            </div>
          </div>
        ) : (
          messages.map((message) => (
            <MessageItem
              key={message.id}
              message={message}
              removedDocumentIds={removedDocumentIds}
              onInspectCitation={onInspectCitation}
            />
          ))
        )}

        {/* Loading Indicator */}
        {isLoading && !hasStreamingMessage && (
          <div
            data-testid="loading-indicator"
            className="flex items-center gap-3 py-3 px-4 rounded-xl bg-slate-900/40 border border-slate-800/60 mr-4 md:mr-12 animate-pulse text-xs text-slate-400"
          >
            <div className="w-8 h-8 rounded-lg bg-slate-800 flex items-center justify-center text-indigo-400 shrink-0">
              <Bot className="w-4 h-4" />
            </div>
            <div className="flex items-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin text-indigo-400" />
              <span>Generating response...</span>
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </div>
  );
};
