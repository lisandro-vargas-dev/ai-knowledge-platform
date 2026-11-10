import React, { useState } from 'react';
import { Send, Square } from 'lucide-react';

interface ChatInputProps {
  onSendMessage: (content: string) => void;
  isLoading: boolean;
  isStreaming?: boolean;
  onStopGeneration?: () => void;
}

export const ChatInput: React.FC<ChatInputProps> = ({
  onSendMessage,
  isLoading,
  isStreaming = false,
  onStopGeneration,
}) => {
  const [input, setInput] = useState('');

  const busy = isLoading || isStreaming;

  const handleSubmit = (e?: React.FormEvent) => {
    if (e) {
      e.preventDefault();
    }
    const trimmed = input.trim();
    if (!trimmed || busy) {
      return;
    }
    onSendMessage(trimmed);
    setInput('');
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const isDisabled = !input.trim() || busy;

  return (
    <div className="border-t border-slate-800 bg-slate-900/80 backdrop-blur px-4 py-3 sticky bottom-0">
      <div className="max-w-4xl mx-auto">
        <form onSubmit={handleSubmit} className="relative flex items-center gap-2">
          <div className="relative flex-1 flex items-center">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={busy}
              rows={1}
              placeholder={
                isStreaming
                  ? 'Streaming assistant response...'
                  : isLoading
                    ? 'Waiting for assistant response...'
                    : 'Ask a question or type a message... (Enter to send, Shift+Enter for newline)'
              }
              aria-label="Chat input"
              className="w-full resize-none rounded-xl bg-slate-950 border border-slate-800 px-4 py-3 pr-12 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500 disabled:opacity-50 transition-colors"
            />
            {!isStreaming && (
              <button
                type="submit"
                disabled={isDisabled}
                aria-label="Send message"
                className="absolute right-2 p-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-30 disabled:hover:bg-indigo-600 disabled:cursor-not-allowed transition-all"
              >
                <Send className="w-4 h-4" />
              </button>
            )}
          </div>
          {isStreaming && onStopGeneration && (
            <button
              type="button"
              onClick={onStopGeneration}
              aria-label="Stop generating"
              data-testid="stop-generating-button"
              className="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-xl bg-rose-600 hover:bg-rose-500 text-white text-xs font-medium shadow-sm transition-colors shrink-0"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              <span>Stop generating</span>
            </button>
          )}
        </form>
        <div className="mt-1.5 flex justify-between items-center text-[10px] text-slate-500 px-1">
          <span>AI Knowledge Platform — Milestone 8</span>
          <span>Shift+Enter for newline</span>
        </div>
      </div>
    </div>
  );
};
