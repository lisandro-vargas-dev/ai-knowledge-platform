import React from 'react';
import ReactMarkdown from 'react-markdown';
import { Bot, Cpu, User } from 'lucide-react';
import type { UIMessage } from '../types/chat';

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
          ) : (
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
          )}
        </div>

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
