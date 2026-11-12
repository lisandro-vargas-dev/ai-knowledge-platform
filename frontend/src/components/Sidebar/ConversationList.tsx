import React, { useMemo } from 'react';
import { Loader2, MessageSquarePlus, PanelLeftClose } from 'lucide-react';
import { ConversationItem } from './ConversationItem';
import type { Conversation } from '../../types/conversation';

interface ConversationListProps {
  conversations: Conversation[];
  activeConversationId: string | null;
  isLoading?: boolean;
  isOpen?: boolean;
  disabled?: boolean;
  onToggleOpen?: () => void;
  onSelectConversation: (conversationId: string) => void;
  onNewChat: () => void;
  onRenameConversation: (conversationId: string, title: string) => void | Promise<void>;
  onDeleteConversation: (conversationId: string) => void | Promise<void>;
}

export const ConversationList: React.FC<ConversationListProps> = ({
  conversations,
  activeConversationId,
  isLoading = false,
  isOpen = true,
  disabled = false,
  onToggleOpen,
  onSelectConversation,
  onNewChat,
  onRenameConversation,
  onDeleteConversation,
}) => {
  const sortedConversations = useMemo(() => {
    return [...conversations].sort(
      (a, b) => new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime(),
    );
  }, [conversations]);

  if (!isOpen) {
    return null;
  }

  return (
    <aside
      data-testid="conversation-sidebar"
      aria-label="Conversation history"
      className="fixed inset-y-0 left-0 z-30 md:static md:z-auto w-64 md:w-72 shrink-0 border-r border-slate-800 bg-slate-900/95 md:bg-slate-900/60 backdrop-blur md:backdrop-blur-none flex flex-col h-full"
    >
      <div className="p-3 border-b border-slate-800 flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={onNewChat}
          disabled={disabled}
          aria-label="New chat"
          className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium shadow-sm transition-colors disabled:opacity-50"
        >
          <MessageSquarePlus className="w-3.5 h-3.5" />
          <span>New Chat</span>
        </button>
        {onToggleOpen && (
          <button
            type="button"
            onClick={onToggleOpen}
            aria-label="Collapse sidebar"
            title="Collapse sidebar"
            className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white border border-slate-700 transition-colors"
          >
            <PanelLeftClose className="w-4 h-4" />
          </button>
        )}
      </div>

      <div className="px-3 pt-3 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
        Recent Conversations
      </div>

      <div className="flex-1 overflow-y-auto px-2 pb-3 space-y-1">
        {isLoading ? (
          <div className="flex items-center gap-2 px-3 py-4 text-xs text-slate-400">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-indigo-400" />
            <span>Loading threads...</span>
          </div>
        ) : sortedConversations.length === 0 ? (
          <div
            data-testid="conversations-empty-state"
            className="px-3 py-6 text-center text-xs text-slate-500"
          >
            No conversations yet. Start a new chat to persist history.
          </div>
        ) : (
          sortedConversations.map((conv) => (
            <ConversationItem
              key={conv.id}
              conversation={conv}
              isActive={conv.id === activeConversationId}
              disabled={disabled}
              onSelect={onSelectConversation}
              onRename={onRenameConversation}
              onDelete={onDeleteConversation}
            />
          ))
        )}
      </div>
    </aside>
  );
};
