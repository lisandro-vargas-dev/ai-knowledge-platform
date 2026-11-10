import React, { useState } from 'react';
import { Check, MessageSquare, Pencil, Trash2, X } from 'lucide-react';
import type { Conversation } from '../../types/conversation';

interface ConversationItemProps {
  conversation: Conversation;
  isActive: boolean;
  disabled?: boolean;
  onSelect: (conversationId: string) => void;
  onRename: (conversationId: string, newTitle: string) => void | Promise<void>;
  onDelete: (conversationId: string) => void | Promise<void>;
}

export const ConversationItem: React.FC<ConversationItemProps> = ({
  conversation,
  isActive,
  disabled = false,
  onSelect,
  onRename,
  onDelete,
}) => {
  const [isEditing, setIsEditing] = useState(false);
  const [draftTitle, setDraftTitle] = useState(conversation.title);
  const [isConfirmingDelete, setIsConfirmingDelete] = useState(false);

  const handleStartEdit = (e: React.MouseEvent) => {
    e.stopPropagation();
    setDraftTitle(conversation.title);
    setIsConfirmingDelete(false);
    setIsEditing(true);
  };

  const handleSaveEdit = async (e?: React.SyntheticEvent) => {
    e?.stopPropagation();
    const trimmed = draftTitle.trim();
    setIsEditing(false);
    if (trimmed && trimmed !== conversation.title) {
      await onRename(conversation.id, trimmed);
    }
  };

  const handleCancelEdit = (e?: React.SyntheticEvent) => {
    e?.stopPropagation();
    setDraftTitle(conversation.title);
    setIsEditing(false);
  };

  const handleEditKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      void handleSaveEdit();
    } else if (e.key === 'Escape') {
      e.preventDefault();
      handleCancelEdit();
    }
  };

  const handleStartDelete = (e: React.MouseEvent) => {
    e.stopPropagation();
    setIsEditing(false);
    setIsConfirmingDelete(true);
  };

  const handleConfirmDelete = async (e: React.MouseEvent) => {
    e.stopPropagation();
    setIsConfirmingDelete(false);
    await onDelete(conversation.id);
  };

  const handleCancelDelete = (e: React.MouseEvent) => {
    e.stopPropagation();
    setIsConfirmingDelete(false);
  };

  return (
    <div
      data-testid={`conversation-item-${conversation.id}`}
      className={`group rounded-lg border transition-colors ${
        isActive
          ? 'bg-indigo-950/60 border-indigo-700/80 text-white'
          : 'bg-slate-900/40 border-transparent hover:bg-slate-800/60 hover:border-slate-700/70 text-slate-300'
      }`}
    >
      {isEditing ? (
        <div className="flex items-center gap-1 p-1.5" onClick={(e) => e.stopPropagation()}>
          <input
            type="text"
            value={draftTitle}
            onChange={(e) => setDraftTitle(e.target.value)}
            onKeyDown={handleEditKeyDown}
            aria-label="Edit conversation title"
            autoFocus
            maxLength={255}
            className="flex-1 min-w-0 rounded bg-slate-950 border border-indigo-500 px-2 py-1 text-xs text-slate-100 focus:outline-none"
          />
          <button
            type="button"
            onClick={(e) => void handleSaveEdit(e)}
            aria-label="Save conversation title"
            title="Save"
            className="p-1 rounded text-emerald-400 hover:bg-slate-800 transition-colors"
          >
            <Check className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={handleCancelEdit}
            aria-label="Cancel rename"
            title="Cancel"
            className="p-1 rounded text-slate-400 hover:bg-slate-800 transition-colors"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      ) : isConfirmingDelete ? (
        <div
          className="flex items-center justify-between gap-2 px-2.5 py-2 text-xs"
          onClick={(e) => e.stopPropagation()}
        >
          <span className="text-rose-300 truncate font-medium">Delete thread?</span>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={(e) => void handleConfirmDelete(e)}
              aria-label="Confirm delete"
              className="px-2 py-0.5 rounded bg-rose-700 hover:bg-rose-600 text-white text-[11px] font-medium transition-colors"
            >
              Delete
            </button>
            <button
              type="button"
              onClick={handleCancelDelete}
              aria-label="Cancel delete"
              className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-[11px] transition-colors"
            >
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <div className="flex items-center gap-1.5 px-2.5 py-2">
          <button
            type="button"
            disabled={disabled}
            onClick={() => onSelect(conversation.id)}
            aria-current={isActive ? 'true' : undefined}
            className="flex-1 min-w-0 flex items-center gap-2 text-left disabled:opacity-50"
          >
            <MessageSquare
              className={`w-3.5 h-3.5 shrink-0 ${
                isActive ? 'text-indigo-400' : 'text-slate-500'
              }`}
            />
            <div className="min-w-0 flex-1">
              <p className="text-xs font-medium truncate">{conversation.title}</p>
              <p className="text-[10px] text-slate-500 truncate">
                {new Date(conversation.updated_at).toLocaleDateString([], {
                  month: 'short',
                  day: 'numeric',
                })}
              </p>
            </div>
          </button>

          <div className="flex items-center gap-0.5 opacity-80 group-hover:opacity-100 shrink-0">
            <button
              type="button"
              disabled={disabled}
              onClick={handleStartEdit}
              aria-label="Rename conversation"
              title="Rename conversation"
              className="p-1 rounded text-slate-400 hover:text-white hover:bg-slate-800 transition-colors disabled:opacity-40"
            >
              <Pencil className="w-3 h-3" />
            </button>
            <button
              type="button"
              disabled={disabled}
              onClick={handleStartDelete}
              aria-label="Delete conversation"
              title="Delete conversation"
              className="p-1 rounded text-slate-400 hover:text-rose-400 hover:bg-slate-800 transition-colors disabled:opacity-40"
            >
              <Trash2 className="w-3 h-3" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
