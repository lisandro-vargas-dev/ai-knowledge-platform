import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ConversationList } from '../components/Sidebar/ConversationList';
import type { Conversation } from '../types/conversation';

const SAMPLE_CONVERSATIONS: Conversation[] = [
  {
    id: 'conv-old',
    workspace_id: 'ws-1',
    title: 'Older Mars Discussion',
    created_at: '2026-11-09T10:00:00Z',
    updated_at: '2026-11-09T10:30:00Z',
  },
  {
    id: 'conv-new',
    workspace_id: 'ws-1',
    title: 'Newest Olympus Mons Thread',
    created_at: '2026-11-10T12:00:00Z',
    updated_at: '2026-11-10T12:15:00Z',
  },
];

describe('ConversationList & ConversationItem', () => {
  it('renders conversations sorted by updated_at descending and marks active thread', () => {
    render(
      <ConversationList
        conversations={SAMPLE_CONVERSATIONS}
        activeConversationId="conv-new"
        onSelectConversation={vi.fn()}
        onNewChat={vi.fn()}
        onRenameConversation={vi.fn()}
        onDeleteConversation={vi.fn()}
      />,
    );

    const items = screen.getAllByTestId(/^conversation-item-/);
    expect(items).toHaveLength(2);
    expect(items[0]).toHaveAttribute('data-testid', 'conversation-item-conv-new');
    expect(items[1]).toHaveAttribute('data-testid', 'conversation-item-conv-old');

    const activeBtn = screen.getByRole('button', { name: /Newest Olympus Mons Thread/i });
    expect(activeBtn).toHaveAttribute('aria-current', 'true');
  });

  it('calls onSelectConversation when clicking a thread and onNewChat when clicking New Chat', async () => {
    const onSelect = vi.fn();
    const onNewChat = vi.fn();

    render(
      <ConversationList
        conversations={SAMPLE_CONVERSATIONS}
        activeConversationId={null}
        onSelectConversation={onSelect}
        onNewChat={onNewChat}
        onRenameConversation={vi.fn()}
        onDeleteConversation={vi.fn()}
      />,
    );

    await userEvent.click(screen.getByRole('button', { name: /Older Mars Discussion/i }));
    expect(onSelect).toHaveBeenCalledWith('conv-old');

    await userEvent.click(screen.getByRole('button', { name: /new chat/i }));
    expect(onNewChat).toHaveBeenCalledTimes(1);
  });

  it('supports inline rename and delete confirmation flows', async () => {
    const onRename = vi.fn();
    const onDelete = vi.fn();

    render(
      <ConversationList
        conversations={[SAMPLE_CONVERSATIONS[1]]}
        activeConversationId="conv-new"
        onSelectConversation={vi.fn()}
        onNewChat={vi.fn()}
        onRenameConversation={onRename}
        onDeleteConversation={onDelete}
      />,
    );

    // Inline rename
    await userEvent.click(screen.getByRole('button', { name: /rename conversation/i }));
    const editInput = screen.getByLabelText(/edit conversation title/i);
    await userEvent.clear(editInput);
    await userEvent.type(editInput, 'Renamed Mars Thread{enter}');
    expect(onRename).toHaveBeenCalledWith('conv-new', 'Renamed Mars Thread');

    // Delete with cancel first, then confirm
    await userEvent.click(screen.getByRole('button', { name: /delete conversation/i }));
    expect(screen.getByText('Delete thread?')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /cancel delete/i }));
    expect(onDelete).not.toHaveBeenCalled();

    await userEvent.click(screen.getByRole('button', { name: /delete conversation/i }));
    await userEvent.click(screen.getByRole('button', { name: /confirm delete/i }));
    expect(onDelete).toHaveBeenCalledWith('conv-new');
  });

  it('shows empty state when no conversations exist', () => {
    render(
      <ConversationList
        conversations={[]}
        activeConversationId={null}
        onSelectConversation={vi.fn()}
        onNewChat={vi.fn()}
        onRenameConversation={vi.fn()}
        onDeleteConversation={vi.fn()}
      />,
    );

    expect(screen.getByTestId('conversations-empty-state')).toBeInTheDocument();
  });
});
