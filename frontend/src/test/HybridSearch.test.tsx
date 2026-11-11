import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { Header } from '../components/Header';
import { MessageItem } from '../components/MessageItem';
import { AuthProvider } from '../context/AuthContext';
import type { UIMessage } from '../types/chat';

describe('Header Search Mode Selector', () => {
  it('defaults to Hybrid and emits selected search mode on click', async () => {
    const onSelectSearchMode = vi.fn();

    render(
      <AuthProvider>
        <Header
          healthStatus="online"
          onRefreshHealth={vi.fn()}
          activeModel="gpt-4o-mini"
          totalTokensUsed={0}
          isSettingsOpen={false}
          onToggleSettings={vi.fn()}
          onClearChat={vi.fn()}
          hasMessages={false}
          onSelectSearchMode={onSelectSearchMode}
        />
      </AuthProvider>,
    );

    const hybridBtn = screen.getByRole('button', { name: 'Hybrid' });
    const semanticBtn = screen.getByRole('button', { name: 'Semantic' });
    const lexicalBtn = screen.getByRole('button', { name: 'Lexical' });

    expect(hybridBtn).toHaveAttribute('aria-pressed', 'true');
    expect(semanticBtn).toHaveAttribute('aria-pressed', 'false');
    expect(lexicalBtn).toHaveAttribute('aria-pressed', 'false');

    await userEvent.click(semanticBtn);
    expect(onSelectSearchMode).toHaveBeenCalledWith('semantic');

    await userEvent.click(lexicalBtn);
    expect(onSelectSearchMode).toHaveBeenCalledWith('lexical');
  });
});

describe('MessageItem Citation Match Badges & Scores', () => {
  it('renders Hybrid, Semantic, and Lexical match badges with formatted relevance scores', () => {
    const message: UIMessage = {
      id: 'msg-1',
      role: 'assistant',
      content: 'Answer grounded in multiple retrieval passes [Source 1] [Source 2] [Source 3].',
      createdAt: '2026-11-10T12:00:00Z',
      sources: [
        {
          chunk_id: 'c1',
          document_id: 'd1',
          document_name: 'hybrid_doc.txt',
          chunk_index: 0,
          content: 'Matched both dense and lexical passes.',
          similarity_score: 0.985,
          combined_score: 0.0163,
          match_type: 'hybrid',
        },
        {
          chunk_id: 'c2',
          document_id: 'd2',
          document_name: 'semantic_doc.txt',
          chunk_index: 1,
          content: 'Matched conceptually via vector search.',
          similarity_score: 0.724,
          match_type: 'semantic',
        },
        {
          chunk_id: 'c3',
          document_id: 'd3',
          document_name: 'lexical_doc.txt',
          chunk_index: 2,
          content: 'Matched exact keyword via BM25.',
          similarity_score: 0.452,
          match_type: 'lexical',
        },
      ],
    };

    render(<MessageItem message={message} />);

    const badges = screen.getAllByTestId('source-match-badge');
    expect(badges).toHaveLength(3);
    expect(badges.map((el) => el.textContent)).toEqual(['Hybrid', 'Semantic', 'Lexical']);

    const scores = screen.getAllByTestId('source-relevance-score');
    expect(scores.map((el) => el.textContent)).toEqual(['98.5%', '72.4%', '45.2%']);
  });
});
