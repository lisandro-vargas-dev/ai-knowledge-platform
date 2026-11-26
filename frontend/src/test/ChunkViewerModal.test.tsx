import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ChunkViewerModal } from '../components/Documents/ChunkViewerModal';
import type { DocumentChunksResponse } from '../types/document';

const PAGE_ONE: DocumentChunksResponse = {
  document_id: 'doc-1',
  filename: 'vector_notes.txt',
  total_chunks: 4,
  limit: 2,
  offset: 0,
  chunks: [
    {
      id: 'c-0',
      chunk_index: 0,
      content: 'First chunk content about pgvector.',
      character_count: 35,
      has_embedding: true,
      created_at: '2026-11-10T10:00:00Z',
    },
    {
      id: 'c-1',
      chunk_index: 1,
      content: 'Second chunk content about BM25.',
      character_count: 32,
      has_embedding: false,
      created_at: '2026-11-10T10:00:01Z',
    },
  ],
};

describe('ChunkViewerModal', () => {
  it('renders chunk text, character counts, embedding badges, and pagination controls', async () => {
    const onPageChange = vi.fn();
    const onClose = vi.fn();

    render(
      <ChunkViewerModal
        isOpen={true}
        chunksData={PAGE_ONE}
        onClose={onClose}
        onPageChange={onPageChange}
      />,
    );

    expect(screen.getByText(/vector_notes\.txt/)).toBeInTheDocument();
    expect(screen.getByTestId('chunk-total-badge')).toHaveTextContent('4 total');
    expect(screen.getByText('Chunk #0')).toBeInTheDocument();
    expect(screen.getByText('First chunk content about pgvector.')).toBeInTheDocument();
    expect(screen.getByText('35 chars')).toBeInTheDocument();
    expect(screen.getByText('Embedded')).toBeInTheDocument();
    expect(screen.getByText('Chunk #1')).toBeInTheDocument();
    expect(screen.getByText('No Embedding')).toBeInTheDocument();
    expect(screen.getByText('Showing 1–2 of 4')).toBeInTheDocument();

    const prevBtn = screen.getByRole('button', { name: /previous chunks page/i });
    const nextBtn = screen.getByRole('button', { name: /next chunks page/i });
    expect(prevBtn).toBeDisabled();
    expect(nextBtn).not.toBeDisabled();

    await userEvent.click(nextBtn);
    expect(onPageChange).toHaveBeenCalledWith(2);

    await userEvent.keyboard('{Escape}');
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('enables Previous button when offset > 0 and navigates back', async () => {
    const onPageChange = vi.fn();

    render(
      <ChunkViewerModal
        isOpen={true}
        chunksData={{
          ...PAGE_ONE,
          offset: 2,
          chunks: [
            {
              id: 'c-2',
              chunk_index: 2,
              content: 'Third chunk content.',
              character_count: 20,
              has_embedding: true,
              created_at: '2026-11-10T10:00:02Z',
            },
            {
              id: 'c-3',
              chunk_index: 3,
              content: 'Fourth chunk content.',
              character_count: 21,
              has_embedding: true,
              created_at: '2026-11-10T10:00:03Z',
            },
          ],
        }}
        onClose={vi.fn()}
        onPageChange={onPageChange}
      />,
    );

    const prevBtn = screen.getByRole('button', { name: /previous chunks page/i });
    const nextBtn = screen.getByRole('button', { name: /next chunks page/i });
    expect(prevBtn).not.toBeDisabled();
    expect(nextBtn).toBeDisabled();
    expect(screen.getByText('Showing 3–4 of 4')).toBeInTheDocument();

    await userEvent.click(prevBtn);
    expect(onPageChange).toHaveBeenCalledWith(0);
  });

  it('renders dismissible error banner when chunk loading fails', async () => {
    const onClearError = vi.fn();
    render(
      <ChunkViewerModal
        isOpen={true}
        chunksData={null}
        error="Failed to fetch chunks (HTTP 500)"
        onClose={vi.fn()}
        onPageChange={vi.fn()}
        onClearError={onClearError}
      />,
    );

    expect(screen.getByTestId('chunks-error')).toHaveTextContent(
      'Failed to fetch chunks (HTTP 500)',
    );
    await userEvent.click(screen.getByRole('button', { name: /dismiss chunk error/i }));
    expect(onClearError).toHaveBeenCalledTimes(1);
  });
});


describe('ChunkViewerModal Rich Metadata & Target Highlighting', () => {
  it('renders Document Sheet, Section, Page badges and highlights targetChunkIndex card', () => {
    const scrollIntoViewMock = vi.fn();
    Element.prototype.scrollIntoView = scrollIntoViewMock;

    const enrichedChunks: DocumentChunksResponse = {
      document_id: 'doc-enriched',
      filename: 'handbook.pdf',
      total_chunks: 60,
      limit: 50,
      offset: 0,
      chunks: [
        {
          id: 'c-0',
          chunk_index: 0,
          content: 'Document Sheet: Title: Handbook.',
          character_count: 32,
          has_embedding: true,
          metadata_json: {
            chunk_type: 'document_ficha',
            section_heading: 'Document Sheet',
          },
          created_at: '2026-11-26T10:00:00Z',
        },
        {
          id: 'c-12',
          chunk_index: 12,
          content: 'Targeted governance clause inside Chapter 2.',
          character_count: 44,
          has_embedding: true,
          metadata_json: {
            section_heading: 'Chapter 2 Governance',
            page_number: 14,
          },
          created_at: '2026-11-26T10:00:12Z',
        },
      ],
    };

    render(
      <ChunkViewerModal
        isOpen={true}
        chunksData={enrichedChunks}
        targetChunkIndex={12}
        onClose={vi.fn()}
        onPageChange={vi.fn()}
      />,
    );

    expect(screen.getByTestId('chunk-ficha-badge')).toHaveTextContent('Document Sheet (Chunk #0)');
    const sectionBadges = screen.getAllByTestId('chunk-section-badge');
    expect(sectionBadges.some((el) => el.textContent?.includes('Chapter 2 Governance'))).toBe(true);
    expect(screen.getByTestId('chunk-page-badge')).toHaveTextContent('Page 14');

    const cards = screen.getAllByTestId('chunk-card');
    expect(cards[0]).toHaveAttribute('data-highlighted', 'false');
    expect(cards[1]).toHaveAttribute('data-highlighted', 'true');
    expect(screen.getByTestId('chunk-target-badge')).toHaveTextContent('Target Citation');
    expect(scrollIntoViewMock).toHaveBeenCalled();
  });
});
