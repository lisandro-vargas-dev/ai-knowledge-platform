import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DocumentTable } from '../components/Documents/DocumentTable';
import type { DocumentItem } from '../types/document';

const SAMPLE_DOCS: DocumentItem[] = [
  {
    id: 'doc-1',
    workspace_id: 'ws-1',
    filename: 'mars_architecture.pdf',
    file_type: 'pdf',
    content_type: 'application/pdf',
    file_size_bytes: 1536,
    chunk_count: 8,
    status: 'indexed',
    created_at: '2026-11-10T10:00:00Z',
  },
  {
    id: 'doc-2',
    workspace_id: 'ws-1',
    filename: 'notes.md',
    file_type: 'md',
    content_type: 'text/markdown',
    file_size_bytes: 512,
    chunk_count: 2,
    status: 'indexed',
    created_at: '2026-11-10T11:00:00Z',
  },
];

describe('DocumentTable', () => {
  it('renders document rows with formatted sizes, chunk counts, and triggers inspect callback', async () => {
    const onInspectChunks = vi.fn();
    render(
      <DocumentTable
        documents={SAMPLE_DOCS}
        onInspectChunks={onInspectChunks}
        onDeleteDocument={vi.fn()}
      />,
    );

    expect(screen.getByText('mars_architecture.pdf')).toBeInTheDocument();
    expect(screen.getByText('1.5 KB')).toBeInTheDocument();
    expect(screen.getByText('8')).toBeInTheDocument();
    expect(screen.getByText('notes.md')).toBeInTheDocument();
    expect(screen.getByText('512 B')).toBeInTheDocument();

    await userEvent.click(
      screen.getByRole('button', { name: /inspect chunks for mars_architecture\.pdf/i }),
    );
    expect(onInspectChunks).toHaveBeenCalledWith('doc-1');
  });

  it('requires inline confirmation before invoking onDeleteDocument', async () => {
    const onDeleteDocument = vi.fn();
    render(
      <DocumentTable
        documents={SAMPLE_DOCS}
        onInspectChunks={vi.fn()}
        onDeleteDocument={onDeleteDocument}
      />,
    );

    // Click delete -> cancel first
    await userEvent.click(screen.getByRole('button', { name: /delete notes\.md/i }));
    await userEvent.click(
      screen.getByRole('button', { name: /cancel delete notes\.md/i }),
    );
    expect(onDeleteDocument).not.toHaveBeenCalled();

    // Click delete -> confirm
    await userEvent.click(screen.getByRole('button', { name: /delete notes\.md/i }));
    await userEvent.click(
      screen.getByRole('button', { name: /confirm delete notes\.md/i }),
    );
    expect(onDeleteDocument).toHaveBeenCalledWith('doc-2');
  });

  it('renders empty state when workspace has no documents', () => {
    render(
      <DocumentTable
        documents={[]}
        onInspectChunks={vi.fn()}
        onDeleteDocument={vi.fn()}
      />,
    );

    expect(screen.getByTestId('documents-empty-state')).toBeInTheDocument();
  });
});
