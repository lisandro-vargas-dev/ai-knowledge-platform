import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ApiError } from '../api/client';
import { MessageItem } from '../components/MessageItem';
import * as documentApi from '../services/documentApi';
import type { UIMessage } from '../types/chat';

vi.mock('../services/documentApi', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../services/documentApi')>();
  return {
    ...actual,
    fetchDocumentChunks: vi.fn(),
  };
});

describe('MessageItem Security & Citation Resilience', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    delete (window as unknown as Record<string, unknown>).__xssExecuted;
  });

  it('sanitizes raw executable HTML, event handlers, and unsafe URL schemes in assistant markdown', () => {
    const adversarialMarkdown = [
      'Normal **bold** text and `inlineCode`.',
      '',
      '<script>window.__xssExecuted = "script";</script>',
      '',
      '<img src="x" onerror="window.__xssExecuted = \'img\'" />',
      '',
      '<svg onload="window.__xssExecuted = \'svg\'"><circle /></svg>',
      '',
      '<iframe src="javascript:alert(1)"></iframe>',
      '',
      '[JS Link](javascript:alert(1)) and [Data Link](data:text/html,<script>alert(1)</script>)',
      '',
      '[Entity JS](&#106;avascript:alert(1)) and [Tab JS](java\tscript:alert(1))',
      '',
      '![Blocked Pixel](https://evil.example/tracker.png)',
      '',
      '[Safe Link](https://example.com/docs)',
    ].join('\n');

    const message: UIMessage = {
      id: 'msg-xss-1',
      role: 'assistant',
      content: adversarialMarkdown,
      createdAt: '2026-11-11T00:00:00Z',
      sources: [
        {
          chunk_id: 'chunk-xss-1',
          document_id: 'doc-xss-1',
          document_name: '<script>evil.txt</script>',
          chunk_index: 0,
          content: '<img src=x onerror=alert(1)> Harmless snippet text.',
          similarity_score: 0.88,
        },
      ],
    };

    const { container } = render(<MessageItem message={message} />);

    const markdownBody = screen.getByTestId('message-markdown-body');
    expect(markdownBody.querySelector('script')).toBeNull();
    expect(markdownBody.querySelector('img')).toBeNull();
    expect(markdownBody.querySelector('svg')).toBeNull();
    expect(markdownBody.querySelector('iframe')).toBeNull();

    for (const el of Array.from(container.querySelectorAll('*'))) {
      expect(el.hasAttribute('onerror')).toBe(false);
      expect(el.hasAttribute('onload')).toBe(false);
      expect(el.hasAttribute('onclick')).toBe(false);
    }

    expect((window as unknown as Record<string, unknown>).__xssExecuted).toBeUndefined();

    // Legitimate markdown elements remain intact
    expect(screen.getByText('bold').tagName).toBe('STRONG');
    expect(screen.getByText('inlineCode').tagName).toBe('CODE');

    const safeLink = screen.getByRole('link', { name: 'Safe Link' });
    expect(safeLink).toHaveAttribute('href', 'https://example.com/docs');
    expect(safeLink).toHaveAttribute('target', '_blank');
    expect(safeLink).toHaveAttribute('rel', 'noopener noreferrer');

    // Unsafe URLs must not render clickable anchor elements
    expect(screen.queryByRole('link', { name: 'JS Link' })).toBeNull();
    expect(screen.queryByRole('link', { name: 'Data Link' })).toBeNull();
    expect(screen.queryByRole('link', { name: 'Entity JS' })).toBeNull();
    expect(screen.queryByRole('link', { name: 'Tab JS' })).toBeNull();
    expect(screen.getByText('JS Link')).toBeInTheDocument();
    expect(screen.getByText('Data Link')).toBeInTheDocument();
    expect(screen.getByText('Entity JS')).toBeInTheDocument();

    // Citation snapshot text is also safely escaped without live HTML nodes
    const citationCard = screen.getByTestId('source-citation-item');
    expect(citationCard.querySelector('script')).toBeNull();
    expect(citationCard.querySelector('img')).toBeNull();
    expect(screen.getByText(/Harmless snippet text\./)).toBeInTheDocument();
  });

  it('displays non-breaking notification when inspecting a citation whose parent document returns 404', async () => {
    vi.mocked(documentApi.fetchDocumentChunks).mockRejectedValueOnce(
      new ApiError(404, "Document 'doc-deleted' not found.", "Document 'doc-deleted' not found.", false),
    );

    const message: UIMessage = {
      id: 'msg-hist-1',
      role: 'assistant',
      content: 'Historical answer referencing [Source 1].',
      createdAt: '2026-11-11T00:00:00Z',
      sources: [
        {
          chunk_id: 'chunk-hist-1',
          document_id: 'doc-deleted',
          document_name: 'removed_policy.pdf',
          chunk_index: 2,
          content: 'Cached historical policy excerpt.',
          similarity_score: 0.91,
        },
      ],
    };

    render(<MessageItem message={message} />);

    const inspectBtn = screen.getByTestId('inspect-citation-button');
    expect(inspectBtn).toHaveTextContent('Inspect chunk');

    await userEvent.click(inspectBtn);

    await waitFor(() => {
      expect(screen.getByTestId('citation-removed-notice')).toHaveTextContent(
        'Source document has been removed from workspace',
      );
    });

    expect(documentApi.fetchDocumentChunks).toHaveBeenCalledWith(
      'doc-deleted',
      50,
      0,
      expect.any(AbortSignal),
    );
    expect(inspectBtn).toBeDisabled();
    expect(inspectBtn).toHaveTextContent('Removed');
    // Historical snapshot remains intact
    expect(screen.getByText(/removed_policy\.pdf/)).toBeInTheDocument();
    expect(screen.getByText('Cached historical policy excerpt.')).toBeInTheDocument();
    expect(screen.queryByTestId('citation-inspect-error')).not.toBeInTheDocument();
  });

  it('short-circuits immediately when document_id is in removedDocumentIds', async () => {
    const message: UIMessage = {
      id: 'msg-hist-2',
      role: 'assistant',
      content: 'Answer with deleted doc [Source 1].',
      createdAt: '2026-11-11T00:00:00Z',
      sources: [
        {
          chunk_id: 'chunk-hist-2',
          document_id: 'doc-gone',
          document_name: 'old_notes.txt',
          chunk_index: 0,
          content: 'Preserved snapshot.',
          similarity_score: 0.85,
        },
      ],
    };

    render(<MessageItem message={message} removedDocumentIds={new Set(['doc-gone'])} />);

    await userEvent.click(screen.getByTestId('inspect-citation-button'));

    expect(documentApi.fetchDocumentChunks).not.toHaveBeenCalled();
    expect(screen.getByTestId('citation-removed-notice')).toHaveTextContent(
      'Source document has been removed from workspace',
    );
  });

  it('opens inline chunk preview when document exists and handles transient non-404 errors gracefully', async () => {
    vi.mocked(documentApi.fetchDocumentChunks)
      .mockRejectedValueOnce(new ApiError(500, 'Internal server error', null, false))
      .mockResolvedValueOnce({
        document_id: 'doc-live',
        filename: 'live_spec.md',
        total_chunks: 2,
        limit: 50,
        offset: 0,
        chunks: [
          {
            id: 'chunk-live-0',
            chunk_index: 0,
            content: 'Live chunk zero body.',
            character_count: 21,
            has_embedding: true,
            created_at: '2026-11-11T00:00:00Z',
          },
        ],
      });

    const message: UIMessage = {
      id: 'msg-live-1',
      role: 'assistant',
      content: 'Grounded answer [Source 1].',
      createdAt: '2026-11-11T00:00:00Z',
      sources: [
        {
          chunk_id: 'chunk-live-0',
          document_id: 'doc-live',
          document_name: 'live_spec.md',
          chunk_index: 0,
          content: 'Live chunk zero body.',
          similarity_score: 0.94,
        },
      ],
    };

    render(<MessageItem message={message} />);

    // First click hits 500 -> dismissible non-breaking alert
    await userEvent.click(screen.getByTestId('inspect-citation-button'));
    await waitFor(() => {
      expect(screen.getByTestId('citation-inspect-error')).toHaveTextContent(
        'Internal server error',
      );
    });
    await userEvent.click(screen.getByRole('button', { name: /dismiss citation error/i }));
    expect(screen.queryByTestId('citation-inspect-error')).not.toBeInTheDocument();

    // Second click succeeds -> inline preview renders and closes cleanly
    await userEvent.click(screen.getByTestId('inspect-citation-button'));
    await waitFor(() => {
      expect(screen.getByTestId('citation-inline-preview')).toBeInTheDocument();
    });
    expect(screen.getByText('live_spec.md (2 chunks)')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /close chunk preview/i }));
    expect(screen.queryByTestId('citation-inline-preview')).not.toBeInTheDocument();
  });

  it('renders MetricsBadge only for assistant messages when metrics are provided', () => {
    const sampleMetrics = {
      dense_retrieval_ms: 11.2,
      lexical_retrieval_ms: 3.4,
      rerank_ms: 0.7,
      total_retrieval_ms: 15.8,
      ttft_ms: 38.0,
      llm_generation_ms: 120.5,
      total_duration_ms: 158.5,
      prompt_tokens: 90,
      completion_tokens: 24,
      total_tokens: 114,
      tokens_per_second: 199.2,
      chunks_retrieved: 2,
      search_mode: 'hybrid',
    };

    const assistantWithMetrics: UIMessage = {
      id: 'msg-metrics-1',
      role: 'assistant',
      content: 'Grounded answer.',
      createdAt: '2026-11-11T00:00:00Z',
      metrics: sampleMetrics,
    };

    const { rerender } = render(<MessageItem message={assistantWithMetrics} />);
    expect(screen.getByTestId('metrics-badge')).toBeInTheDocument();
    expect(screen.getByTestId('metrics-summary')).toHaveTextContent(
      '159ms · TTFT 38ms · 114 tokens (199.2 tok/s)',
    );

    const assistantWithoutMetrics: UIMessage = {
      id: 'msg-no-metrics',
      role: 'assistant',
      content: 'Plain answer.',
      createdAt: '2026-11-11T00:00:00Z',
    };
    rerender(<MessageItem message={assistantWithoutMetrics} />);
    expect(screen.queryByTestId('metrics-badge')).not.toBeInTheDocument();

    const userMessageWithMetrics: UIMessage = {
      id: 'msg-user-metrics',
      role: 'user',
      content: 'User prompt.',
      createdAt: '2026-11-11T00:00:00Z',
      metrics: sampleMetrics,
    };
    rerender(<MessageItem message={userMessageWithMetrics} />);
    expect(screen.queryByTestId('metrics-badge')).not.toBeInTheDocument();
  });
});


describe('MessageItem Rich Citation Pills & Deep Page Offset', () => {
  it('renders Document Sheet, Section, Page, Expanded Window pills and calculates page offset for inline inspection', async () => {
    vi.mocked(documentApi.fetchDocumentChunks).mockResolvedValueOnce({
      document_id: 'doc-deep',
      filename: 'manual.pdf',
      total_chunks: 120,
      limit: 50,
      offset: 50,
      chunks: [
        {
          id: 'chunk-62',
          chunk_index: 62,
          content: 'Page 2 target chunk text.',
          character_count: 25,
          has_embedding: true,
          created_at: '2026-11-26T10:00:00Z',
        },
      ],
    });

    const msg: UIMessage = {
      id: 'msg-rich-cit',
      role: 'assistant',
      content: 'Grounded details [Source 1] and [Source 2].',
      createdAt: '2026-11-26T10:00:00Z',
      sources: [
        {
          chunk_id: 'c-ficha',
          document_id: 'doc-deep',
          document_name: 'manual.pdf',
          chunk_index: 0,
          content: 'Author: Elena Vance.',
          similarity_score: 1.0,
          metadata_json: {
            chunk_type: 'document_ficha',
            injected_as_ficha: true,
          },
        },
        {
          chunk_id: 'c-62',
          document_id: 'doc-deep',
          document_name: 'manual.pdf',
          chunk_index: 62,
          content: 'Deep chunk text in chapter 4.',
          similarity_score: 0.89,
          metadata_json: {
            section_heading: 'Capítulo 4 Operaciones',
            page_number: 38,
            neighbor_expanded: true,
            expanded_chunk_range: [61, 63],
          },
        },
      ],
    };

    render(<MessageItem message={msg} />);

    expect(screen.getByTestId('source-ficha-badge')).toHaveTextContent('Document Sheet');
    expect(screen.getByTestId('source-section-badge')).toHaveTextContent('Capítulo 4 Operaciones');
    expect(screen.getByTestId('source-page-badge')).toHaveTextContent('Page 38');
    expect(screen.getByTestId('source-window-badge')).toHaveTextContent('Window #61–#63');

    const inspectButtons = screen.getAllByTestId('inspect-citation-button');
    await userEvent.click(inspectButtons[1]);

    await waitFor(() => {
      expect(documentApi.fetchDocumentChunks).toHaveBeenCalledWith(
        'doc-deep',
        50,
        50,
        expect.any(AbortSignal),
      );
    });
  });
});
