import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MetricsBadge } from '../components/Chat/MetricsBadge';
import type { RAGMetrics } from '../types/chat';

const SAMPLE_METRICS: RAGMetrics = {
  dense_retrieval_ms: 14.32,
  lexical_retrieval_ms: 6.84,
  rerank_ms: 1.49,
  total_retrieval_ms: 23.1,
  ttft_ms: 42.4,
  llm_generation_ms: 207.6,
  total_duration_ms: 250.4,
  prompt_tokens: 162,
  completion_tokens: 18,
  total_tokens: 180,
  tokens_per_second: 45.24,
  chunks_retrieved: 4,
  search_mode: 'hybrid',
};

describe('MetricsBadge', () => {
  it('renders compact telemetry pill and search mode badge collapsed by default', () => {
    render(<MetricsBadge metrics={SAMPLE_METRICS} />);

    expect(screen.getByTestId('metrics-search-mode')).toHaveTextContent('Hybrid');
    expect(screen.getByTestId('metrics-summary')).toHaveTextContent(
      '250ms · TTFT 42ms · 180 tokens (45.2 tok/s)',
    );

    const toggle = screen.getByTestId('metrics-toggle');
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByTestId('metrics-details')).not.toBeInTheDocument();
  });

  it('expands and collapses full telemetry inspector breakdown on click', async () => {
    render(<MetricsBadge metrics={{ ...SAMPLE_METRICS, search_mode: 'semantic' }} />);

    expect(screen.getByTestId('metrics-search-mode')).toHaveTextContent('Semantic');

    const toggle = screen.getByTestId('metrics-toggle');
    await userEvent.click(toggle);

    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    const details = screen.getByTestId('metrics-details');
    expect(details).toBeInTheDocument();

    expect(details).toHaveTextContent('Dense Search');
    expect(details).toHaveTextContent('14.3 ms');
    expect(details).toHaveTextContent('Lexical (BM25)');
    expect(details).toHaveTextContent('6.8 ms');
    expect(details).toHaveTextContent('RRF Rerank');
    expect(details).toHaveTextContent('1.5 ms');
    expect(details).toHaveTextContent('Total Retrieval');
    expect(details).toHaveTextContent('23.1 ms');
    expect(details).toHaveTextContent('Injected Chunks');
    expect(details).toHaveTextContent('4');

    expect(details).toHaveTextContent('TTFT (Time to First Token)');
    expect(details).toHaveTextContent('42.4 ms');
    expect(details).toHaveTextContent('LLM Streaming');
    expect(details).toHaveTextContent('207.6 ms');
    expect(details).toHaveTextContent('Total Pipeline');
    expect(details).toHaveTextContent('250.4 ms');
    expect(details).toHaveTextContent('Speed');
    expect(details).toHaveTextContent('45.2 tok/s');

    expect(details).toHaveTextContent('Context Prompt Tokens');
    expect(details).toHaveTextContent('162');
    expect(details).toHaveTextContent('Completion Tokens');
    expect(details).toHaveTextContent('18');
    expect(details).toHaveTextContent('Total Consumed Tokens');
    expect(details).toHaveTextContent('180');

    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByTestId('metrics-details')).not.toBeInTheDocument();
  });

  it('renders zero, negative, and non-finite boundary values safely without NaN or Infinity', async () => {
    const boundaryMetrics: RAGMetrics = {
      dense_retrieval_ms: 0,
      lexical_retrieval_ms: 0,
      rerank_ms: -2,
      total_retrieval_ms: Number.NaN,
      ttft_ms: 0,
      llm_generation_ms: 0,
      total_duration_ms: Number.POSITIVE_INFINITY,
      prompt_tokens: 0,
      completion_tokens: 0,
      total_tokens: 0,
      tokens_per_second: Number.NaN,
      chunks_retrieved: 0,
      search_mode: 'lexical',
    };

    render(<MetricsBadge metrics={boundaryMetrics} />);

    expect(screen.getByTestId('metrics-search-mode')).toHaveTextContent('Lexical');
    expect(screen.getByTestId('metrics-summary')).toHaveTextContent(
      '0ms · TTFT 0ms · 0 tokens (0.0 tok/s)',
    );

    await userEvent.click(screen.getByTestId('metrics-toggle'));
    const details = screen.getByTestId('metrics-details');
    expect(details.textContent).not.toContain('NaN');
    expect(details.textContent).not.toContain('Infinity');
    expect(details).toHaveTextContent('0.0 ms');
    expect(details).toHaveTextContent('0.0 tok/s');
  });
});
