import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from '../App';
import * as apiClient from '../api/client';
import { AUTH_TOKEN_STORAGE_KEY, ApiError } from '../api/client';
import { AuthProvider } from '../context/AuthContext';
import * as authApi from '../services/authApi';
import * as conversationApi from '../services/conversationApi';
import * as documentApi from '../services/documentApi';

vi.mock('../services/authApi', () => ({
  login: vi.fn(),
  register: vi.fn(),
  getCurrentUser: vi.fn(),
}));

const MOCK_AUTH_USER = {
  id: 'user-test-1',
  email: 'testuser@example.com',
  role: 'user',
  is_active: true,
  created_at: '2026-11-11T00:00:00Z',
};

function renderApp() {
  return render(
    <AuthProvider>
      <App />
    </AuthProvider>,
  );
}

function seedAuthenticatedSession() {
  window.localStorage.setItem(AUTH_TOKEN_STORAGE_KEY, 'test-jwt-token');
  vi.mocked(authApi.getCurrentUser).mockResolvedValue(MOCK_AUTH_USER);
}

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>();
  return {
    ...actual,
    checkHealth: vi.fn(),
    createChatCompletion: vi.fn(),
    createWorkspace: vi.fn(),
    listWorkspaces: vi.fn(),
    streamRAGResponse: vi.fn(),
  };
});

vi.mock('../services/conversationApi', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../services/conversationApi')>();
  return {
    ...actual,
    listConversations: vi.fn(),
    getConversation: vi.fn(),
    updateConversation: vi.fn(),
    deleteConversation: vi.fn(),
  };
});

vi.mock('../services/documentApi', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../services/documentApi')>();
  return {
    ...actual,
    fetchWorkspaceDocuments: vi.fn().mockResolvedValue([]),
    uploadDocuments: vi.fn().mockResolvedValue([]),
    deleteDocument: vi.fn().mockResolvedValue(undefined),
    fetchDocumentChunks: vi.fn(),
  };
});

describe('AI Knowledge Platform Frontend — Integration', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    seedAuthenticatedSession();
    vi.mocked(apiClient.listWorkspaces).mockResolvedValue({
      items: [],
      total: 0,
      limit: 50,
      offset: 0,
    });
    vi.mocked(conversationApi.listConversations).mockResolvedValue([]);
  });

  // -------------------------------------------------------------------------
  // Test 1: Health check
  // -------------------------------------------------------------------------
  it('checks /health on mount and displays "Backend Online" when healthy, and "Backend Offline" when it fails', async () => {
    vi.mocked(apiClient.checkHealth).mockResolvedValueOnce({ status: 'ok' });

    renderApp();

    // Initial check should succeed
    await waitFor(() => {
      expect(screen.getByText('Backend Online')).toBeInTheDocument();
    });
    expect(apiClient.checkHealth).toHaveBeenCalledTimes(1);

    // Fail health check
    vi.mocked(apiClient.checkHealth).mockRejectedValueOnce(
      new ApiError(0, 'Failed to connect', 'Network down', true),
    );

    const refreshButton = screen.getByRole('button', { name: /refresh backend status/i });
    await userEvent.click(refreshButton);

    await waitFor(() => {
      expect(screen.getByText('Backend Offline')).toBeInTheDocument();
    });
    expect(apiClient.checkHealth).toHaveBeenCalledTimes(2);
    // Health refresh recovery back to online does not redundantly refetch workspaces
    vi.mocked(apiClient.checkHealth).mockResolvedValueOnce({ status: 'ok' });
    await userEvent.click(refreshButton);
    await waitFor(() => {
      expect(screen.getByText('Backend Online')).toBeInTheDocument();
    });
    expect(apiClient.listWorkspaces).toHaveBeenCalledTimes(1);
  });

  it('displays "Backend Online" when /health returns "healthy" diagnostic payload', async () => {
    vi.mocked(apiClient.checkHealth).mockResolvedValueOnce({
      status: 'healthy',
      version: '1.0.0',
      environment: 'production',
      timestamp: '2026-11-11T19:50:00Z',
      database: {
        status: 'connected',
        dialect: 'postgresql',
        vector_extension: 'pgvector_0.7.0',
      },
    });

    renderApp();

    await waitFor(() => {
      expect(screen.getByText('Backend Online')).toBeInTheDocument();
    });
  });

  // -------------------------------------------------------------------------
  // Test 2: Send message, loading, assistant response, and token telemetry
  // -------------------------------------------------------------------------
  it('sends a user message, displays loading state, renders assistant response and token telemetry', async () => {
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });

    let resolveCompletion: (value: any) => void = () => {};
    const completionPromise = new Promise((resolve) => {
      resolveCompletion = resolve;
    });
    vi.mocked(apiClient.createChatCompletion).mockReturnValueOnce(completionPromise as any);

    renderApp();

    // Verify empty state is rendered
    expect(screen.getByTestId('empty-state')).toBeInTheDocument();

    const input = screen.getByLabelText(/chat input/i);
    const sendButton = screen.getByRole('button', { name: /send message/i });

    await userEvent.type(input, 'What is the capital of France?');
    await userEvent.click(sendButton);

    // User message should immediately appear
    expect(screen.getByText('What is the capital of France?')).toBeInTheDocument();

    // Loading indicator should appear
    expect(screen.getByTestId('loading-indicator')).toBeInTheDocument();
    expect(screen.getByText('Generating response...')).toBeInTheDocument();

    // Resolve the completion
    resolveCompletion({
      message: 'The capital of France is Paris.',
      model: 'gpt-4o-mini',
      usage: {
        prompt_tokens: 14,
        completion_tokens: 7,
        total_tokens: 21,
      },
    });

    // Assistant response should appear and loading indicator should disappear
    await waitFor(() => {
      expect(screen.getByText('The capital of France is Paris.')).toBeInTheDocument();
    });
    expect(screen.queryByTestId('loading-indicator')).not.toBeInTheDocument();

    // Verify telemetry display
    expect(screen.getByTestId('assistant-telemetry')).toBeInTheDocument();
    expect(
      screen.getByText(/Prompt: 14 · Completion: 7 · Total: 21 tokens/),
    ).toBeInTheDocument();
    expect(screen.getByText('Tokens: 21')).toBeInTheDocument();
    expect(screen.getByText('Model: gpt-4o-mini')).toBeInTheDocument();
  });

  // -------------------------------------------------------------------------
  // Test 3: Multi-turn conversation and settings overrides
  // -------------------------------------------------------------------------
  it('sends multi-turn conversation history and includes system prompt and settings overrides in payload', async () => {
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });
    vi.mocked(apiClient.createChatCompletion)
      .mockResolvedValueOnce({
        message: 'Ahoy matey! I be ready to assist.',
        model: 'claude-3-haiku',
        usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 },
      })
      .mockResolvedValueOnce({
        message: 'The treasure is buried on the island!',
        model: 'claude-3-haiku',
        usage: { prompt_tokens: 35, completion_tokens: 10, total_tokens: 45 },
      });

    renderApp();

    // Open settings panel
    const settingsToggle = screen.getByRole('button', { name: /settings/i });
    await userEvent.click(settingsToggle);

    expect(screen.getByTestId('settings-panel')).toBeInTheDocument();

    // Change settings
    const systemPromptInput = screen.getByLabelText(/system prompt/i);
    await userEvent.clear(systemPromptInput);
    await userEvent.type(systemPromptInput, 'You are a pirate.');

    const modelInput = screen.getByLabelText(/model override/i);
    await userEvent.type(modelInput, 'claude-3-haiku');

    // First user message
    const input = screen.getByLabelText(/chat input/i);
    await userEvent.type(input, 'Ahoy!{enter}');

    await waitFor(() => {
      expect(screen.getByText('Ahoy matey! I be ready to assist.')).toBeInTheDocument();
    });

    // Verify first request payload
    expect(apiClient.createChatCompletion).toHaveBeenNthCalledWith(1, {
      messages: [
        { role: 'system', content: 'You are a pirate.' },
        { role: 'user', content: 'Ahoy!' },
      ],
      model: 'claude-3-haiku',
      temperature: 0.7,
      max_tokens: 1024,
    });

    // Second turn
    await userEvent.type(input, 'Where is the treasure?{enter}');

    await waitFor(() => {
      expect(screen.getByText('The treasure is buried on the island!')).toBeInTheDocument();
    });

    // Verify second request payload includes the whole history
    expect(apiClient.createChatCompletion).toHaveBeenNthCalledWith(2, {
      messages: [
        { role: 'system', content: 'You are a pirate.' },
        { role: 'user', content: 'Ahoy!' },
        { role: 'assistant', content: 'Ahoy matey! I be ready to assist.' },
        { role: 'user', content: 'Where is the treasure?' },
      ],
      model: 'claude-3-haiku',
      temperature: 0.7,
      max_tokens: 1024,
    });

    // Session tokens should be sum: 30 + 45 = 75
    expect(screen.getByText('Tokens: 75')).toBeInTheDocument();
  });

  // -------------------------------------------------------------------------
  // Test 4: Specific error banners (401, 429, 503, 504) and Retry
  // -------------------------------------------------------------------------
  it('displays specific error banners for backend errors and successfully retries without duplicating user message', async () => {
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });

    // Step 4a: 401 Auth Error (non-retryable)
    vi.mocked(apiClient.createChatCompletion).mockRejectedValueOnce(
      new ApiError(401, 'Authentication failed', 'Invalid API key provided', false),
    );

    renderApp();
    await screen.findByText('Backend Online');
    await screen.findByTestId('header-user-email');

    const input = screen.getByLabelText(/chat input/i);
    await userEvent.type(input, 'Hello AI{enter}');

    await waitFor(() => {
      expect(screen.getByTestId('error-banner')).toBeInTheDocument();
    });
    expect(screen.getByText('HTTP 401')).toBeInTheDocument();
    expect(screen.getByText('Authentication failed')).toBeInTheDocument();
    expect(screen.getByText('Invalid API key provided')).toBeInTheDocument();
    // Non-retryable error should not show retry button
    expect(screen.queryByRole('button', { name: /retry/i })).not.toBeInTheDocument();

    // Dismiss error
    await userEvent.click(screen.getByRole('button', { name: /dismiss error/i }));
    expect(screen.queryByTestId('error-banner')).not.toBeInTheDocument();

    // Step 4b: 429 Rate Limit Error (retryable)
    vi.mocked(apiClient.createChatCompletion)
      .mockRejectedValueOnce(
        new ApiError(429, 'Rate limit exceeded', 'Too many requests, retry after 5s', true),
      )
      .mockResolvedValueOnce({
        message: 'Recovered after retry!',
        model: 'gpt-4o-mini',
        usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
      });

    // Send another turn
    await userEvent.type(input, 'Try again please{enter}');

    await waitFor(() => {
      expect(screen.getByTestId('error-banner')).toBeInTheDocument();
    });
    expect(screen.getByText('HTTP 429')).toBeInTheDocument();
    expect(screen.getByText('Rate limit exceeded')).toBeInTheDocument();
    expect(screen.getByText('Too many requests, retry after 5s')).toBeInTheDocument();

    // Retry button should be present
    const retryButton = screen.getByRole('button', { name: /retry/i });
    expect(retryButton).toBeInTheDocument();

    // Click retry
    await userEvent.click(retryButton);

    // Verify recovery
    await waitFor(() => {
      expect(screen.getByText('Recovered after retry!')).toBeInTheDocument();
    });
    expect(screen.queryByTestId('error-banner')).not.toBeInTheDocument();

    // Ensure 'Try again please' was NOT duplicated
    const userMessages = screen.getAllByText('Try again please');
    expect(userMessages).toHaveLength(1);
  });

  // -------------------------------------------------------------------------
  // Test 5: Clear conversation history
  // -------------------------------------------------------------------------
  it('clears conversation history when clicking "Clear"', async () => {
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });
    vi.mocked(apiClient.createChatCompletion).mockResolvedValueOnce({
      message: 'Sure, I can help!',
      model: 'gpt-4o-mini',
      usage: { prompt_tokens: 5, completion_tokens: 5, total_tokens: 10 },
    });

    renderApp();
    await screen.findByText('Backend Online');
    await screen.findByTestId('header-user-email');

    const input = screen.getByLabelText(/chat input/i);
    await userEvent.type(input, 'Please help me{enter}');

    await waitFor(() => {
      expect(screen.getByText('Sure, I can help!')).toBeInTheDocument();
    });
    expect(screen.getByText('Tokens: 10')).toBeInTheDocument();

    // Clear conversation
    const clearButton = screen.getByRole('button', { name: /clear/i });
    await userEvent.click(clearButton);

    // Back to empty state
    await waitFor(() => {
      expect(screen.getByTestId('empty-state')).toBeInTheDocument();
    });
    expect(screen.queryByText('Please help me')).not.toBeInTheDocument();
    expect(screen.queryByText('Sure, I can help!')).not.toBeInTheDocument();
    expect(screen.getByText('Tokens: 0')).toBeInTheDocument();
  });

  // -------------------------------------------------------------------------
  // Test 6: Max Tokens input allows clearing while typing and falls back on blur
  // -------------------------------------------------------------------------
  it('allows clearing Max Tokens input while typing and applies 1024 fallback on blur', async () => {
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });
    vi.mocked(apiClient.createChatCompletion).mockResolvedValueOnce({
      message: 'Custom token limit response',
      model: 'gpt-4o-mini',
      usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
    });

    renderApp();

    await userEvent.click(screen.getByRole('button', { name: /settings/i }));

    const maxTokensInput = screen.getByLabelText(/max tokens/i) as HTMLInputElement;
    expect(maxTokensInput.value).toBe('1024');

    // Clear the input — should remain empty while typing instead of snapping back to 1024
    await userEvent.clear(maxTokensInput);
    expect(maxTokensInput.value).toBe('');

    // Type a new value and send a message
    await userEvent.type(maxTokensInput, '2048');
    expect(maxTokensInput.value).toBe('2048');

    const chatInput = screen.getByLabelText(/chat input/i);
    await userEvent.type(chatInput, 'Test custom tokens{enter}');

    await waitFor(() => {
      expect(screen.getByText('Custom token limit response')).toBeInTheDocument();
    });

    expect(apiClient.createChatCompletion).toHaveBeenCalledWith(
      expect.objectContaining({ max_tokens: 2048 }),
    );

    // Clear again and blur — should fall back to 1024 on blur
    await userEvent.clear(maxTokensInput);
    expect(maxTokensInput.value).toBe('');
    await userEvent.tab();
    expect(maxTokensInput.value).toBe('1024');
  });
});

describe('AI Knowledge Platform Frontend — SSE Streaming Integration', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    seedAuthenticatedSession();
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });
    vi.mocked(apiClient.listWorkspaces).mockResolvedValue({
      items: [
        {
          id: 'ws-astronomy-1',
          name: 'Astronomy Docs',
          description: 'Mars facts',
          created_at: '2026-11-10T00:00:00Z',
          updated_at: '2026-11-10T00:00:00Z',
        },
      ],
      total: 1,
      limit: 50,
      offset: 0,
    });
    vi.mocked(conversationApi.listConversations).mockResolvedValue([]);
  });

  it('streams RAG tokens in real-time, renders source citations, and re-enables input on done', async () => {
    let capturedOptions: any;
    let resolveStream: () => void = () => {};
    vi.mocked(apiClient.streamRAGResponse).mockImplementationOnce(
      async (_wsId, _question, options) => {
        capturedOptions = options;
        await new Promise<void>((resolve) => {
          resolveStream = resolve;
        });
      },
    );

    renderApp();

    const selector = await screen.findByLabelText(/workspace selector/i);
    await waitFor(() => {
      expect(screen.getByRole('option', { name: 'RAG: Astronomy Docs' })).toBeInTheDocument();
    });
    await userEvent.selectOptions(selector, 'ws-astronomy-1');

    const input = screen.getByLabelText(/chat input/i);
    await userEvent.type(input, 'What is Olympus Mons?{enter}');

    await waitFor(() => {
      expect(apiClient.streamRAGResponse).toHaveBeenCalledTimes(1);
    });
    expect(input).toBeDisabled();
    expect(screen.getByRole('button', { name: /stop generating/i })).toBeInTheDocument();

    act(() => {
      capturedOptions.onSources([
        {
          chunk_id: 'chunk-1',
          document_id: 'doc-1',
          document_name: 'mars_facts.txt',
          chunk_index: 0,
          content: 'Olympus Mons is the largest volcano on Mars.',
          similarity_score: 0.93,
        },
      ]);
    });

    expect(screen.getByTestId('message-sources')).toBeInTheDocument();
    expect(screen.getByText(/mars_facts\.txt/)).toBeInTheDocument();

    act(() => {
      capturedOptions.onToken('Olympus Mons ');
    });
    expect(screen.getByText('Olympus Mons')).toBeInTheDocument();

    act(() => {
      capturedOptions.onToken('is the largest volcano.');
      capturedOptions.onDone({ finish_reason: 'stop' });
      resolveStream();
    });

    await waitFor(() => {
      expect(input).not.toBeDisabled();
    });
    expect(screen.getByText('Olympus Mons is the largest volcano.')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /stop generating/i })).not.toBeInTheDocument();
  });

  it('aborts active SSE stream when clicking Stop generating and preserves partial text', async () => {
    let capturedOptions: any;
    let resolveStream: () => void = () => {};
    vi.mocked(apiClient.streamRAGResponse).mockImplementationOnce(
      async (_wsId, _question, options) => {
        capturedOptions = options;
        await new Promise<void>((resolve) => {
          resolveStream = resolve;
          options?.signal?.addEventListener('abort', () => resolve(), { once: true });
        });
      },
    );

    renderApp();

    await waitFor(() => {
      expect(screen.getByRole('option', { name: 'RAG: Astronomy Docs' })).toBeInTheDocument();
    });
    await userEvent.selectOptions(screen.getByLabelText(/workspace selector/i), 'ws-astronomy-1');

    const input = screen.getByLabelText(/chat input/i);
    await userEvent.type(input, 'Stream and stop{enter}');

    await waitFor(() => {
      expect(capturedOptions).toBeDefined();
    });

    act(() => {
      capturedOptions.onToken('Partial streamed answer');
    });
    expect(screen.getByText('Partial streamed answer')).toBeInTheDocument();

    const stopBtn = screen.getByRole('button', { name: /stop generating/i });
    await userEvent.click(stopBtn);

    expect(capturedOptions.signal.aborted).toBe(true);
    act(() => {
      resolveStream();
    });

    await waitFor(() => {
      expect(input).not.toBeDisabled();
    });
    expect(screen.getByText('Partial streamed answer')).toBeInTheDocument();
    expect(screen.queryByTestId('error-banner')).not.toBeInTheDocument();
  });
});

describe('AI Knowledge Platform Frontend — Conversation Persistence', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    seedAuthenticatedSession();
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });
    vi.mocked(apiClient.listWorkspaces).mockResolvedValue({
      items: [
        {
          id: 'ws-1',
          name: 'Knowledge Base',
          description: null,
          created_at: '2026-11-10T00:00:00Z',
          updated_at: '2026-11-10T00:00:00Z',
        },
      ],
      total: 1,
      limit: 50,
      offset: 0,
    });
  });

  it('loads historical conversation with citations and starts a new chat cleanly', async () => {
    vi.mocked(conversationApi.listConversations).mockResolvedValue([
      {
        id: 'conv-persisted-1',
        workspace_id: 'ws-1',
        title: 'Saved Mars Thread',
        created_at: '2026-11-10T09:00:00Z',
        updated_at: '2026-11-10T09:05:00Z',
      },
    ]);
    vi.mocked(conversationApi.getConversation).mockResolvedValueOnce({
      id: 'conv-persisted-1',
      workspace_id: 'ws-1',
      title: 'Saved Mars Thread',
      created_at: '2026-11-10T09:00:00Z',
      updated_at: '2026-11-10T09:05:00Z',
      messages: [
        {
          id: 'm1',
          conversation_id: 'conv-persisted-1',
          role: 'user',
          content: 'Where is Olympus Mons?',
          citations: null,
          created_at: '2026-11-10T09:00:00Z',
        },
        {
          id: 'm2',
          conversation_id: 'conv-persisted-1',
          role: 'assistant',
          content: 'Olympus Mons is located on Mars [Source 1].',
          citations: [
            {
              chunk_id: 'c-1',
              document_id: 'd-1',
              document_name: 'mars_atlas.pdf',
              chunk_index: 3,
              content: 'Olympus Mons sits in the Tharsis region of Mars.',
              similarity_score: 0.91,
            },
          ],
          created_at: '2026-11-10T09:01:00Z',
        },
      ],
    });

    renderApp();

    const threadBtn = await screen.findByRole('button', { name: /Saved Mars Thread/i });
    await userEvent.click(threadBtn);

    await waitFor(() => {
      expect(screen.getByText('Where is Olympus Mons?')).toBeInTheDocument();
    });
    expect(screen.getByText(/Olympus Mons is located on Mars/)).toBeInTheDocument();
    expect(screen.getByTestId('message-sources')).toBeInTheDocument();
    expect(screen.getByText(/mars_atlas\.pdf/)).toBeInTheDocument();

    // Start new chat resets active conversation & messages
    await userEvent.click(screen.getByRole('button', { name: /new chat/i }));
    await waitFor(() => {
      expect(screen.getByTestId('empty-state')).toBeInTheDocument();
    });
    expect(screen.queryByText('Where is Olympus Mons?')).not.toBeInTheDocument();
  });

  it('tracks activeConversationId across multi-turn RAG streams and refreshes sidebar', async () => {
    vi.mocked(conversationApi.listConversations)
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        {
          id: 'conv-auto-1',
          workspace_id: 'ws-1',
          title: 'First question',
          created_at: '2026-11-10T10:00:00Z',
          updated_at: '2026-11-10T10:00:05Z',
        },
      ]);

    vi.mocked(apiClient.streamRAGResponse)
      .mockImplementationOnce(async (_wsId, _q, options) => {
        options?.onConversationId?.('conv-auto-1');
        options?.onToken?.('First reply.');
        options?.onDone?.({ finish_reason: 'stop' });
      })
      .mockImplementationOnce(async (_wsId, _q, options) => {
        options?.onToken?.('Second reply.');
        options?.onDone?.({ finish_reason: 'stop' });
      });

    renderApp();

    const selector = await screen.findByLabelText(/workspace selector/i);
    await waitFor(() => {
      expect(screen.getByRole('option', { name: 'RAG: Knowledge Base' })).toBeInTheDocument();
    });
    await userEvent.selectOptions(selector, 'ws-1');

    const input = screen.getByLabelText(/chat input/i);
    await userEvent.type(input, 'First question{enter}');

    await waitFor(() => {
      expect(screen.getByText('First reply.')).toBeInTheDocument();
    });
    expect(apiClient.streamRAGResponse).toHaveBeenNthCalledWith(
      1,
      'ws-1',
      'First question',
      expect.objectContaining({ conversation_id: undefined }),
    );

    await userEvent.type(input, 'Follow-up question{enter}');
    await waitFor(() => {
      expect(screen.getByText('Second reply.')).toBeInTheDocument();
    });
    expect(apiClient.streamRAGResponse).toHaveBeenNthCalledWith(
      2,
      'ws-1',
      'Follow-up question',
      expect.objectContaining({ conversation_id: 'conv-auto-1' }),
    );
  });
});

describe('AI Knowledge Platform Frontend — Hybrid Search & Citations', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    seedAuthenticatedSession();
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });
    vi.mocked(apiClient.listWorkspaces).mockResolvedValue({
      items: [
        {
          id: 'ws-hybrid-1',
          name: 'Hybrid Docs',
          description: null,
          created_at: '2026-11-10T00:00:00Z',
          updated_at: '2026-11-10T00:00:00Z',
        },
      ],
      total: 1,
      limit: 50,
      offset: 0,
    });
    vi.mocked(conversationApi.listConversations).mockResolvedValue([]);
  });

  it('persists selected search_mode in localStorage, sends it in RAG stream payload, and renders citation badges', async () => {
    vi.mocked(apiClient.streamRAGResponse).mockImplementationOnce(
      async (_wsId, _question, options) => {
        options?.onSources?.([
          {
            chunk_id: 'c-hybrid',
            document_id: 'd-hybrid',
            document_name: 'rrf_notes.md',
            chunk_index: 0,
            content: 'Reciprocal Rank Fusion merges semantic and lexical rankings.',
            similarity_score: 0.962,
            combined_score: 0.0161,
            match_type: 'hybrid',
          },
          {
            chunk_id: 'c-lexical',
            document_id: 'd-lexical',
            document_name: 'error_codes.txt',
            chunk_index: 4,
            content: 'ERR_429_QUOTA indicates rate limiting.',
            similarity_score: 0.64,
            match_type: 'lexical',
          },
        ]);
        options?.onToken?.('Hybrid retrieval answer.');
        options?.onDone?.({ finish_reason: 'stop' });
      },
    );

    const { unmount } = renderApp();

    // Defaults to Hybrid
    const hybridBtn = screen.getByRole('button', { name: 'Hybrid' });
    const lexicalBtn = screen.getByRole('button', { name: 'Lexical' });
    expect(hybridBtn).toHaveAttribute('aria-pressed', 'true');

    // Switch to Lexical and verify localStorage persistence across remount
    await userEvent.click(lexicalBtn);
    expect(lexicalBtn).toHaveAttribute('aria-pressed', 'true');
    expect(window.localStorage.getItem('ai_knowledge_platform_search_mode')).toBe('lexical');

    unmount();
    renderApp();
    expect(screen.getByRole('button', { name: 'Lexical' })).toHaveAttribute('aria-pressed', 'true');

    // Select workspace and send RAG query
    const selector = await screen.findByLabelText(/workspace selector/i);
    await waitFor(() => {
      expect(screen.getByRole('option', { name: 'RAG: Hybrid Docs' })).toBeInTheDocument();
    });
    await userEvent.selectOptions(selector, 'ws-hybrid-1');

    const input = screen.getByLabelText(/chat input/i);
    await userEvent.type(input, 'Explain RRF and ERR_429_QUOTA{enter}');

    await waitFor(() => {
      expect(screen.getByText('Hybrid retrieval answer.')).toBeInTheDocument();
    });

    expect(apiClient.streamRAGResponse).toHaveBeenCalledWith(
      'ws-hybrid-1',
      'Explain RRF and ERR_429_QUOTA',
      expect.objectContaining({ search_mode: 'lexical' }),
    );

    const badges = screen.getAllByTestId('source-match-badge');
    expect(badges.map((b) => b.textContent)).toEqual(['Hybrid', 'Lexical']);
    const scores = screen.getAllByTestId('source-relevance-score');
    expect(scores.map((s) => s.textContent)).toEqual(['96.2%', '64.0%']);
  });
});

describe('AI Knowledge Platform Frontend — Document Management & Chunk Inspector', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    seedAuthenticatedSession();
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });
    vi.mocked(apiClient.listWorkspaces).mockResolvedValue({
      items: [
        {
          id: 'ws-docs-1',
          name: 'Engineering Docs',
          description: null,
          created_at: '2026-11-10T00:00:00Z',
          updated_at: '2026-11-10T00:00:00Z',
        },
      ],
      total: 1,
      limit: 50,
      offset: 0,
    });
    vi.mocked(conversationApi.listConversations).mockResolvedValue([]);
    vi.mocked(documentApi.fetchWorkspaceDocuments).mockResolvedValue([
      {
        id: 'doc-eng-1',
        workspace_id: 'ws-docs-1',
        filename: 'architecture.md',
        file_type: 'md',
        content_type: 'text/markdown',
        file_size_bytes: 2048,
        chunk_count: 3,
        status: 'indexed',
        created_at: '2026-11-10T12:00:00Z',
      },
    ]);
    vi.mocked(documentApi.fetchDocumentChunks).mockResolvedValue({
      document_id: 'doc-eng-1',
      filename: 'architecture.md',
      total_chunks: 3,
      limit: 50,
      offset: 0,
      chunks: [
        {
          id: 'chunk-0',
          chunk_index: 0,
          content: 'System overview chunk zero.',
          character_count: 27,
          has_embedding: true,
          created_at: '2026-11-10T12:00:00Z',
        },
      ],
    });
  });

  it('opens DocumentManagerModal from Header with document count badge and launches ChunkViewerModal', async () => {
    renderApp();

    const manageDocsBtn = screen.getByTestId('manage-documents-button');
    expect(manageDocsBtn).toBeDisabled();

    const selector = await screen.findByLabelText(/workspace selector/i);
    await waitFor(() => {
      expect(screen.getByRole('option', { name: 'RAG: Engineering Docs' })).toBeInTheDocument();
    });
    await userEvent.selectOptions(selector, 'ws-docs-1');

    await waitFor(() => {
      expect(manageDocsBtn).not.toBeDisabled();
      expect(screen.getByTestId('header-document-count')).toHaveTextContent('1');
    });

    await userEvent.click(manageDocsBtn);
    expect(screen.getByTestId('document-manager-modal')).toBeInTheDocument();
    expect(screen.getByText('architecture.md')).toBeInTheDocument();

    await userEvent.click(
      screen.getByRole('button', { name: /inspect chunks for architecture\.md/i }),
    );
    await waitFor(() => {
      expect(screen.getByTestId('chunk-viewer-modal')).toBeInTheDocument();
    });
    expect(screen.getByText('System overview chunk zero.')).toBeInTheDocument();
    expect(documentApi.fetchDocumentChunks).toHaveBeenCalledWith(
      'doc-eng-1',
      50,
      0,
      expect.any(AbortSignal),
    );
  });

  it('handles citation chunk inspection for both existing and deleted documents gracefully in chat view', async () => {
    vi.mocked(conversationApi.listConversations).mockResolvedValue([
      {
        id: 'conv-cit-1',
        workspace_id: 'ws-docs-1',
        title: 'Mixed Citations Thread',
        created_at: '2026-11-10T10:00:00Z',
        updated_at: '2026-11-10T10:05:00Z',
      },
    ]);
    vi.mocked(conversationApi.getConversation).mockResolvedValueOnce({
      id: 'conv-cit-1',
      workspace_id: 'ws-docs-1',
      title: 'Mixed Citations Thread',
      created_at: '2026-11-10T10:00:00Z',
      updated_at: '2026-11-10T10:05:00Z',
      messages: [
        {
          id: 'msg-u1',
          conversation_id: 'conv-cit-1',
          role: 'user',
          content: 'Compare old and current architecture',
          citations: null,
          created_at: '2026-11-10T10:00:00Z',
        },
        {
          id: 'msg-a1',
          conversation_id: 'conv-cit-1',
          role: 'assistant',
          content: 'See [Source 1] and [Source 2].',
          citations: [
            {
              chunk_id: 'c-deleted',
              document_id: 'doc-removed-99',
              document_name: 'deleted_notes.txt',
              chunk_index: 0,
              content: 'Deleted snapshot content.',
              similarity_score: 0.87,
            },
            {
              chunk_id: 'c-live',
              document_id: 'doc-eng-1',
              document_name: 'architecture.md',
              chunk_index: 0,
              content: 'System overview chunk zero.',
              similarity_score: 0.95,
            },
          ],
          created_at: '2026-11-10T10:01:00Z',
        },
      ],
    });

    vi.mocked(documentApi.fetchDocumentChunks).mockRejectedValueOnce(
      new ApiError(404, "Document 'doc-removed-99' not found.", "Document 'doc-removed-99' not found.", false),
    );

    renderApp();

    const threadBtn = await screen.findByRole('button', { name: /Mixed Citations Thread/i });
    await userEvent.click(threadBtn);

    await waitFor(() => {
      expect(screen.getByText(/deleted_notes\.txt/)).toBeInTheDocument();
    });

    const inspectDeletedBtn = screen.getByRole('button', {
      name: /inspect chunk from deleted_notes\.txt/i,
    });
    await userEvent.click(inspectDeletedBtn);

    await waitFor(() => {
      expect(screen.getByTestId('citation-removed-notice')).toHaveTextContent(
        'Source document has been removed from workspace',
      );
    });
    expect(screen.queryByTestId('chunk-viewer-modal')).not.toBeInTheDocument();

    // Inspecting existing citation opens ChunkViewerModal cleanly
    const inspectLiveBtn = screen.getByRole('button', {
      name: /inspect chunk from architecture\.md/i,
    });
    await userEvent.click(inspectLiveBtn);

    await waitFor(() => {
      expect(screen.getByTestId('chunk-viewer-modal')).toBeInTheDocument();
    });
    expect(screen.getByText(/Chunks — architecture\.md/)).toBeInTheDocument();
  });
});

describe('AI Knowledge Platform Frontend — Auth Flow & Tenant Reset', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });
    vi.mocked(apiClient.listWorkspaces).mockResolvedValue({
      items: [
        {
          id: 'ws-auth-1',
          name: 'Private Tenant WS',
          description: null,
          created_at: '2026-11-11T00:00:00Z',
          updated_at: '2026-11-11T00:00:00Z',
        },
      ],
      total: 1,
      limit: 50,
      offset: 0,
    });
    vi.mocked(conversationApi.listConversations).mockResolvedValue([
      {
        id: 'conv-auth-1',
        workspace_id: 'ws-auth-1',
        title: 'Private Thread',
        created_at: '2026-11-11T00:00:00Z',
        updated_at: '2026-11-11T00:00:00Z',
      },
    ]);
  });

  it('signs in via AuthModal, loads tenant workspaces/conversations, and clears data on Logout', async () => {
    vi.mocked(authApi.login).mockResolvedValueOnce({
      access_token: 'jwt-tenant-1',
      token_type: 'bearer',
      user: MOCK_AUTH_USER,
    });

    renderApp();

    await waitFor(() => {
      expect(screen.getByText('Backend Online')).toBeInTheDocument();
    });

    // Unauthenticated boot skips tenant fetches and renders Sign In button
    expect(screen.getByTestId('signin-button')).toBeInTheDocument();
    expect(apiClient.listWorkspaces).not.toHaveBeenCalled();
    expect(conversationApi.listConversations).not.toHaveBeenCalled();

    // Open AuthModal and sign in
    await userEvent.click(screen.getByTestId('signin-button'));
    expect(screen.getByTestId('auth-modal')).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText(/^email$/i), 'testuser@example.com');
    await userEvent.type(screen.getByLabelText(/^password$/i), 'ValidPass123!');
    await userEvent.click(screen.getByTestId('auth-submit-button'));

    await waitFor(() => {
      expect(screen.getByTestId('header-user-email')).toHaveTextContent('testuser@example.com');
    });

    // Tenant data loads automatically after login
    await waitFor(() => {
      expect(screen.getByRole('option', { name: 'RAG: Private Tenant WS' })).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /Private Thread/i })).toBeInTheDocument();
    });

    // Logout clears tenant data and reverts Header to Sign In
    await userEvent.click(screen.getByTestId('logout-button'));
    expect(screen.getByTestId('signin-button')).toBeInTheDocument();
    expect(screen.queryByRole('option', { name: 'RAG: Private Tenant WS' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Private Thread/i })).not.toBeInTheDocument();
  });

  it('creates a new workspace from the header button and selects it', async () => {
    vi.mocked(authApi.getCurrentUser).mockResolvedValueOnce(MOCK_AUTH_USER);
    window.localStorage.setItem(AUTH_TOKEN_STORAGE_KEY, 'jwt-ws-create');
    vi.mocked(apiClient.createWorkspace).mockResolvedValueOnce({
      id: 'ws-created-1',
      name: 'Browser Validation Suite',
      description: 'Created from header modal',
      created_at: '2026-11-11T01:00:00Z',
      updated_at: '2026-11-11T01:00:00Z',
    });

    renderApp();

    await waitFor(() => {
      expect(screen.getByTestId('header-user-email')).toHaveTextContent('testuser@example.com');
    });

    await userEvent.click(screen.getByTestId('create-workspace-button'));
    expect(screen.getByTestId('create-workspace-modal')).toBeInTheDocument();

    await userEvent.type(screen.getByTestId('workspace-name-input'), 'Browser Validation Suite');
    await userEvent.click(screen.getByTestId('create-workspace-submit'));

    await waitFor(() => {
      expect(screen.queryByTestId('create-workspace-modal')).not.toBeInTheDocument();
    });
    expect(apiClient.createWorkspace).toHaveBeenCalledWith({
      name: 'Browser Validation Suite',
      description: null,
    });
    const selector = screen.getByLabelText(/workspace selector/i) as HTMLSelectElement;
    expect(selector.value).toBe('ws-created-1');
  });
});


describe('AI Knowledge Platform Frontend — Phase 4 Citation Page Jump & Settings Scope', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    seedAuthenticatedSession();
    vi.mocked(apiClient.checkHealth).mockResolvedValue({ status: 'ok' });
    vi.mocked(apiClient.listWorkspaces).mockResolvedValue({
      items: [
        {
          id: 'ws-p4-1',
          name: 'Phase 4 WS',
          created_at: '2026-11-26T10:00:00Z',
          updated_at: '2026-11-26T10:00:00Z',
        },
      ],
      total: 1,
      limit: 50,
      offset: 0,
    });
    vi.mocked(conversationApi.listConversations).mockResolvedValue([]);
    vi.mocked(documentApi.fetchWorkspaceDocuments).mockResolvedValue([]);
  });

  it('opens ChunkViewerModal at exact target page offset for deep citation and displays System Prompt scope note', async () => {
    vi.mocked(conversationApi.listConversations).mockResolvedValue([
      {
        id: 'conv-deep-1',
        workspace_id: 'ws-p4-1',
        title: 'Deep Jump Thread',
        created_at: '2026-11-26T10:00:00Z',
        updated_at: '2026-11-26T10:01:00Z',
      },
    ]);
    vi.mocked(conversationApi.getConversation).mockResolvedValueOnce({
      id: 'conv-deep-1',
      workspace_id: 'ws-p4-1',
      title: 'Deep Jump Thread',
      created_at: '2026-11-26T10:00:00Z',
      updated_at: '2026-11-26T10:01:00Z',
      messages: [
        {
          id: 'm-u',
          conversation_id: 'conv-deep-1',
          role: 'user',
          content: 'Check deep section',
          citations: null,
          created_at: '2026-11-26T10:00:00Z',
        },
        {
          id: 'm-a',
          conversation_id: 'conv-deep-1',
          role: 'assistant',
          content: 'Verified in [Source 1].',
          citations: [
            {
              chunk_id: 'chunk-65',
              document_id: 'doc-deep-65',
              document_name: 'manual_operativo.pdf',
              chunk_index: 65,
              content: 'Clause from page 2 of chunks.',
              similarity_score: 0.92,
              metadata_json: { section_heading: 'Capítulo 5', page_number: 42 },
            },
          ],
          created_at: '2026-11-26T10:01:00Z',
        },
      ],
    });
    vi.mocked(documentApi.fetchDocumentChunks).mockResolvedValueOnce({
      document_id: 'doc-deep-65',
      filename: 'manual_operativo.pdf',
      total_chunks: 90,
      limit: 50,
      offset: 50,
      chunks: [
        {
          id: 'chunk-65',
          chunk_index: 65,
          content: 'Clause from page 2 of chunks.',
          character_count: 29,
          has_embedding: true,
          metadata_json: { section_heading: 'Capítulo 5', page_number: 42 },
          created_at: '2026-11-26T10:00:00Z',
        },
      ],
    });

    renderApp();

    const settingsBtn = screen.getByRole('button', { name: /settings/i });
    await userEvent.click(settingsBtn);
    expect(screen.getByTestId('system-prompt-scope-note')).toHaveTextContent(
      /Direct Chat only/i,
    );

    const threadBtn = await screen.findByRole('button', { name: /Deep Jump Thread/i });
    await userEvent.click(threadBtn);

    const inspectBtn = await screen.findByRole('button', {
      name: /inspect chunk from manual_operativo\.pdf/i,
    });
    await userEvent.click(inspectBtn);

    await waitFor(() => {
      expect(documentApi.fetchDocumentChunks).toHaveBeenCalledWith(
        'doc-deep-65',
        50,
        50,
        expect.any(AbortSignal),
      );
      expect(screen.getByTestId('chunk-viewer-modal')).toBeInTheDocument();
    });
    expect(screen.getByTestId('chunk-target-badge')).toHaveTextContent('Target Citation');
    expect(screen.getByTestId('chunk-card')).toHaveAttribute('data-highlighted', 'true');
  });
});
