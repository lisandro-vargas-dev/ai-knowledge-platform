import { expect, test } from '@playwright/test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const currentDir = path.dirname(fileURLToPath(import.meta.url));
const screenshotsDir = path.join(currentDir, 'screenshots');

const TEST_USER_EMAIL = 'browser.tester@example.com';
const TEST_USER_PASSWORD = 'SecurePassword123!';
const WORKSPACE_NAME = 'Browser Validation Suite';
const DOC_FILENAME = 'validation-knowledge.txt';
const FIRST_QUERY = 'What port does Helios Gateway use?';
const FOLLOWUP_QUERY = 'Can you summarize what you just said in bullet points?';

const SYNTHETIC_KNOWLEDGE_CONTENT = [
  'Paragraph 1 — Helios Telemetry Gateway Architecture: The Helios Telemetry Gateway operates on Quantum-Mesh protocol v4.2 over mutual-TLS TCP port 9443 with deterministic end-to-end ingestion latency below 12 milliseconds. Every incoming telemetry packet carries a signed SHA-256 tenant envelope and is validated by the edge gateway before entering the processing bus.',
  'Paragraph 2 — Aurora Storage and Vector Indexing Engine: The Aurora Storage Engine partitions ingested workspace knowledge into 500-character recursive overlapping segments and generates 1536-dimensional embeddings stored in PostgreSQL with pgvector HNSW cosine indexes. Hybrid retrieval merges dense vector similarity with Okapi BM25 lexical scores using Reciprocal Rank Fusion with smoothing constant k equals 60.',
  'Paragraph 3 — Zephyr Multi-Region Disaster Recovery: The Zephyr Disaster Recovery subsystem executes encrypted incremental snapshots every 60 minutes across three geographically separated availability zones to preserve zero data loss RPO. Automated failover verification drills continuously test read replicas and restore integrity hashes without interrupting live workspace queries.',
].join('\n\n');

function extractMetricNumber(text: string): number {
  const match = text.match(/-?\d+(?:\.\d+)?/);
  if (!match) {
    throw new Error(`Expected numeric metric in text: "${text}"`);
  }
  const value = Number(match[0]);
  expect(Number.isFinite(value)).toBe(true);
  return value;
}

test.describe('AI Knowledge Platform — End-to-End Real Browser Verification (M1–M14)', () => {
  test('executes complete authenticated RAG user journey with screenshots and DOM assertions', async ({
    page,
  }) => {
    fs.mkdirSync(screenshotsDir, { recursive: true });
    const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rag-e2e-'));
    const tempDocPath = path.join(tempDir, DOC_FILENAME);
    fs.writeFileSync(tempDocPath, SYNTHETIC_KNOWLEDGE_CONTENT, 'utf-8');

    const pageErrors: string[] = [];
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });

    const consoleErrors: string[] = [];
    let allowUnauthorizedConsoleError = false;
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const text = msg.text();
        if (allowUnauthorizedConsoleError && text.includes('401')) {
          return;
        }
        consoleErrors.push(text);
      }
    });

    try {
      // -------------------------------------------------------------------
      // 1. System Healthcheck & Initial State (Milestones 1, 3, 14)
      // -------------------------------------------------------------------
      const healthResponsePromise = page.waitForResponse(
        (res) => res.url().includes('/api/health') && res.request().method() === 'GET',
      );
      await page.goto('/');
      const healthResponse = await healthResponsePromise;
      expect(healthResponse.status()).toBe(200);
      const healthPayload = (await healthResponse.json()) as {
        status?: string;
        database?: { status?: string };
      };
      expect(healthPayload.status).toBe('healthy');
      expect(healthPayload.database?.status).toBe('connected');

      await expect(page).toHaveTitle(/AI Knowledge Platform/i);
      await expect(page.getByRole('heading', { name: 'AI Knowledge Platform' })).toBeVisible();
      await expect(page.getByTestId('health-badge')).toContainText('Backend Online');
      await expect(page.getByTestId('signin-button')).toBeVisible();

      const chatInput = page.getByLabel('Chat input');
      await expect(chatInput).toBeVisible();
      await expect(chatInput).toBeEnabled();

      // -------------------------------------------------------------------
      // 2. User Authentication & Session Persistence (Milestone 13)
      // -------------------------------------------------------------------
      await page.getByTestId('signin-button').click();
      const authModal = page.getByTestId('auth-modal');
      await expect(authModal).toBeVisible();

      await page.getByTestId('auth-tab-register').click();
      await expect(page.getByTestId('auth-tab-register')).toHaveAttribute('aria-selected', 'true');

      await page.getByLabel(/^Email$/i).fill(TEST_USER_EMAIL);
      await page.getByLabel(/^Password$/i).fill(TEST_USER_PASSWORD);
      await page.getByTestId('auth-submit-button').click();

      await expect(authModal).toBeHidden();
      await expect(page.getByTestId('header-user-email')).toHaveText(TEST_USER_EMAIL);
      await expect(page.getByTestId('logout-button')).toBeVisible();

      const storedToken = await page.evaluate(() =>
        window.localStorage.getItem('ai_knowledge_platform_token'),
      );
      expect(storedToken).toBeTruthy();

      // Reload page to confirm JWT session persistence
      await page.reload();
      await expect(page.getByTestId('health-badge')).toContainText('Backend Online');
      await expect(page.getByTestId('header-user-email')).toHaveText(TEST_USER_EMAIL);
      await expect(page.getByTestId('logout-button')).toBeVisible();
      const persistedToken = await page.evaluate(() =>
        window.localStorage.getItem('ai_knowledge_platform_token'),
      );
      expect(persistedToken).toBe(storedToken);

      // -------------------------------------------------------------------
      // 3. Workspace Creation & Management (Milestones 4, 11, 13)
      // -------------------------------------------------------------------
      const workspaceSelector = page.getByLabel('Workspace selector');
      await expect(workspaceSelector).toBeVisible();

      await page.getByTestId('create-workspace-button').click();
      const createWsModal = page.getByTestId('create-workspace-modal');
      await expect(createWsModal).toBeVisible();

      await page.getByTestId('workspace-name-input').fill(WORKSPACE_NAME);
      await page
        .getByTestId('workspace-description-input')
        .fill('End-to-end automated Chromium validation workspace');
      await page.getByTestId('create-workspace-submit').click();

      await expect(createWsModal).toBeHidden();

      await workspaceSelector.selectOption({ label: `RAG: ${WORKSPACE_NAME}` });
      const selectedWorkspaceValue = await workspaceSelector.inputValue();
      expect(selectedWorkspaceValue).toBeTruthy();

      const manageDocsBtn = page.getByTestId('manage-documents-button');
      await expect(manageDocsBtn).toBeEnabled();
      await expect(page.getByTestId('header-document-count')).toHaveText('0');

      await page.screenshot({
        path: path.join(screenshotsDir, '01-authenticated-workspace.png'),
      });

      // -------------------------------------------------------------------
      // 4. Document Ingestion & Chunk Inspector (Milestones 5, 11)
      // -------------------------------------------------------------------
      await manageDocsBtn.click();
      const docModal = page.getByTestId('document-manager-modal');
      await expect(docModal).toBeVisible();

      const fileInput = page.getByTestId('document-file-input');
      await fileInput.setInputFiles(tempDocPath);

      const progressList = page.getByTestId('upload-progress-list');
      await expect(progressList).toBeVisible();
      await expect(progressList).toContainText(DOC_FILENAME);
      await expect(progressList).toContainText('Indexed');
      await expect(progressList.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '100');

      const docRow = docModal.locator('tbody tr', { hasText: DOC_FILENAME });
      await expect(docRow).toBeVisible();
      await expect(docRow).toContainText(/\d+(?:\.\d+)?\s*(?:B|KB|MB)/);

      const chunkCountCell = docRow.locator('td').nth(3);
      const chunkCountValue = Number((await chunkCountCell.innerText()).trim());
      expect(chunkCountValue).toBeGreaterThan(0);

      // Inspect Chunks
      await docRow.getByRole('button', { name: new RegExp(`Inspect chunks for ${DOC_FILENAME}`, 'i') }).click();
      const chunkViewer = page.getByTestId('chunk-viewer-modal');
      await expect(chunkViewer).toBeVisible();
      await expect(chunkViewer.getByTestId('chunk-total-badge')).toContainText(`${chunkCountValue} total`);

      const chunkCards = chunkViewer.getByTestId('chunk-card');
      await expect(chunkCards.first()).toBeVisible();
      expect(await chunkCards.count()).toBeGreaterThan(0);
      await expect(chunkCards.first()).toContainText(/\d+\s*chars/);
      await expect(chunkCards.first()).toContainText('Embedded');
      await expect(chunkViewer).toContainText(/Showing 1–\d+ of \d+/);

      await page.screenshot({
        path: path.join(screenshotsDir, '02-documents-and-chunks.png'),
      });

      await chunkViewer.getByLabel('Close chunk inspector').click();
      await expect(chunkViewer).toBeHidden();
      await docModal.getByLabel('Close document manager').click();
      await expect(docModal).toBeHidden();

      await expect(page.getByTestId('header-document-count')).toHaveText('1');

      // -------------------------------------------------------------------
      // 5. Hybrid Search Mode Selector (Milestone 10)
      // -------------------------------------------------------------------
      const hybridBtn = page.getByTestId('search-mode-hybrid');
      const semanticBtn = page.getByTestId('search-mode-semantic');
      const lexicalBtn = page.getByTestId('search-mode-lexical');

      await expect(hybridBtn).toHaveAttribute('aria-pressed', 'true');

      await semanticBtn.click();
      await expect(semanticBtn).toHaveAttribute('aria-pressed', 'true');
      expect(
        await page.evaluate(() => window.localStorage.getItem('ai_knowledge_platform_search_mode')),
      ).toBe('semantic');

      await lexicalBtn.click();
      await expect(lexicalBtn).toHaveAttribute('aria-pressed', 'true');
      expect(
        await page.evaluate(() => window.localStorage.getItem('ai_knowledge_platform_search_mode')),
      ).toBe('lexical');

      await hybridBtn.click();
      await expect(hybridBtn).toHaveAttribute('aria-pressed', 'true');
      expect(
        await page.evaluate(() => window.localStorage.getItem('ai_knowledge_platform_search_mode')),
      ).toBe('hybrid');

      // -------------------------------------------------------------------
      // 6. RAG Query, SSE Streaming & Citations (Milestones 7, 8, 10)
      // -------------------------------------------------------------------
      const ragStreamResponsePromise = page.waitForResponse(
        (res) => res.url().includes('/rag/stream') && res.request().method() === 'POST',
      );

      await chatInput.fill(FIRST_QUERY);
      await page.getByLabel('Send message').click();

      // Immediate user message rendering
      const userMessages = page.getByTestId('message-user');
      await expect(userMessages).toHaveCount(1);
      await expect(userMessages.first()).toContainText(FIRST_QUERY);

      const ragStreamResponse = await ragStreamResponsePromise;
      expect(ragStreamResponse.status()).toBe(200);
      expect(ragStreamResponse.headers()['content-type'] ?? '').toContain('text/event-stream');

      // Observe active streaming state, then wait for completion
      const assistantMessages = page.getByTestId('message-assistant');
      await expect(assistantMessages).toHaveCount(1);
      await expect(chatInput).toBeEnabled({ timeout: 30_000 });
      await expect(page.getByTestId('stop-generating-button')).toBeHidden();

      const firstAssistant = assistantMessages.first();
      await expect(firstAssistant.getByTestId('message-markdown-body')).toContainText('9443');

      const sourcesSection = firstAssistant.getByTestId('message-sources');
      await expect(sourcesSection).toBeVisible();
      const citationItems = sourcesSection.getByTestId('source-citation-item');
      expect(await citationItems.count()).toBeGreaterThan(0);

      const firstCitation = citationItems.first();
      await expect(firstCitation).toContainText(DOC_FILENAME);
      await expect(firstCitation.getByTestId('source-match-badge')).toHaveText(
        /^(Hybrid|Semantic|Lexical)$/,
      );
      await expect(firstCitation.getByTestId('source-relevance-score')).toHaveText(/^\d+\.\d%$/);

      await page.screenshot({
        path: path.join(screenshotsDir, '03-rag-stream-and-citations.png'),
      });

      // -------------------------------------------------------------------
      // 7. Telemetry & Performance Metrics Badge (Milestone 12)
      // -------------------------------------------------------------------
      const metricsBadge = firstAssistant.getByTestId('metrics-badge');
      await expect(metricsBadge).toBeVisible();
      await expect(metricsBadge.getByTestId('metrics-summary')).toHaveText(
        /⚡\s*\d+ms\s*·\s*TTFT\s*\d+ms\s*·\s*\d+\s*tokens/,
      );

      await metricsBadge.getByTestId('metrics-toggle').click();
      const metricsDetails = metricsBadge.getByTestId('metrics-details');
      await expect(metricsDetails).toBeVisible();

      await expect(metricsDetails).toContainText('Retrieval Pipeline');
      await expect(metricsDetails).toContainText('Generation Pipeline');
      await expect(metricsDetails).toContainText('Token Usage Breakdown');

      const ddValues = metricsDetails.locator('dd');
      expect(await ddValues.count()).toBe(9);
      const denseMs = extractMetricNumber(await ddValues.nth(0).innerText());
      const lexicalMs = extractMetricNumber(await ddValues.nth(1).innerText());
      const rerankMs = extractMetricNumber(await ddValues.nth(2).innerText());
      const totalRetrievalMs = extractMetricNumber(await ddValues.nth(3).innerText());
      const injectedChunks = extractMetricNumber(await ddValues.nth(4).innerText());
      const ttftMs = extractMetricNumber(await ddValues.nth(5).innerText());
      const llmStreamingMs = extractMetricNumber(await ddValues.nth(6).innerText());
      const totalDurationMs = extractMetricNumber(await ddValues.nth(7).innerText());
      const speedTps = extractMetricNumber(await ddValues.nth(8).innerText());

      expect(denseMs).toBeGreaterThanOrEqual(0);
      expect(lexicalMs).toBeGreaterThanOrEqual(0);
      expect(rerankMs).toBeGreaterThanOrEqual(0);
      expect(totalRetrievalMs).toBeGreaterThan(0);
      expect(injectedChunks).toBeGreaterThan(0);
      expect(ttftMs).toBeGreaterThan(0);
      expect(llmStreamingMs).toBeGreaterThan(0);
      expect(totalDurationMs).toBeGreaterThan(0);
      expect(speedTps).toBeGreaterThan(0);

      const tokenSpans = metricsDetails.locator('span.font-mono');
      const promptTokens = extractMetricNumber(await tokenSpans.nth(0).innerText());
      const completionTokens = extractMetricNumber(await tokenSpans.nth(1).innerText());
      const totalTokens = extractMetricNumber(await tokenSpans.nth(2).innerText());

      expect(promptTokens).toBeGreaterThan(0);
      expect(completionTokens).toBeGreaterThan(0);
      expect(totalTokens).toBe(promptTokens + completionTokens);

      await page.screenshot({
        path: path.join(screenshotsDir, '04-expanded-metrics-badge.png'),
      });

      // -------------------------------------------------------------------
      // 8. Multi-Turn Conversational Memory (Milestone 9)
      // -------------------------------------------------------------------
      await chatInput.fill(FOLLOWUP_QUERY);
      await chatInput.press('Enter');

      await expect(userMessages).toHaveCount(2);
      await expect(userMessages.nth(1)).toHaveText(new RegExp(FOLLOWUP_QUERY));
      await expect(assistantMessages).toHaveCount(2);
      await expect(chatInput).toBeEnabled({ timeout: 30_000 });

      const secondAssistantBody = assistantMessages.nth(1).getByTestId('message-markdown-body');
      await expect(secondAssistantBody.locator('li').first()).toBeVisible();
      await expect(secondAssistantBody).toContainText(/9443|Quantum-Mesh|Helios/i);

      const sidebar = page.getByTestId('conversation-sidebar');
      await expect(sidebar).toContainText('Recent Conversations');
      await expect(
        sidebar.locator('[data-testid^="conversation-item-"]', { hasText: FIRST_QUERY }),
      ).toBeVisible();

      // -------------------------------------------------------------------
      // 9. Citation Resilience on Document Deletion (Pre-M12 Hardening)
      // -------------------------------------------------------------------
      await manageDocsBtn.click();
      await expect(docModal).toBeVisible();

      const docRowToDelete = docModal.locator('tbody tr', { hasText: DOC_FILENAME });
      await docRowToDelete
        .getByRole('button', { name: new RegExp(`Delete ${DOC_FILENAME}`, 'i') })
        .click();
      await docRowToDelete
        .getByRole('button', { name: new RegExp(`Confirm delete ${DOC_FILENAME}`, 'i') })
        .click();

      await expect(docModal.getByTestId('documents-empty-state')).toBeVisible();
      await docModal.getByLabel('Close document manager').click();
      await expect(docModal).toBeHidden();

      await firstCitation.getByTestId('inspect-citation-button').click();
      await expect(firstCitation.getByTestId('citation-removed-notice')).toHaveText(
        'Source document has been removed from workspace',
      );
      await expect(page.getByTestId('chunk-viewer-modal')).toBeHidden();

      // -------------------------------------------------------------------
      // 10. Session Teardown & Logout (Milestone 13)
      // -------------------------------------------------------------------
      await page.getByTestId('logout-button').click();

      const tokenAfterLogout = await page.evaluate(() =>
        window.localStorage.getItem('ai_knowledge_platform_token'),
      );
      expect(tokenAfterLogout).toBeNull();

      await expect(page.getByTestId('signin-button')).toBeVisible();
      await expect(page.getByTestId('empty-state')).toBeVisible();
      await expect(page.getByTestId('message-user')).toHaveCount(0);
      await expect(page.getByTestId('message-assistant')).toHaveCount(0);
      await expect(sidebar.getByTestId('conversations-empty-state')).toBeVisible();

      await page.screenshot({
        path: path.join(screenshotsDir, '05-logged-out-state.png'),
      });

      // Verify protected actions prompt the user to sign in
      await page.getByTestId('create-workspace-button').click();
      await expect(authModal).toBeVisible();
      await authModal.getByLabel('Close authentication modal').click();
      await expect(authModal).toBeHidden();

      allowUnauthorizedConsoleError = true;
      await chatInput.fill('Unauthenticated protected check');
      await chatInput.press('Enter');
      await expect(authModal).toBeVisible();
      await expect(page.getByTestId('session-expired-banner')).toContainText(
        /sign in/i,
      );

      expect(pageErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
    } finally {
      fs.rmSync(tempDir, { recursive: true, force: true });
    }
  });
});
