# Full-Stack Repository & "OP" RAG Architecture Audit Report

**Branch:** `audit/rag-op-upgrade` (from snapshot `def5215`)  
**Audit Scope:** Full read-only forensic review of `backend/`, `frontend/`, `backend/alembic/`, Docker/Nginx/Compose deployment files, configuration, and automated test suites.  
**Status:** Phase 0 Audit Complete — Zero source files modified.

---

## Section 1: Baseline Health Snapshot

All existing verification commands were executed unmodified on Windows PowerShell prior to producing this report.

| Suite | Command | Result | Exact Metrics & Timings | Warnings / Notes |
|---|---|---|---|---|
| **Backend Tests** | `.\backend\.venv\Scripts\python.exe -m pytest backend/tests` | **PASS** (exit `0`) | **253 passed**, 0 failed, 0 skipped across 24 test modules in **35.43s** | 1 warning: `backend\.venv\Lib\site-packages\starlette\testclient.py:53: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.` |
| **Frontend Linter** | `Set-Location frontend; npx oxlint` | **PASS** (exit `0`) | **0 warnings, 0 errors** across **48 files** with **116 rules** (8 threads) in **345ms** | Clean |
| **Frontend Tests** | `Set-Location frontend; npx vitest run` | **PASS** (exit `0`) | **15 test files passed, 87 tests passed** in **261.35s** | `jsdom` environment created 15 times (`158.71s`, 63% of total duration) due to `fileParallelism: false` in `frontend/vite.config.ts:25` |
| **Frontend TypeCheck** | `Set-Location frontend; npx tsc -b` | **PASS** (exit `0`) | **0 errors, 0 warnings** in **4.36s** | Clean TypeScript build (`tsconfig.app.json` + `tsconfig.node.json`) |

### Baseline Observations
- All 253 backend tests and 87 frontend tests pass completely offline using in-memory SQLite (`StaticPool`), mocked `EmbeddingService` / `ChatService` / `OpenAIClient`, and mocked `fetch` streams.
- End-to-end Playwright browser tests (`frontend/e2e/e2e-full-platform.spec.ts`) were inspected statically (not executed in Phase 0). Note strict contract coupling in `frontend/e2e/e2e-full-platform.spec.ts:284-295` (asserts exactly 9 `<dd>` elements inside `MetricsBadge`) and `backend/tests/test_rag_telemetry.py:34-48, 260` (asserts exact key equality `set(metrics_payload.keys()) == EXPECTED_METRIC_KEYS`).

---

## Section 2: What Is Working Well & Must Be Preserved

The current codebase demonstrates strong foundational engineering across API contracts, async lifecycle safety, and security baselines. The following components and invariants must be preserved during Phases 1–5:

1. **Clean Lifespan & Dependency Wiring (`backend/app/main.py:63-116`):**
   - Singletons (`OpenAIClient`, `ChatService`, `EmbeddingService`, `DocumentService`, `VectorSearchService`, `HybridSearchService`, `RAGService`) are cleanly instantiated in `lifespan` and torn down on shutdown (`await client.close()`, `await embedding_service.close()`, `await dispose_engine()`).
2. **Typed Settings & Offline Mock Mode (`backend/app/config.py:22-234`, `backend/app/llm_client.py:60-158`, `backend/app/services/embedding_service.py:33-68`):**
   - `pydantic-settings` configuration with `is_mock_api_key` (`"mock"` / `"mock-*"`) provides zero-cost local execution for tests and E2E validation without altering production code paths.
3. **Hardened Auth Primitives (`backend/app/core/security.py:50-230`, `backend/app/services/auth_service.py:18-103`):**
   - Salted `scrypt` (with `PBKDF2-HMAC-SHA256` fallback), `hmac.compare_digest` constant-time checks, timing-padded `_DUMMY_HASH` verification on unknown emails (`auth_service.py:72`), and strict HS256 JWT decoding rejecting `alg=none`, missing `exp`, expired tokens, and invalid `nbf` (`core/security.py:185-229`).
   - `get_current_user` (`dependencies.py:30-59`) loads the live `User` row from PostgreSQL/SQLite so disabled accounts (`is_active=False`) are immediately rejected with HTTP `403`.
4. **Dialect-Aware Vector Schema (`backend/app/models/document_chunk.py:20-56`, `backend/alembic/versions/0003_add_vector_embeddings.py:22-40`):**
   - `VectorType(1536)` seamlessly uses `pgvector.sqlalchemy.Vector(1536)` + HNSW cosine index on PostgreSQL and falls back to `JSON` + NumPy cosine similarity on SQLite.
5. **Deterministic SSE Disconnect & Transaction Isolation (`backend/app/routers/rag.py:34-51`, `backend/app/services/rag_service.py:500-524, 676-727, 728-882`):**
   - `_SafeStreamingResponse`, `anyio.CancelScope(shield=True)` in `finally` blocks, and isolated `session_factory()` persistence after streaming prevent dangling DB transactions and Python `RuntimeWarning`s under abrupt byte-0 or mid-stream ASGI disconnects (verified in `test_rag_stream_memory.py:444-725`).
6. **Token-Budgeted Sliding-Window Conversation Memory & Cascade Integrity (`backend/app/services/rag_service.py:143-187, 235-258`, `backend/app/models/conversation.py:44-49`):**
   - Oldest historical messages are pruned within `chat_memory_max_tokens`, consecutive `user` turns are coalesced so providers never receive adjacent `user` roles, and `Conversation.workspace_id` uses `ondelete="SET NULL"` so historical chat threads and cached citations survive workspace/document deletion (`test_conversations_api.py:151-221`).
7. **Frontend XSS Hardening, Cancellation & Resilience (`frontend/src/components/MessageItem.tsx:35-113, 280-335`, `frontend/src/hooks/useChat.ts:74-87, 342-473`, `frontend/src/hooks/useDocuments.ts:89-107`):**
   - `ReactMarkdown` enforces `allowedElements` and `sanitizeMarkdownUrl` (blocking `javascript:`, `data:`, protocol-relative `//`, and control characters).
   - `useChat` and `useDocuments` use `AbortController` + monotonic sequence refs (`conversationLoadSeqRef`, `listSeqRef`, `chunkSeqRef`) to prevent late async resolutions from clobbering newer state.
   - `MetricsBadge.tsx:24-52` sanitizes `NaN`, `Infinity`, and negative numbers.
8. **Active `/health` Diagnostics (`backend/app/routers/health.py:56-166`):**
   - 3-second bounded DB check inspecting `pgvector` version on PostgreSQL and stripping URLs/passwords from 503 error messages.

---

## Section 3: Prioritized Findings — Bugs, Security Gaps, Performance & Latent Risks

### Critical Severity

#### `CRIT-01`: Insecure Hardcoded Default `jwt_secret_key` Permitted in Production
- **Exact Location:** `backend/app/config.py:154-158` (`Settings.jwt_secret_key`), `docker-compose.yml:28`, `backend/app/main.py:64-103` (`lifespan`)
- **Technical Root Cause:** `Settings.jwt_secret_key` defaults to `"dev-insecure-secret-key-change-in-prod-0987654321"`, and `docker-compose.yml:28` falls back to `"prod-insecure-secret-replace-in-env-file"` even while setting `ENVIRONMENT=production`. Neither `Settings` nor `lifespan` validates against known insecure defaults when `environment == "production"`.
- **Concrete Production Failure Scenario:** If a production deployment omits `JWT_SECRET_KEY`, the API boots cleanly with a publicly known HMAC signing key. Any attacker reading the repository can forge valid HS256 JWTs for arbitrary user UUIDs—including `role="admin"`—bypassing authentication across all tenants.
- **Exact Fix Specification:** Add a `@model_validator(mode="after")` on `Settings` (or startup check in `lifespan`) that rejects known placeholder secret values and requires `len(jwt_secret_key) >= 32` whenever `environment.strip().lower() == "production"`. Update `docker-compose.yml` to fail or warn clearly rather than silently substituting a weak secret in production mode.

#### `CRIT-02`: `owner_id IS NULL` Legacy Access Bypass Exposes Unowned Workspaces & Conversations to Any Authenticated User
- **Exact Location:** `backend/app/dependencies.py:74-80` (`is_workspace_accessible`), `backend/app/dependencies.py:116-123` (`get_authorized_conversation`), `backend/app/routers/workspaces.py:70-76` (`list_workspaces`), `backend/app/services/conversation_service.py:98-110` (`list_conversations`), `backend/app/services/rag_service.py:441, 493-498` (`prepare_rag_stream_with_telemetry`)
- **Technical Root Cause:** Both workspace and conversation authorization helpers return `True` whenever `owner_id is None`. Furthermore, `RAGService.prepare_rag_stream_with_telemetry` defaults `owner_id: uuid.UUID | None = None`, and `conversation_service.create_conversation` allows `owner_id=None`.
- **Concrete Production Failure Scenario:** Any legacy, seeded, or internally created workspace or conversation with `owner_id=None` is listed, readable, queryable, **updatable**, and **deletable** (`DELETE /workspaces/{id}`, `DELETE /conversations/{id}`) by every registered user on the platform, allowing full cross-user data exfiltration and destructive tampering.
- **Exact Fix Specification:** Introduce `allow_legacy_unowned_access: bool = False` in `Settings` (strictly `False` in production), restrict non-admin mutation/deletion (`PATCH`/`DELETE`/`POST upload`) of unowned resources even when legacy read compatibility is enabled, and require non-null `owner_id` on user-initiated creation paths. Update `backend/tests/test_tenant_isolation.py:275-299` to opt in explicitly if keeping legacy read behavior for migration testing.

#### `CRIT-03`: Uncalibrated RRF / Lexical Normalization Forces Irrelevant Chunks at Inflated `70%–100%` Scores Into Prompts
- **Exact Location:** `backend/app/services/rerank_service.py:87-95` (`RerankService.fuse_rankings`), `backend/app/services/hybrid_search_service.py:243-260, 285, 318-331` (`HybridSearchService.search_with_metrics`), `backend/app/services/rag_service.py:205-233, 400-407`
- **Technical Root Cause:** `RerankService.fuse_rankings` computes `normalized_score = min(1.0, combined_score / max_possible_rrf)` solely from ordinal rank (`1 / (k + rank)`), ignoring actual semantic cosine similarity and BM25 term coverage. `HybridSearchService` then overwrites `similarity_score = normalized` (`line 330`). Similarly, `lexical` mode divides by `max_bm25` (`line 244`), forcing rank-1 lexical hits to `1.0`. Even when `score_threshold` is set, rank-1 off-topic noise receives `0.7`–`1.0`.
- **Concrete Production Failure Scenario:** Asking an unanswerable or off-topic question (*"What is the capital of France?"* in an engineering workspace) forces `top_k=8` completely unrelated chunks into `build_grounded_prompt` with displayed relevance scores of `85%–100%` and `context_found=True`, inflating token cost and causing the LLM to confuse or speculate around irrelevant text rather than triggering the empty-context refusal prompt.
- **Exact Fix Specification:** Preserve raw `dense_score` and `lexical_score` separately from RRF/rerank scores; introduce calibrated relevance floor gates (`rag_min_dense_similarity` / `rag_min_rerank_score`) inside retrieval/reranking so low-signal noise is filtered out before prompt assembly, returning `context_found=False` and `sources=[]` when no genuine evidence exists.

#### `CRIT-04`: Synchronous CPU-Heavy Operations (PDF Parsing, Chunking, BM25, NumPy, `scrypt`) Block the `asyncio` Event Loop
- **Exact Location:** `backend/app/services/document_service.py:61-62, 93-105, 177, 261` (`_extract_and_chunk`, `ingest_document`, `ingest_documents`), `backend/app/services/hybrid_search_service.py:230, 297` (`search_with_metrics`), `backend/app/services/vector_search_service.py:176-196`, `backend/app/services/auth_service.py:45, 72, 79`, `backend/app/core/security.py:59, 100`
- **Technical Root Cause:** Multi-page `pypdf.PdfReader` decoding, regex text normalization, recursive chunking, full-workspace BM25 tokenization/scoring, SQLite NumPy cosine loops, and `hashlib.scrypt(n=16384, r=8, p=1)` execute directly on the main `asyncio` event loop inside `async def` functions.
- **Concrete Production Failure Scenario:** Uploading a 15–20 MB technical book or executing concurrent logins/BM25 searches stalls the entire Uvicorn worker event loop for seconds, freezing active SSE streams for all other users and causing `/health` checks (3s timeout) to fail with HTTP `503`.
- **Exact Fix Specification:** Offload `self._extract_and_chunk`, `self.lexical_search_service.rank_chunks`, SQLite NumPy similarity calculation, `hash_password`, and `verify_password` via `await asyncio.to_thread(...)`.

#### `CRIT-05`: `pgvector` HNSW Tenant Post-Filtering Drops Valid Results on Selective Workspaces
- **Exact Location:** `backend/app/services/vector_search_service.py:105-124` (`VectorSearchService.search_similar_chunks`), `backend/alembic/versions/0003_add_vector_embeddings.py:32-35`, `backend/app/models/document_chunk.py:58-105`
- **Technical Root Cause:** `ix_document_chunks_embedding_hnsw` is a single global HNSW index across all tenants, while `VectorSearchService` joins `Document` and filters `WHERE Document.workspace_id == workspace_id` with `LIMIT top_k`. In `pgvector` (< 0.8 or without `hnsw.iterative_scan`), PostgreSQL evaluates the HNSW index first for the global `ef_search` (default 40) nearest neighbors and applies the `WHERE` filter afterward.
- **Concrete Production Failure Scenario:** In a multi-tenant PostgreSQL database where Workspace A holds 5 chunks and Workspaces B–Z hold 50,000 chunks, HNSW can fill all 40 `ef_search` candidates with chunks from Workspaces B–Z, post-filter them out on `workspace_id`, and return **0 results** to Workspace A despite exact relevant documents existing.
- **Exact Fix Specification:** Use `SET LOCAL hnsw.iterative_scan = relaxed_order` (when pgvector >= 0.8), dynamically adapt `hnsw.ef_search` or switch to exact workspace-scoped scan for small workspaces (e.g., `<= 2,000` indexed chunks via an indexed `workspace_id` / partial scan), and consider denormalizing `workspace_id` onto `document_chunks` in a future migration if tenant counts scale high.

---

### High Severity

#### `HIGH-01`: Zero Query Intelligence — Composite Queries, Coreference Follow-Ups & Metadata Intents Fail Retrieval
- **Exact Location:** `backend/app/services/rag_service.py:400-407, 484-491` (`prepare_rag_context_with_telemetry`, `prepare_rag_stream_with_telemetry`)
- **Technical Root Cause:** `request.question` is forwarded verbatim to `_retrieve_chunks_with_metrics`. Conversation `history` (`line 477`) is never used to resolve pronouns/coreferences prior to retrieval, composite questions are embedded as a single diluted vector, and metadata/structural queries (*"Who is the author?"*, *"What is the prologue about?"*) have no routing rule guaranteeing `Chunk #0` inclusion.
- **Concrete Production Failure Scenario:** Multi-turn questions (*"And what objection does he raise against that?"*) retrieve unrelated chunks containing `"objection"`, and multi-part questions (*"Who is the author, what is the prologue about, and how does Chapter 3 relate to X?"*) miss `Chunk #0` and/or Prologue/Chapter 3 sections.
- **Exact Fix Specification:** Implement `QueryPlannerService` (`backend/app/services/query_planner_service.py`) to classify query intent, resolve conversational coreferences from recent history, decompose composite queries into 2–4 targeted sub-queries, and trigger guaranteed `Chunk #0` injection for metadata/structure/overview queries.

#### `HIGH-02`: Missing Second-Stage Reranking, Neighbor Window Expansion & Context Token Budget Guard
- **Exact Location:** `backend/app/services/rerank_service.py:10-117`, `backend/app/services/rag_service.py:189-233` (`build_grounded_prompt`)
- **Technical Root Cause:** Retrieval stops after rank-based RRF without semantic/lexical reranking; adjacent chunks (`chunk_index - 1`, `chunk_index + 1`) are never fetched to heal split arguments across fixed 500-char boundaries; and `build_grounded_prompt` concatenates `retrieved_chunks` without any `max_context_tokens` ceiling. Also `section_heading` and `page_number` are omitted from the LLM prompt's `[Source X]` header (`rag_service.py:218`).
- **Concrete Production Failure Scenario:** Multi-paragraph explanations split across chunks produce incomplete answers, and `top_k=20` with long/expanded chunks can overflow provider context limits (`BadRequestError` -> HTTP 422/502).
- **Exact Fix Specification:** Add second-stage multi-signal reranking (`RerankService.rerank`), batched same-document/same-section neighbor expansion (`chunk_index ± 1`) with span deduplication, section/page headers in `[Source X]` prompt blocks, and a hard `rag_max_context_tokens` budget manager.

#### `HIGH-03`: Full-Workspace Chunk Text Scan & 4x Redundant Full-History `selectinload` Queries per RAG Turn
- **Exact Location:** `backend/app/services/hybrid_search_service.py:86-102, 223-226` (`_fetch_workspace_chunks`), `backend/app/services/conversation_service.py:65-82, 146-215` (`get_conversation`, `auto_title_conversation`, `get_recent_history`), `backend/app/routers/rag.py:116`, `backend/app/services/rag_service.py:462, 477, 697`, `backend/app/services/document_service.py:371-379` (`list_documents_with_stats`)
- **Technical Root Cause:**
  1. Hybrid/lexical search loads **every chunk's full `content` and `metadata_json`** across the workspace into Python memory on every query.
  2. `get_conversation` always runs `.options(selectinload(Conversation.messages))` (`conversation_service.py:72`) and is invoked up to **4 times** in a single RAG stream turn (`rag.py:116` -> `rag_service.py:462` -> `get_recent_history:203` -> `auto_title_conversation:152`).
  3. `DocumentService.list_documents_with_stats` aggregates `DocumentChunk` across the **entire `document_chunks` table** (`GROUP BY document_id` without workspace filtering) before joining to `Document`.
- **Concrete Production Failure Scenario:** Large multi-book workspaces and long conversations cause massive redundant database serialization, memory spikes, and linear `O(N)` latency growth per turn.
- **Exact Fix Specification:** Add PostgreSQL `tsvector` + GIN lexical pre-filtering (retaining in-memory BM25 scoring over candidate pools / SQLite fallback); split `get_conversation` into a lightweight `get_conversation_record` (no `selectinload`) for auth/history/auto-title checks; and scope `list_documents_with_stats` chunk aggregation strictly to `Document.workspace_id == workspace_id`.

#### `HIGH-04`: `Chunk #0` & Metadata Extraction Fragility (No TOC/Outline, Author Regex False Positives, Double PDF Parse, Connection Leak)
- **Exact Location:** `backend/app/services/metadata_extractor_service.py:18, 22-38, 95-109, 130-147, 161-177, 192-193`, `backend/app/services/document_service.py:93-107, 134-153`
- **Technical Root Cause:**
  1. `DocumentMetadata` / `_EXTRACTION_PROMPT` omits any `table_of_contents` / `sections_outline` field (`detect_section_heading` is imported unused at `line 18`).
  2. `_extract_authors_from_text` (`lines 99, 106`) executes `re.search(r"(?:...|por|by|...)[:\s]+(.+)", stripped, re.IGNORECASE)` **without `\b` word boundaries**, so common Spanish/English substrings (`"corporativo"` containing `por`, `"nearby"` containing `by`) falsely extract whole sentences as the author! It also stops at line 15.
  3. `extract_fallback` (`line 192-193`) unconditionally prefers PDF `native_metadata` even when set to generic placeholders (`"Untitled"`, `"Microsoft Word"`, `"Admin"`).
  4. `DocumentService._extract_and_chunk` parses the entire PDF a **second time** (`document_service.py:97`) just for `reader.metadata`, without `decrypt("")`.
  5. `MetadataExtractorService._get_llm_client()` creates an `OpenAIClient` (`line 173`) that is never closed on shutdown.
  6. `build_ficha_text` emits only Spanish labels (`"Autor:"`, `"Título:"`), degrading lexical recall for English questions over Spanish documents.
- **Concrete Production Failure Scenario:** Asking *"What chapters are in this book?"* or *"Who is the author?"* in English fails to find TOC/author facts in `Chunk #0`, or deterministic fallback returns `"Informe corporativo anual"` as the author.
- **Exact Fix Specification:** Extract PDF outline (`reader.outline`) + detected section headings into a compact structural TOC inside `Chunk #0` with bilingual field labels; add `\b` / start-of-line anchors to author regexes and scan up to 40 front-matter lines; reject generic native metadata placeholders; return `native_metadata` from `TextExtractor` in a single PDF pass; and share/close `OpenAIClient`.

#### `HIGH-05`: `TextExtractor` & `TextChunker` Bugs (Repeated Headers/Footers, Stale Headings on `.md`/`.txt` & Unnumbered Sections, Cover+TOC Merging, Chunk Size Overflow, Roman/Year Deletion)
- **Exact Location:** `backend/app/services/text_extractor.py:27-47, 106-158, 169, 183-188, 217-232`, `backend/app/services/text_chunker.py:30-48, 65-70, 122-205, 260-290`
- **Technical Root Cause:**
  1. Repeated running headers/footers across PDF pages are never detected or stripped, polluting every chunk's text, embeddings, and BM25 frequencies.
  2. `_PAGE_NUMBER_LINE_PATTERN` (`text_extractor.py:44-47`) runs even when `is_pdf=False` (`line 132`) and matches standalone years (`"2024"`), list numerals (`"1."`), and Roman section markers (`"I"`, `"II"`, `"IV"`), silently deleting valid headings/years.
  3. Hyphenation de-wrapping (`line 169`) excludes `üÜ` and uppercase wraps (`"TRANSFOR-\nMACIÓN"`), `_CONTROL_CHARS_PATTERN` ignores `\u00ad` soft hyphens, and `_decode_text` (`lines 183-188`) omits `cp1252`/`latin-1` before `errors="replace"`.
  4. `chunk_sections` (`text_chunker.py:122-133`) runs `detect_section_heading(section.content[:500])` **once per `ExtractedSection`**. Because `.txt` and `.md` produce a single `ExtractedSection` for the entire file, **every chunk in a `.md`/`.txt` file inherits the first heading of the file**, while unnumbered PDF sections (`"Bibliografía"`, `"Acerca del Autor"`, `"Referencias"`) inherit stale headings from the preceding chapter.
  5. `_consolidate_chunks` (`lines 171-185`) merges short cover pages (Page 1) into TOC pages (Page 2) (even tested in `test_text_chunker.py:77-103`) and overwrites newer `section_heading` metadata with `consolidated[i].metadata` (`line 176`).
  6. `_merge_splits` (`lines 275-280`) appends `piece` after overlap backtracking without re-checking `total + piece_len > self.chunk_size`, allowing oversized chunks up to `chunk_size + chunk_overlap`.
- **Concrete Production Failure Scenario:** Multi-chapter PDFs/Markdown books suffer corrupted section labels, deleted years/Roman headings, garbled CP1252 Spanish text, cover+TOC dilution, and running headers embedded into every chunk.
- **Exact Fix Specification:** Implement cross-page header/footer frequency stripping in PDF extraction; restrict page-number line filtering to `is_pdf=True` with edge-of-page / non-year guards; add `cp1252` decode fallback and `\u00ad` / `üÜ` / uppercase hyphenation joining; track headings per paragraph/chunk across `.md`/`.txt`/`.pdf`; block `_consolidate_chunks` from merging across distinct `section_heading`s or Page-1 front-matter; and strictly bound `chunk_size` in `_merge_splits`.

#### `HIGH-06`: `LexicalSearchService` Lacks Spanish Diacritic Folding & Spanish Stopwords
- **Exact Location:** `backend/app/services/lexical_search_service.py:12-144, 168-177` (`DEFAULT_STOPWORDS`, `LexicalSearchService.tokenize`)
- **Technical Root Cause:** `tokenize()` calls `text.lower()` without NFKD accent stripping (`"López"` != `"Lopez"`, `"Fábrica"` != `"Fabrica"`), and `DEFAULT_STOPWORDS` contains only ~130 English stopwords with zero Spanish stopwords (`"el"`, `"la"`, `"de"`, `"que"`, `"en"`, `"quién"`, `"es"`, etc.).
- **Concrete Production Failure Scenario:** Unaccented user queries fail to match accented Spanish names/terms via BM25, while high-frequency Spanish stopwords pollute IDF and BM25 length normalization.
- **Exact Fix Specification:** Normalize tokens via `unicodedata.normalize("NFKD", ...)` stripping combining diacritics (`Mn`) in `LexicalSearchService.tokenize()` (and in mock embedding generation), and expand `DEFAULT_STOPWORDS` with standard Spanish stopwords.

#### `HIGH-07`: Unverified `[Source X]` Citations Permit Out-of-Range Citation Hallucination
- **Exact Location:** `backend/app/services/rag_service.py:667-674, 750-803` (`answer_question`, `stream_rag_events`)
- **Technical Root Cause:** Neither `answer_question` nor `stream_rag_events` parses or validates `[Source X]` markers generated by the LLM against `1..len(sources)`.
- **Concrete Production Failure Scenario:** If the LLM outputs `[Source 9]` when only 4 sources were provided—or `[Source 0]`—the broken reference is streamed to the user and persisted verbatim to PostgreSQL.
- **Exact Fix Specification:** Add a citation validator/sanitizer (`validate_citations`) that extracts `[Source N]` markers, strips/normalizes out-of-range references (`< 1` or `> len(sources)`), records `invalid_citations_stripped` telemetry, and uses a tiny bracket lookahead buffer during SSE streaming so invalid markers are sanitized before hitting the client or DB.

#### `HIGH-08`: No Document Deduplication (`content_hash`), Re-Indexing, or Safe Filename/PDF Header Validation
- **Exact Location:** `backend/app/models/document.py:19-69`, `backend/app/services/document_service.py:162-332`, `backend/app/routers/documents.py:93-132`
- **Technical Root Cause:** Uploading the same file twice in the same workspace creates duplicate `Document` and `DocumentChunk` rows; single-file embedding failure commits a `"failed"` row (`document_service.py:218`) while multi-file upload rolls back (`line 295`); and `_read_validated_upload` does not normalize `Path(upload.filename).name`, validate length `<= 255`, or inspect `%PDF-` magic bytes.
- **Concrete Production Failure Scenario:** Re-uploading an updated or identical PDF duplicates every chunk in retrieval (`[Source 1]` and `[Source 2]` citing identical text), and filenames >255 chars cause PostgreSQL `StringDataRightTruncationError` HTTP `500` crashes.
- **Exact Fix Specification:** Add `content_hash` (`String(64)`, indexed per `workspace_id`) via Alembic migration `0007`, enforce duplicate detection/replacement policy (see Section 7), sanitize `Path(filename).name` + `<= 255` char validation (`422`), validate `%PDF-` magic bytes, and unify failed-ingestion semantics.

#### `HIGH-09`: `EmbeddingService.generate_embeddings` Sends Unbounded Single Batches & Ignores Count Mismatch
- **Exact Location:** `backend/app/services/embedding_service.py:82-161`, `backend/app/services/document_service.py:232`
- **Technical Root Cause:** `generate_embeddings(texts)` passes the full `texts` list in one API call without sub-batching and without validating `len(embeddings) == len(texts)` (silent `None` fallback at `document_service.py:232`).
- **Concrete Production Failure Scenario:** Uploading a 300-page PDF (600+ chunks) breaches provider per-request limits (e.g. 100–250 inputs / token ceiling) or 30s HTTP timeout, failing ingestion or leaving unembedded `NULL` chunks.
- **Exact Fix Specification:** Chunk `texts` into configurable sub-batches (`embedding_batch_size: int = 64`) with jittered retry/backoff on `429`/`503` and strict length verification (`len(embeddings) == len(texts)`).

#### `HIGH-10`: SSE Retry Duplicates Persisted User Turn & Post-Stream Persistence Failure Emits Misleading `error` Frame
- **Exact Location:** `backend/app/services/rag_service.py:493-508, 791-822`, `frontend/src/hooks/useChat.ts:418-430`, `frontend/src/api/client.ts:450-482`
- **Technical Root Cause:**
  1. `prepare_rag_stream_with_telemetry` commits the `user` `ChatMessage` before streaming (`rag_service.py:508`). When the stream fails on `429`/`503` and the user clicks Retry (`useChat.ts:501-530`), a second identical `user` message is saved in DB.
  2. If `_persist_stream_completion` (`line 793`) fails after all tokens have already streamed, `except Exception` emits `event: error` instead of `metrics` + `done`, causing the UI to display an error banner and mark a complete answer as failed.
  3. On the frontend, `streamRAGResponse` (`client.ts:450-469`) ignores streams that terminate cleanly at the TCP layer without an explicit `event: done` frame (e.g. proxy timeout or worker crash).
- **Concrete Production Failure Scenario:** Retrying after transient rate limits pollutes conversation history with duplicate user turns; transient post-stream DB locks discard delivered UI state; proxy disconnects silently show truncated answers as complete.
- **Exact Fix Specification:** Avoid persisting duplicate consecutive identical user retry messages (or reuse/reconcile pending turn), wrap `_persist_stream_completion` cleanly so non-fatal persistence errors log/emit a warning without aborting `metrics` + `done`, and have `streamRAGResponse` flag streams ending without `done` as interrupted.

#### `HIGH-11`: `ChunkViewerModal` & `inspectCitation` Always Fetch Page 0, Ignoring Cited `chunk_index` and Omitting Metadata
- **Exact Location:** `frontend/src/hooks/useDocuments.ts:463-519` (`inspectCitation`), `frontend/src/App.tsx:194`, `frontend/src/components/MessageItem.tsx:201-206`, `backend/app/schemas/document.py:108-129` (`DocumentChunkItemRead`), `backend/app/services/document_service.py:523-533`
- **Technical Root Cause:** `DocumentChunkItemRead` omits `metadata_json`, and both `inspectCitation` and inline citation preview hardcode `offset=0, limit=50`.
- **Concrete Production Failure Scenario:** Inspecting a citation from `Chunk #142` of a book opens `ChunkViewerModal` at Chunks #0–#49 with no section headings, no `Chunk #0` Ficha badge, and no highlighting of the cited chunk.
- **Exact Fix Specification:** Add optional `metadata_json: dict[str, Any] | None = None` to `DocumentChunkItemRead`, compute `offset = Math.floor(source.chunk_index / 50) * 50` when inspecting a citation, highlight `targetChunkIndex`, and surface `section_heading` / `page_number` / `Chunk #0` badges.

#### `HIGH-12`: Missing Composite Database Indexes & Unconfigured SQLAlchemy Async Pool
- **Exact Location:** `backend/app/models/document_chunk.py:61-105`, `backend/app/models/document.py:22-59`, `backend/app/models/conversation.py:31-132`, `backend/app/db/session.py:26-42`, `backend/alembic/versions/0001..0006`
- **Technical Root Cause:** Missing composite indexes `(document_id, chunk_index)`, `(workspace_id, status)`, `(conversation_id, created_at)`, and `(workspace_id, updated_at)`; `create_async_engine` omits `pool_pre_ping=True` and `pool_recycle`.
- **Concrete Production Failure Scenario:** Idle Postgres connections drop and fail requests; chunk pagination, neighbor lookup, and conversation history ordering incur avoidable scans as data scales.
- **Exact Fix Specification:** Add Alembic migration `0007` with composite indexes (+ Postgres `tsvector` GIN index) and configure `pool_pre_ping=True`, `pool_recycle=1800` for non-SQLite engines in `db/session.py`.

---

### Medium Severity

#### `MED-01`: `executeCompletion` (Direct Chat) Lacks `AbortController` and Stale-State Cancellation
- **Exact Location:** `frontend/src/hooks/useChat.ts:291-340`, `frontend/src/api/client.ts:234-244`
- **Technical Root Cause:** Unlike `executeRAGStream`, `executeCompletion` uses no `AbortSignal` and performs no workspace/conversation/logout staleness check before calling `setMessages([...history, assistantMessage])`.
- **Concrete Production Failure Scenario:** Sending a Direct Chat prompt and switching to a workspace or clicking New Chat / Logout before completion arrives overwrites the new context with stale Direct Chat messages.
- **Exact Fix Specification:** Pass `AbortController.signal` to `createChatCompletion` and guard `executeCompletion` state updates identically to `executeRAGStream`.

#### `MED-02`: SSE `onError` Retains Empty Assistant Bubble & Health Refresh Refetches Workspaces/Conversations
- **Exact Location:** `frontend/src/hooks/useChat.ts:418-430`, `frontend/src/App.tsx:121-126`
- **Technical Root Cause:** `onError` does not remove empty `streamingPlaceholder` (`!msg.content && !msg.sources?.length`), leaving a blank assistant bubble on stream error; `App.tsx:121-126` triggers `refreshWorkspaces`/`refreshConversations` whenever `healthStatus` flips back to `'online'` after manual health refresh.
- **Concrete Production Failure Scenario:** Immediate SSE error renders an empty assistant card; clicking Refresh Health triggers redundant list API calls.
- **Exact Fix Specification:** Remove empty placeholder in `onError` when empty; separate initial authenticated hydration from manual health refresh in `App.tsx`.

#### `MED-03`: Unsanitized Upload Basename, Missing Length Bound & Missing `%PDF-` Magic-Byte Check
- **Exact Location:** `backend/app/routers/documents.py:93-132` (`_read_validated_upload`)
- **Technical Root Cause:** Client-supplied `upload.filename` is stored without `Path(upload.filename).name`, without `<= 255` char enforcement, and without checking `%PDF-` header bytes (while `application/octet-stream` is whitelisted).
- **Concrete Production Failure Scenario:** Long filenames (>255 chars) trigger PostgreSQL `500` errors; non-PDF payloads sent as `application/octet-stream` bypass early validation.
- **Exact Fix Specification:** Normalize basename via `Path(upload.filename).name`, enforce `1 <= len <= 255` (`422`), and verify `%PDF-` prefix on `.pdf` uploads (`422`).

#### `MED-04`: Coarse 2-Role RBAC (`admin` / `user`) Without Read-Only Workspace Role & 403 Existence Oracle
- **Exact Location:** `backend/app/models/user.py:24`, `backend/app/dependencies.py:74-132`, `backend/app/routers/documents.py:340-352`
- **Technical Root Cause:** Only `'admin'` and `'user'` exist in `ck_users_role`; read-only (`viewer`) vs write (`member`/`editor`) RBAC is absent. Cross-tenant ID probes return `403` (revealing UUID existence vs `404`), though `test_tenant_isolation.py` currently asserts `403`.
- **Concrete Production Failure Scenario:** All workspace users have destructive delete privileges; cross-tenant UUID probing can distinguish existing vs nonexistent UUIDs.
- **Exact Fix Specification:** Document optional RBAC expansion (`viewer` / `editor` / `admin`) and confirm `403` vs `404` policy in Section 7.

#### `MED-05`: `docker-compose.yml` Drops Custom LLM/Embedding Env Vars & `nginx.conf` Disables Chunked Encoding on SSE
- **Exact Location:** `docker-compose.yml:26-44`, `frontend/nginx.conf:17-33`
- **Technical Root Cause:** `docker-compose.yml` omits `OPENAI_BASE_URL`, `OPENAI_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, and `EMBEDDING_SEND_DIMENSIONS` (and has no `env_file`), while `frontend` depends on `service_started` without a backend `healthcheck`. `nginx.conf:32` sets `chunked_transfer_encoding off` on `proxy_http_version 1.1` SSE responses.
- **Concrete Production Failure Scenario:** Docker Compose deployments configured for Gemini/OpenRouter silently fall back to `https://api.openai.com/v1` and `gpt-4o-mini`; Nginx `chunked_transfer_encoding off` can interfere with HTTP/1.1 streaming framing.
- **Exact Fix Specification:** Forward provider/RAG env vars (or `env_file`) in `docker-compose.yml`, add `backend` healthcheck + `service_healthy`, and remove `chunked_transfer_encoding off` from `nginx.conf`.

#### `MED-06`: `conversation_service` Unindexed Full-Table `MAX(updated_at)` Scan & Timestamp Race
- **Exact Location:** `backend/app/services/conversation_service.py:45-50, 138-140, 239-247`
- **Technical Root Cause:** `create_conversation` queries `select(func.max(Conversation.updated_at))` across the entire `conversations` table to increment timestamps by `1us`, which is unindexed and racy under concurrent `READ COMMITTED` transactions.
- **Concrete Production Failure Scenario:** Concurrent conversation creations incur full-table scans and can still collide on equal `updated_at` timestamps.
- **Exact Fix Specification:** Add deterministic tie-breaker `id.asc()` / `id.desc()` (or sequence counter) on ordering queries and eliminate the global `MAX(updated_at)` scan.

#### `MED-07`: Test Suite Lacks Global `.env` Isolation & Runtime `requirements.txt` Bundles Test Packages
- **Exact Location:** `backend/tests/conftest.py`, `backend/app/config.py:211-220`, `backend/requirements.txt:15-16`
- **Technical Root Cause:** `conftest.py` mocks `EmbeddingService` but does not force `_env_file=None` / `OPENAI_API_KEY=mock-key` globally, allowing tests calling `get_settings()` or `Settings()` to load local `.env` secrets; `pytest` and `httpx` are in `requirements.txt` installed into the production Docker image (`backend/Dockerfile:10-11`).
- **Concrete Production Failure Scenario:** A developer with live keys in `.env` could inadvertently trigger live API calls from a test forgetting to mock `ChatService`, and production containers ship test tooling.
- **Exact Fix Specification:** Add an autouse test fixture isolating `OPENAI_API_KEY="mock-key"` / disabling `.env` loading outside `test_config.py`, and separate dev dependencies cleanly.

#### `MED-08`: Inconsistent Token Estimation (`split()` Words vs `chars/4`)
- **Exact Location:** `backend/app/services/text_chunker.py:213-218`, `backend/app/services/rag_service.py:50-54`, `backend/app/services/document_service.py:137, 230`
- **Technical Root Cause:** `DocumentChunk.token_count` stores `len(content.split())` (word count), while `RAGService.estimate_tokens` uses `(len(text) + 3) // 4`.
- **Concrete Production Failure Scenario:** Spanish/technical words (`~6–8` chars + punctuation) have ~1.5–2x more BPE tokens than whitespace words, making stored `token_count` inaccurate for context budgeting.
- **Exact Fix Specification:** Reuse a single shared `estimate_tokens(text)` utility across chunking, ficha generation, and RAG context budget enforcement.

#### `MED-09`: `SettingsPanel` Shows Inactive `System Prompt` in RAG Mode & Dual Upload Error Banners
- **Exact Location:** `frontend/src/components/SettingsPanel.tsx:73-88`, `frontend/src/hooks/useChat.ts:367-381`, `frontend/src/components/Documents/DocumentUploader.tsx:20, 29-30`
- **Technical Root Cause:** `systemPrompt` is never forwarded to `/rag/stream` (since RAG enforces strict grounding), yet the UI gives no indication when a workspace is selected; `DocumentUploader` also maintains independent `validationError` state alongside `DocumentManagerModal`'s server `error`.
- **Concrete Production Failure Scenario:** Users edit System Prompt expecting RAG behavior changes or see two simultaneous error alerts on mixed valid+invalid batch uploads.
- **Exact Fix Specification:** Add a subtle `"Applies to Direct Chat"` badge/note on `System Prompt` when a workspace is active, and unify upload validation error display.

---

### Low Severity

#### `LOW-01`: Slow Sequential Vitest Runtime (`fileParallelism: false` Recreating `jsdom` 15 Times)
- **Exact Location:** `frontend/vite.config.ts:25`
- **Technical Root Cause:** `fileParallelism: false` without `pool: 'vmThreads'` causes Vitest to instantiate a fresh `jsdom` environment 15 times (`158.71s` out of `261.35s`, 63% overhead).
- **Exact Fix Specification:** Configure `pool: 'vmThreads'` (keeping per-file isolation) or optimize worker config to cut frontend CI runtime dramatically.

#### `LOW-02`: Weak Password Policy (`min_length=6`) & Session-Wide `rollback()` on Duplicate Email
- **Exact Location:** `backend/app/schemas/auth.py:34`, `backend/app/services/auth_service.py:50-57`
- **Technical Root Cause:** Allows 6-character passwords like `"123456"`, and `register_user` calls `await session.rollback()` on `IntegrityError` instead of using a savepoint (`begin_nested()`).
- **Exact Fix Specification:** Raise minimum password length to `8` (or configurable) and wrap flush in `async with session.begin_nested():`.

#### `LOW-03`: Unclosed Lazy `OpenAIClient` Outside Lifespan & Redundant Workspace/Stats Queries
- **Exact Location:** `backend/app/services/rag_service.py:90-97`, `backend/app/services/metadata_extractor_service.py:161-177`, `backend/app/routers/documents.py:154, 176, 182, 255-261`
- **Technical Root Cause:** Lazy `OpenAIClient` creation omits `.close()`, and document routes re-verify workspace existence and chunk stats 2–3 times per request.
- **Exact Fix Specification:** Inject shared `OpenAIClient` via `main.py` lifespan, add `.close()` cleanup hooks, and consolidate workspace/stats queries.

#### `LOW-04`: `RAGService.answer_question` vs `stream` Conversation Creation Asymmetry & `TestClient` Deprecation Warning
- **Exact Location:** `backend/app/services/rag_service.py:569-674`, `backend/tests/test_api.py:120`, `backend/tests/test_health.py:163`
- **Technical Root Cause:** `/rag/stream` auto-creates a conversation when `conversation_id` is omitted, whereas `/rag` (`answer_question`) only persists turns if `conversation_id` is already supplied; sync `TestClient` emits Starlette's `BlockingPortal` deprecation warning.
- **Exact Fix Specification:** Document or unify auto-conversation behavior (keeping backward compatibility for `RAGResponse`) and optionally migrate sync `TestClient` calls to `AsyncClient` in Phase 5.

---

## Section 4: Simplification, Refactoring & Dead Code Cleanup

| Target Symbol / Block | Exact Location | Issue / Redundancy | Cleanup Action |
|---|---|---|---|
| `field`, `detect_section_heading` imports | `backend/app/services/metadata_extractor_service.py:14, 18` | `field` is completely unused; `detect_section_heading` is unused inside `metadata_extractor_service.py` (only imported in `tests/test_metadata_extraction.py:22`). | Remove both unused imports and point `test_metadata_extraction.py:22` directly to `app.services.text_chunker` (or implement outline extraction cleanly). |
| `DocumentCreate` | `backend/app/schemas/document.py:26-40`, `schemas/__init__.py:31, 74` | Unused schema (uploads use multipart `UploadFile`). | Remove `DocumentCreate` and update `schemas/__init__.py`. |
| `DocumentDetailResponse`, `DocumentRead` | `backend/app/schemas/document.py:66, 69-72`, `routers/documents.py:28, 244-267` | `DocumentDetailResponse` adds `chunk_count: int = 0`, which is already defined on `DocumentResponse` (`line 52`). | Consolidate on `DocumentResponse` (keep alias only if external OpenAPI name compatibility is needed). |
| `ChatMessageDetail` | `backend/app/schemas/conversation.py:28-29`, `schemas/__init__.py:19, 63` | Empty subclass identical to `ChatMessageRead`, never referenced. | Remove `ChatMessageDetail`. |
| Uppercase config `@property` aliases | `backend/app/config.py:118-197` | 8 uppercase properties (`CHAT_MEMORY_WINDOW_SIZE`, `HYBRID_SEARCH_ENABLED`, `RRF_K`, etc.) unused anywhere in `app/`; only tested in `test_config.py`. | Deprecate/remove in Phase 1 or Phase 2 and update `test_config.py` if approved (Pydantic v2 `BaseSettings` natively supports uppercase env vars). |
| `TextExtractor._sanitize_text` | `backend/app/services/text_extractor.py:179-181` | Unused 1-line wrapper around `normalize_text(..., is_pdf=False)`. | Remove `_sanitize_text`. |
| `VectorSearchService.similarity_search` | `backend/app/services/vector_search_service.py:52-67` | Pure pass-through alias to `search_similar_chunks` (used in `hybrid_search_service.py` and `test_vector_search.py`). | Standardize on one method name (`search_similar_chunks` or `similarity_search`) across codebase. |
| `DocumentService.list_documents` | `backend/app/services/document_service.py:334-348` | Thin wrapper never called by `routers/documents.py` (which calls `list_documents_with_stats`). | Remove or fold into `list_documents_with_stats`. |
| Duplicate chunk inspection endpoints & schemas | `backend/app/routers/documents.py:270-299` vs `322-359`, `document_service.py:464-542` | Two distinct endpoints (`GET /workspaces/{ws_id}/documents/{doc_id}/chunks` -> `DocumentChunkListResponse` with `char_count` vs `GET /documents/{doc_id}/chunks` -> `DocumentChunksResponse` with `character_count`). | Keep both HTTP routes for backward compatibility, but share one internal paginated query + mapping helper in `DocumentService`. |
| `RAGService.prepare_rag_context` / `prepare_rag_stream` | `backend/app/services/rag_service.py:417-433, 526-554` | Wrapper methods unused by `routers/rag.py` (only legacy compatibility wrappers around `_with_telemetry`). | Consolidate onto `_with_telemetry` (or keep default-telemetry signature). |
| `ConversationRAGQueryParams` | `frontend/src/types/conversation.ts:36-40` | Unused TypeScript interface never imported anywhere. | Remove dead interface. |
| Duplicate `Citation`, `StreamCallbacks`, `listDocuments`, `getDocumentChunks` aliases | `frontend/src/types/chat.ts:66, 116`, `frontend/src/services/documentApi.ts:129-130` | Unused re-export aliases (`Citation` re-exported in `conversation.ts:3` only). | Consolidate on canonical names (`RAGSourceCitation`, `StreamRAGOptions`, `fetchWorkspaceDocuments`, `fetchDocumentChunks`). |
| Duplicate `requestJson` & `isAbortError` helpers | `frontend/src/api/client.ts:208-232, 356-361`, `services/authApi.ts:16-40`, `services/conversationApi.ts:12-50`, `services/documentApi.ts:10-48`, `hooks/useDocuments.ts:67-72` | Exact same JSON + `ApiError` + `204` + `AbortError` handling copy-pasted across 4–5 files. | Export one shared `requestApiJson` and `isAbortError` from `frontend/src/api/client.ts`. |

---

## Section 5: Master Technical Blueprint — Upgrading RAG to "OP" Level

### High-Level "OP" RAG Pipeline Topology

```text
User Query + Recent History
   │
   ▼
[1. QueryPlannerService] ──(coreference rewrite + intent classify + 1..4 sub-queries + include_ficha flag)
   │
   ├──► [Batch Embedding API] (1 call for all sub-queries)
   │
   ├──► [2. Multi-Query Hybrid Retrieval]
   │       ├── Dense Vector Search (pgvector HNSW / exact small-ws fallback)
   │       └── Bilingual Lexical Search (NFKD accent-folded + ES/EN stopwords + Postgres tsvector/BM25)
   │       └── Cross-Query Weighted RRF + Deduplication by chunk_id + Relevance Floor Gate
   │
   ├──► [3. Guaranteed Chunk #0 Injection] (when include_ficha=True -> Ficha + Structural TOC)
   │
   ├──► [4. Second-Stage Reranker (RerankService.rerank)]
   │       └── Multi-signal scorer (dense + BM25 + query coverage + exact entity/phrase + section/title + diversity)
   │       └── Optional LLM Rerank Hook (configurable)
   │
   ├──► [5. Neighbor Window Expansion & Token Budget Manager]
   │       └── Batched chunk_index ± 1 fetch (same doc & section), span dedup, hard max_context_tokens cap
   │
   ▼
[6. Grounded Prompt Builder + LLM Streaming + Citation Grounding Validator]
   │   └── Lookahead [Source X] validation -> strips invalid out-of-range markers
   ▼
[7. Telemetry (RAGMetrics) + Persisted ChatMessage + Frontend Observability UI]
```

### 5.1 Query Understanding & Multi-Query Planner (`backend/app/services/query_planner_service.py`)

Create `QueryPlannerService` returning a typed `QueryPlan` dataclass/Pydantic model:

```python
QueryType = Literal[
    "factual",
    "composite_multi_part",
    "metadata_or_structure",
    "global_summary_or_compare",
    "conversational_followup",
]

@dataclass
class QueryPlan:
    original_question: str
    standalone_query: str
    query_type: QueryType
    sub_queries: list[str]         # 1..4 targeted retrieval queries
    include_ficha: bool            # Guarantees Chunk #0 inclusion
    detected_entities: list[str]
    planner_mode: Literal["llm", "heuristic"]
    planning_ms: float = 0.0
```

- **Intent Classification & Triggers:**
  - `metadata_or_structure`: Matches bilingual metadata/outline cues (`author`, `autor`, `quién escribió`, `who wrote`, `title`, `título`, `chapters`, `capítulos`, `índice`, `table of contents`, `prologue`, `prólogo`, `epilogue`, `epílogo`, `publisher`, `editorial`, `edition`, `año`, `published`). Sets `include_ficha = True`.
  - `global_summary_or_compare`: Matches overview/comparison cues (`summarize the book`, `resumen del libro`, `de qué trata`, `compare`, `compara`, `diferencias entre`, `overview`, `main themes`). Sets `include_ficha = True`.
  - `conversational_followup`: Matches when `history` is non-empty AND query contains coreference pronouns/ellipsis (`he`, `she`, `they`, `it`, `this`, `that`, `those`, `él`, `ella`, `ellos`, `eso`, `esto`, `dicho`, `tal`, `su`, `sus`, `and what`, `y qué`, `why did`, `por qué`) or is a short follow-up (`<= 7` words without named entities).
  - `composite_multi_part`: Matches multi-clause questions (`;`, multiple `?`, ` and ` / ` y ` / ` además ` / ` also ` separating distinct clauses, or numbered items).
- **Coreference Rewriting & Multi-Part Decomposition:**
  - **Heuristic Fallback (`plan_heuristic`):** Always active when `PYTEST_CURRENT_TEST` is set, `is_mock_api_key(...)` is True, `rag_llm_planner_enabled` is False, or as instant fallback on LLM timeout/error.
    - Extracts salient entities/noun phrases from the most recent user & assistant turns (capitalized phrases, quoted terms, acronyms) and appends/substitutes them into `standalone_query` for follow-ups.
    - Splits composite questions along clause boundaries (`?`, `;`, `, y `, `, and `, ` además `) into up to 4 clean sub-queries, tagging metadata sub-parts (`include_ficha = True` if any sub-clause asks about author/title/chapters/summary).
  - **Optional LLM Planner (`plan_with_llm`):** Triggered only for non-trivial queries (or when `rag_llm_planner_mode="always"`), using `temperature=0.0`, `max_tokens=250`, strict JSON output, and an aggressive timeout (`rag_planner_timeout_seconds=3.0`) so failures degrade gracefully to `plan_heuristic` with zero impact on request success.

### 5.2 Multi-Query Hybrid Retrieval, Calibrated RRF & Second-Stage Reranking (`hybrid_search_service.py` & `rerank_service.py`)

1. **Batched Multi-Query Retrieval:**
   - Generate embeddings for all `plan.sub_queries` (1–4 strings) in **one single batch call** to `embedding_service.generate_embeddings(plan.sub_queries)`.
   - Run dense vector search (over-fetching `candidate_k = max(top_k * 3, 24)`) and bilingual lexical search per sub-query.
   - Run cross-query RRF fusion (`RerankService.fuse_multi_rankings`):
     - Primary `standalone_query` gets weight `1.0`; decomposed sub-queries share weight `0.85` (or equal `1.0 / len(sub_queries)` normalized), ensuring multi-part clauses don't starve one another.
     - Strictly deduplicate by `chunk_id`, keeping max `dense_score`, max `lexical_score`, best `dense_rank`, best `lexical_rank`, and `matched_sub_queries: list[str]`.
2. **Calibrated Relevance Floor Gate (Anti-Noise Defense):**
   - Instead of comparing `score_threshold` to rank-only RRF `1 / (k + rank)`, apply a dual signal check before reranking/returning:
     - When `dense_score` is available and `lexical_score` is None/negligible: require `dense_score >= max(threshold, rag_min_dense_similarity)` (e.g., `0.22` default; bypassed only when `threshold == 0.0` in explicit unit tests if configured, or cleanly calibrated).
     - When `lexical_score` is available: require meaningful BM25 IDF/term overlap (`lexical_score >= rag_min_lexical_score`, e.g., `0.4`) or dense corroboration.
     - Result: Off-topic questions in unrelated workspaces yield `[]` (`context_found=False`) instead of forcing irrelevant chunks into the LLM prompt.
3. **Second-Stage Reranker (`RerankService.rerank`):**
   - Modular pipeline supporting `reranker_mode = "local" | "llm"`:
     - **Fast Local Multi-Signal Reranker (Default, Zero External Latency):** Scores each fused candidate (`0.0..1.0`) combining:
       - `0.40 * rrf_normalized` (consensus across dense + lexical + sub-queries)
       - `0.25 * dense_similarity_clipped` (actual cosine signal)
       - `0.20 * query_term_coverage` (unique non-stopword query terms matched across `content + section_heading + title`)
       - `0.10 * exact_phrase_and_entity_boost` (case/accent-insensitive substring match for quoted phrases, multi-word entities, chapter numbers like `"capitulo 3"` / `"chapter 3"`, `"prologo"` / `"prologue"`)
       - `0.05 * section_title_match_boost` (query keywords matching `metadata_json.section_heading`)
       - **Sub-Query Coverage / Diversity Guard:** Ensures each decomposed sub-query contributes at least its top-1/top-2 distinct chunk before filling remaining `top_k` slots, and applies a soft diversity damping (`0.85x`) if `> 3` chunks originate from the exact same narrow `chunk_index` cluster when other sub-queries remain unrepresented.
     - **Optional LLM Listwise Reranker:** Reorders top-`15` local candidates when `rag_llm_reranker_enabled=True` (disabled automatically under `PYTEST_CURRENT_TEST` and mock mode), falling back seamlessly to local ranking on error/timeout.
4. **Guaranteed `Chunk #0` Injection Rule:**
   - When `plan.include_ficha` is `True`, query `DocumentChunk` (`chunk_index == 0`) for the workspace's indexed documents (if multiple docs exist, pick top-3 matching the query/entities or all if `<= 3` docs).
   - Reserve dedicated slots or inject missing `Chunk #0` records at the front/top of the ranked sources **without evicting the top body chunks**, marking `metadata_json["injected_as_ficha"] = True` and setting `RAGMetrics.chunk_zero_injected = True`.

### 5.3 Contextual Window Expansion & Token Budget Manager (`rag_service.py`)

1. **Neighbor Window Expansion (`_expand_neighbor_windows`):**
   - Given the final reranked body chunks (`chunk_index >= 1` — explicitly **excluding `Chunk #0`** so the Ficha never merges with TOC or body!):
   - Identify candidate neighbors `chunk_index - 1` and `chunk_index + 1` for the top `min(len(body_chunks), rag_neighbor_expand_top_n)` (default e.g. top 4) chunks.
   - Fetch all candidate neighbors in **one batched SQL query**:
     `SELECT DocumentChunk WHERE document_id IN (...) AND chunk_index IN (...)` (using composite index `(document_id, chunk_index)`).
   - Merge a neighbor into the source window ONLY if:
     - It shares the same `document_id`, AND
     - Its `section_heading` matches the anchor chunk's `section_heading` (or neither crosses a new chapter heading boundary).
   - Deduplicate contiguous runs (`[14, 15]` or `[13, 14, 15]`) into a single expanded source block (removing duplicated chunk overlap text at the join seam) so the LLM sees seamless prose rather than repeated sentences, and record `neighbor_expanded_count` in telemetry.
2. **Hard `max_context_tokens` Budget Manager:**
   - Add `rag_max_context_tokens: int = 6000` in `Settings`.
   - Pack `[Source X]` blocks using shared `estimate_tokens()`:
     1. Always allocate budget first to guaranteed `Chunk #0` Ficha(s) (capped reasonably, e.g., `<= 600` tokens each).
     2. Pack core reranked chunks in descending relevance order (ensuring at least 1 chunk per sub-query when possible).
     3. Apply neighbor expansions greedily only while `used_context_tokens + expansion_tokens <= rag_max_context_tokens`.
   - Format each context block header with full structural location:
     `--- [Source {idx}] Document: {document_name} (Chunk #{chunk_index} | Section: {section_heading} | Page: {page_number}) ---`

### 5.4 Structural Enrichment (`Chunk #0` + Section Tree) & Strict Citation Grounding

1. **Single-Pass Resilient PDF & Text Extraction (`text_extractor.py`):**
   - Parse PDF once via `pypdf.PdfReader`, handling empty-password decryption (`decrypt("")`) and extracting:
     - Page texts
     - Native PDF `metadata` (`title`, `author`)
     - Native PDF `outline` / bookmarks (`toc_outline: list[dict]`)
   - Strip cross-page repeated running headers/footers (top/bottom lines appearing identically/near-identically after digit normalization across `>= max(3, int(0.4 * total_pages))` pages).
   - Restrict `is_page_number_line` removal strictly to `is_pdf=True` (preserving `"2024"`, `"I."`, `"1."` in TXT/MD) and avoid deleting 4-digit years (`1900`–`2099`) or standalone `"I"` unless formatted as page footer/header.
   - Upgrade `_join_pdf_lines` regex to handle `üÜ`, soft hyphens `\u00ad`, and uppercase hyphenation wraps (`"TRANSFOR-\nMACIÓN"`).
   - Decode `.txt`/`.md` with `utf-8-sig` -> `utf-8` -> `cp1252` -> `utf-8(replace)`.
2. **Heading-Aware Chunking (`text_chunker.py`):**
   - Upgrade `_HEADING_PATTERNS` to recognize Markdown `#`..`####`, `Capítulo/Chapter` (Arabic, Roman, and spelled-out), `Prólogo`/`Prologue`/`Prefacio`/`Introducción`/`Epílogo`/`Conclusión`/`Apéndice`/`Bibliografía`/`Referencias`/`Acerca del Autor`/`Índice`, and uppercase section headings (`4–80` uppercase chars without trailing period).
   - Split and track `section_heading` **dynamically per paragraph/block inside `chunk_text` and `chunk_sections`** — fixing the bug where `.md` and `.txt` files stamped the first heading onto every chunk in the file!
   - Guard `_consolidate_chunks`: never merge chunks across **different `section_heading`s**, never merge **Page 1 front-matter/cover into Page 2 TOC**, and preserve `page_start`/`page_end` without overwriting newer `section_heading` metadata.
   - Enforce `len(chunk) <= self.chunk_size` strictly inside `_merge_splits` after overlap backtracking.
3. **Upgraded `Chunk #0` Master Sheet (`metadata_extractor_service.py` & `document_service.py`):**
   - Add `table_of_contents: list[str]` to `DocumentMetadata`, populated from PDF `reader.outline` merged with structural headings detected across the document (capped cleanly at ~25 entries to keep `Chunk #0` focused!).
   - Fix `_extract_authors_from_text` regex (`\b` / line-start anchors, scan up to 40 lines, ignore placeholder native metadata like `"Untitled"` / `"Admin"`).
   - Build bilingual-indexed `Chunk #0` text (`"Ficha del documento / Document Sheet"`, `"Título / Title"`, `"Autor / Author"`, `"Índice / Table of Contents"`, `"Resumen / Summary"`) so both English and Spanish metadata queries hit strongly in dense AND lexical passes.
4. **Post-Generation Citation Validator (`rag_service.py`):**
   - Regex `\[(?:Source|Fuente)\s+(\d+(?:\s*,\s*\d+)*)\]` (normalizing multi-refs `[Source 1, 2]` into `[Source 1][Source 2]` or validating every index `idx`).
   - Any reference with `idx < 1` or `idx > len(sources)` is stripped (or replaced cleanly), incrementing `invalid_citations_stripped`.
   - During SSE streaming (`stream_rag_events`), maintain a small trailing tail buffer when `[` is encountered (up to ~24 chars until `]` or non-citation char) so out-of-range `[Source 99]` is sanitized *in flight* before emitting `token` frames and before persisting to `chat_messages`.

### 5.5 End-to-End Observability & Telemetry

Extend `RAGMetrics` (`backend/app/schemas/rag.py:120-162`) backward-compatibly (preserving all 13 existing required fields, adding OP RAG fields with safe defaults):

| Field | Type | Default | Description |
|---|---|---|---|
| `query_type` | `str` | `"factual"` | Planner classification (`factual`, `composite_multi_part`, `metadata_or_structure`, `global_summary_or_compare`, `conversational_followup`) |
| `sub_queries` | `list[str]` | `[]` | Decomposed/rewritten search queries executed |
| `planning_ms` | `float` | `0.0` | Query planning & coreference resolution latency (`>= 0.0`) |
| `candidates_retrieved` | `int` | `0` | Total unique fused candidates before second-stage reranking |
| `reranked_count` | `int` | `0` | Candidates surviving relevance gating & reranking |
| `neighbor_expanded_count` | `int` | `0` | Adjacent neighbor chunks merged into context windows |
| `chunk_zero_injected` | `bool` | `False` | Whether `Chunk #0` Ficha was injected by planner rule |
| `invalid_citations_stripped` | `int` | `0` | Out-of-range `[Source X]` citations stripped by validator |

*(Note: `backend/tests/test_rag_telemetry.py:34-48, 260` checks exact key equality `EXPECTED_METRIC_KEYS` and will be updated atomically alongside `RAGMetrics` in Phase 2.)*

### 5.6 Automated RAG Quality Evaluation Suite (`backend/tests/evals/`)

Create a dedicated, fast, 100% offline evaluation suite (`backend/tests/evals/test_rag_quality_evals.py`) using realistic multi-chapter synthetic book fixtures (Spanish + English, repeated running headers/footers, hyphenated line breaks, cover page lacking the word `"author"`, TOC, Prologue, Chapters 1–3, Epilogue) with programmatic assertions:

1. **Author/Metadata Retrieval Without Keyword Overlap:** Query *"Who is the author of this book?"* on a Spanish PDF cover lacking `"author"` -> asserts `Chunk #0` in retrieved sources, `chunk_zero_injected=True`, author name in answer, `Recall@K = 1.0`.
2. **Composite Multi-Part Query:** Query *"Who is the author, what is the prologue about, and how does Chapter 3 explain the operator model?"* -> asserts `query_type == "composite_multi_part"`, `len(sub_queries) >= 3`, sources span `Chunk #0` + Prologue + Chapter 3, answer cites `>= 2` valid sources.
3. **Multi-Turn Coreference Resolution:** Turn 1 *"Who founded Jala Group?"* -> Turn 2 *"And what objection does he raise against the traditional model?"* -> asserts `query_type == "conversational_followup"`, `standalone_query` includes resolved entity, retrieves objection chunk.
4. **Chunk-Boundary Neighbor Expansion:** Fact split across `Chunk #N` and `Chunk #N+1` -> asserts `neighbor_expanded_count >= 1` and complete fact appears in prompt/answer.
5. **Diacritics & Punctuation Resilience:** Query `"Jorge Lopez fabrica prologo (test) \"quote\" * -"` -> matches `"Jorge López"`, `"Fábrica"`, `"Prólogo"` cleanly without exceptions.
6. **Cross-Document Comparison:** Two indexed documents in one workspace -> *"Compare Document A and Document B on latency"* -> sources include chunks from both `document_id`s.
7. **Off-Topic Hallucination Refusal:** *"Give me a recipe for tiramisu"* in a software engineering workspace -> relevance gate triggers `context_found=False`, `sources=[]`, refusal prompt activated.
8. **100% Citation Grounding Validity:** Mock LLM emits valid `[Source 1]` plus hallucinated `[Source 9]` and `[Source 0]` -> validator removes `[Source 9]` and `[Source 0]`, preserves `[Source 1]`, `invalid_citations_stripped == 2`, persisted `ChatMessage.content` contains zero invalid `[Source X]`.

### 5.7 Frontend Synchronization (`frontend/src/`)

- **`frontend/src/types/chat.ts` & `document.ts`:**
  - Add OP RAG telemetry fields (`query_type?`, `sub_queries?`, `planning_ms?`, `candidates_retrieved?`, `reranked_count?`, `neighbor_expanded_count?`, `chunk_zero_injected?`, `invalid_citations_stripped?`) as optional properties on `RAGMetrics`.
  - Add `metadata_json?: Record<string, unknown> | null` to `DocumentChunkItem`.
- **`frontend/src/components/Chat/MetricsBadge.tsx`:**
  - Render `query_type` badge when present, `planning_ms` and `candidates -> reranked (+N neighbors)` summary line/chips, and collapsible `Sub-queries` pill list inside expanded details — preserving the existing 9 `<dd>` elements (or updating E2E selectors in `e2e-full-platform.spec.ts` synchronously in Phase 4).
- **`frontend/src/components/MessageItem.tsx`:**
  - Show `Chunk #0 · Document Sheet` badge when `source.chunk_index === 0` or `metadata_json?.chunk_type === 'ficha'`, plus `section_heading` and `page_number` tags on citation cards and `"Expanded Window"` badge when `metadata_json?.neighbor_expanded` is true.
- **`frontend/src/components/Documents/ChunkViewerModal.tsx` & `frontend/src/hooks/useDocuments.ts`:**
  - Update `inspectCitation` to accept `(documentId, chunkIndex?)`, fetch the page containing `chunkIndex` (`Math.floor(chunkIndex / 50) * 50`), highlight the active cited chunk card, and display `Document Sheet (Chunk #0)`, `section_heading`, and `page_number` badges.
- **`frontend/src/hooks/useChat.ts`, `frontend/src/api/client.ts`, `frontend/src/App.tsx`:**
  - Add `AbortController` to `executeCompletion`, fix empty placeholder cleanup on `onError`, detect truncated streams lacking `event: done`, consolidate `requestApiJson` / `isAbortError`, and prevent redundant refreshes on manual health checks.

---

## Section 6: Phased Execution Roadmap (Phases 1 to 5)

Each phase produces **one clean, atomic commit** on `audit/rag-op-upgrade` after passing all acceptance checks.

### Phase 1: Backend Stability, Security, Multi-Tenancy, Async Offloading & Resilient PDF Ingestion
- **Files to Create:**
  - `backend/alembic/versions/0007_add_doc_hash_composite_indexes_and_fts.py` (composite indexes `(document_id, chunk_index)`, `(workspace_id, status)`, `(workspace_id, content_hash)`, `(conversation_id, created_at)`, `(workspace_id, updated_at)`; `documents.content_hash`; optional Postgres `tsvector` generated/indexed column).
- **Files to Modify:**
  - `backend/app/config.py`, `docker-compose.yml`, `frontend/nginx.conf`, `.env.example`, `backend/.env.example` (production JWT guard, new configurable ingestion/search/pool settings, compose env forwarding, Nginx SSE fix).
  - `backend/app/db/session.py` (`pool_pre_ping=True`, `pool_recycle=1800` for non-SQLite).
  - `backend/app/dependencies.py`, `backend/app/routers/workspaces.py`, `backend/app/services/conversation_service.py` (legacy `owner_id=None` guard `allow_legacy_unowned_access`, split `get_conversation_record` without `selectinload`, eliminate global `MAX(updated_at)` scan).
  - `backend/app/models/document.py`, `backend/app/routers/documents.py`, `backend/app/services/document_service.py` (`content_hash` SHA-256 deduplication, filename sanitization + length/magic-byte validation, `asyncio.to_thread` offloading for extraction/chunking, single-pass PDF extraction, scoped `list_documents_with_stats`, unified failure handling).
  - `backend/app/services/auth_service.py` (`asyncio.to_thread` for `scrypt`, nested savepoint on registration conflict).
  - `backend/app/services/text_extractor.py`, `backend/app/services/text_chunker.py` (repeated header/footer stripping, `is_pdf`-scoped page-number check, `cp1252` fallback, `\u00ad`/`üÜ`/uppercase hyphenation, per-chunk heading tracking across `.md`/`.txt`/`.pdf`, strict `chunk_size` enforcement, cover+TOC merge guard).
  - `backend/app/services/embedding_service.py` (sub-batching + retry/backoff + length check).
  - `backend/app/services/lexical_search_service.py` (NFKD accent folding + Spanish stopwords).
  - `backend/app/services/vector_search_service.py`, `backend/app/services/hybrid_search_service.py` (`asyncio.to_thread` for BM25/NumPy, pgvector HNSW iterative scan / small-workspace exact scan, raw score preservation).
  - `backend/tests/conftest.py` + targeted unit/integration tests (`test_text_extractor.py`, `test_text_chunker.py`, `test_lexical_search.py`, `test_documents_api.py`, `test_tenant_isolation.py`, `test_workspaces.py`, `test_embedding_service.py`, `test_config.py`).
- **Acceptance Criteria:**
  - All 253+ existing tests pass plus new tests covering: repeated headers/footers, Spanish diacritics, `.md` mid-file headings, CP1252 files, duplicate SHA-256 handling, `asyncio.to_thread` non-blocking ingestion, embedding batch splitting, production weak-JWT rejection, and legacy `owner_id=None` lock-down.
  - Alembic `0001..0007` drift check passes (`test_alembic_migrations_match_models_without_drift`).
- **Verification Commands:**
  - `.\backend\.venv\Scripts\python.exe -m pytest -v backend/tests`

### Phase 2: "OP" RAG Engine Core (Query Planner, Multi-Query RRF, Reranker, Neighbor Expansion, Structural `Chunk #0`, Citation Grounding & Observability)
- **Files to Create:**
  - `backend/app/services/query_planner_service.py`
- **Files to Modify:**
  - `backend/app/config.py` (planner/reranker/neighbor/token-budget settings).
  - `backend/app/schemas/rag.py`, `backend/app/schemas/document.py` (extended `RAGMetrics`, optional `metadata_json` on `DocumentChunkItemRead`), plus dead-code schema cleanup (`schemas/__init__.py`, `schemas/conversation.py`).
  - `backend/app/services/metadata_extractor_service.py` (TOC/outline extraction, `\b` author regex fix, bilingual `build_ficha_text`, shared `OpenAIClient` lifecycle).
  - `backend/app/services/rerank_service.py` (cross-query RRF fusion, calibrated relevance floor, multi-signal `rerank`, optional LLM rerank hook).
  - `backend/app/services/hybrid_search_service.py` (multi-query batched embeddings + parallel/scoped retrieval + calibrated scores).
  - `backend/app/services/rag_service.py` (planner integration, `Chunk #0` injection, neighbor window expansion + overlap dedup, `rag_max_context_tokens` manager, prompt `Section`/`Page` headers, streaming/non-streaming `[Source X]` citation validator, duplicate retry fix, post-stream persistence decoupling).
  - `backend/app/main.py`, `backend/app/routers/rag.py` (wire `QueryPlannerService` & shared `OpenAIClient`).
  - `backend/tests/test_rag.py`, `backend/tests/test_rag_stream_memory.py`, `backend/tests/test_rag_telemetry.py`, `backend/tests/test_rerank_service.py`, `backend/tests/test_metadata_extraction.py`, `backend/tests/test_hybrid_search.py`.
- **Acceptance Criteria:**
  - Query planner classifies and decomposes composite/follow-up/metadata queries cleanly with zero live API calls in tests.
  - Off-topic queries trigger relevance floor refusal (`context_found=False`).
  - Out-of-range `[Source X]` markers are stripped in both streaming and non-streaming modes.
  - `RAGMetrics` emits all original + OP telemetry keys cleanly without `NaN`/`Infinity`.
- **Verification Commands:**
  - `.\backend\.venv\Scripts\python.exe -m pytest -v backend/tests`

### Phase 3: Automated End-to-End RAG Quality Evaluation Harness (`backend/tests/evals/`)
- **Files to Create:**
  - `backend/tests/evals/__init__.py`
  - `backend/tests/evals/fixtures.py` (multi-chapter synthetic Spanish & English PDF/MD/TXT books with running headers, hyphenation, cover without `"author"`, TOC, Prologue, Chapters 1–3, Epilogue).
  - `backend/tests/evals/test_rag_quality_evals.py` (all 8 deterministic RAG evaluation scenarios + Recall@K, citation validity, coreference, neighbor expansion, and hallucination refusal assertions).
- **Files to Modify:**
  - `backend/pyproject.toml` (optional `evals` marker if desired, keeping default `pytest backend/tests` inclusive).
- **Acceptance Criteria:**
  - All 8 end-to-end RAG quality evaluation suites run offline in `< 5s` and pass with 100% deterministic assertions (100% `Chunk #0` author recall, 100% citation validity, 100% refusal on unanswerable queries).
- **Verification Commands:**
  - `.\backend\.venv\Scripts\python.exe -m pytest -v backend/tests/evals`
  - `.\backend\.venv\Scripts\python.exe -m pytest backend/tests`

### Phase 4: Frontend Hardening & RAG Observability UI Sync (`frontend/`)
- **Files to Modify:**
  - `frontend/src/types/chat.ts`, `frontend/src/types/document.ts`, `frontend/src/types/conversation.ts` (extended `RAGMetrics`, `DocumentChunkItem.metadata_json`, dead alias cleanup).
  - `frontend/src/api/client.ts`, `frontend/src/services/authApi.ts`, `frontend/src/services/conversationApi.ts`, `frontend/src/services/documentApi.ts` (shared `requestApiJson`, `isAbortError`, `createChatCompletion` `AbortSignal`, premature stream truncation detection).
  - `frontend/src/hooks/useChat.ts`, `frontend/src/hooks/useDocuments.ts`, `frontend/src/App.tsx` (`executeCompletion` cancellation guard, empty bubble cleanup on `onError`, `inspectCitation` offset jump to cited `chunk_index`, prevent redundant workspace refresh on health check).
  - `frontend/src/components/Chat/MetricsBadge.tsx` (render `query_type`, `planning_ms`, candidate/reranked/neighbor counts, and `sub_queries`).
  - `frontend/src/components/MessageItem.tsx` (render `Document Sheet` badge for `Chunk #0`, `section_heading`, `page_number`, and `Expanded Window` badge).
  - `frontend/src/components/Documents/ChunkViewerModal.tsx`, `frontend/src/components/Documents/DocumentUploader.tsx`, `frontend/src/components/SettingsPanel.tsx` (highlight cited chunk, render chunk metadata badges, unify upload validation errors, clarify Direct Chat `System Prompt` scope).
  - `frontend/vite.config.ts` (evaluate `pool: 'vmThreads'` if safe in JSDOM to speed up Vitest).
  - `frontend/src/test/*.test.ts(x)` & `frontend/e2e/e2e-full-platform.spec.ts` (update `MetricsBadge` / `RAGMetrics` test assertions + add tests for citation offset jumping, `executeCompletion` abort, and stream truncation handling).
- **Acceptance Criteria:**
  - Zero TypeScript errors, zero `oxlint` warnings/errors, all Vitest suites passing with new coverage for OP RAG UI observability and SSE/cancellation hardening.
- **Verification Commands:**
  - `Set-Location frontend; npx oxlint`
  - `Set-Location frontend; npx tsc -b`
  - `Set-Location frontend; npx vitest run`

### Phase 5: Full Regression Verification & Executive `CHANGELOG_AUDIT.md`
- **Files to Create:**
  - `CHANGELOG_AUDIT.md` (before/after audit resolution matrix, OP RAG eval benchmark results, migration guide, and regression verification evidence).
- **Files to Modify:**
  - `README.md` (document new OP RAG pipeline architecture, new env vars, and eval suite command).
- **Acceptance Criteria:**
  - Clean full-stack verification (`pytest backend/tests`, `oxlint`, `tsc -b`, `vitest run`, Alembic clean upgrade check on SQLite, plus optional live Playwright E2E check in mock mode).
  - Every Critical/High/Medium finding from `AUDIT_REPORT.md` traced to exact commit and passing test.
- **Verification Commands:**
  - `.\backend\.venv\Scripts\python.exe -m pytest -v backend/tests`
  - `Set-Location frontend; npx oxlint; npx tsc -b; npx vitest run`

---

## Section 7: Architectural Trade-Offs & Open Questions for User Review

Please review and confirm your preferences on the following 7 engineering trade-offs before Phase 1 begins:

1. **Query Planner & Reranker Execution Strategy (Latency/Cost vs. Precision):**
   - **Option A (Recommended — Selective Hybrid):** Use a `0ms` deterministic heuristic planner for simple `factual` queries and invoke a fast lightweight LLM call (`temperature=0.0`, `max_tokens=250`, 3s timeout) *only* for `composite_multi_part`, `conversational_followup`, or `global_summary_or_compare` queries; keep second-stage reranking local multi-signal by default (`0ms` extra API cost), controlled via `RAG_LLM_PLANNER_MODE=auto|always|off` and `RAG_LLM_RERANKER_ENABLED=false|true`.
   - **Option B:** Always run an LLM planner on every RAG query (+300–700ms TTFT and +1 LLM call per message).
   - **Option C:** 100% deterministic local heuristic planner and reranker with zero extra LLM calls.

2. **Default Chunk Size / Overlap vs. Re-Indexing Existing Documents:**
   - Increasing `TextChunker` defaults from `500 / 50` chars to `1000 / 150` chars substantially reduces prose fragmentation in multi-chapter books and complements neighbor window expansion (`chunk_index ± 1`).
   - **Trade-off:** Existing documents already stored in `.db` / PostgreSQL keep `500`-char chunks unless re-uploaded (or unless we add an optional re-index endpoint/CLI in Phase 2). Confirm preferred default (`1000 / 150` vs retaining `500 / 50` + neighbor expansion).

3. **Duplicate Document Upload Policy (`workspace_id` + SHA-256 `content_hash`):**
   - **Option A (Recommended):** Reject exact duplicates within the same workspace with `HTTP 409 Conflict` by default, while supporting an explicit `?on_duplicate=replace` (or `?replace=true`) option to atomically supersede the prior document and its chunks. Cross-workspace uploads of the same file remain allowed.
   - **Option B:** Silently replace the existing document on duplicate upload without raising `409`.

4. **Strictness of Legacy Unowned (`owner_id IS NULL`) Access Removal:**
   - Currently `test_tenant_isolation.py:275-299` explicitly asserts that authenticated non-admin users can access legacy `owner_id=None` workspaces.
   - **Question:** Should we default `ALLOW_LEGACY_UNOWNED_ACCESS=false` (blocking all `owner_id=None` access for non-admins and updating that test), or restrict `owner_id=None` to **read-only** when enabled for migration backward compatibility?

5. **Relevance Floor Thresholds & Cross-Lingual Queries:**
   - Raising `rag_min_dense_similarity` too high (e.g., `> 0.45`) risks false negatives when querying Spanish books in English (or in deterministic mock mode where hash embeddings differ from semantic embeddings). Recommend `rag_min_dense_similarity=0.22` (applied when there is no strong lexical match) and `rag_min_lexical_score=0.40` (with mock-mode calibration/override so offline tests remain accurate). Confirm if you want strict refusal tuning exposed via `.env`.

6. **PDF Extraction Engine (`pypdf` Hardened vs. Adding `PyMuPDF`):**
   - `pypdf>=4.0.0` is pure-Python, zero native wheel friction on Windows/Docker, and supports `extraction_mode="layout"` + `reader.outline` bookmarks. `PyMuPDF` (`fitz`) handles complex 2-column magazine/academic PDFs more reliably, at the cost of a ~20 MB native binary dependency.
   - **Recommendation:** Harden `pypdf` in Phase 1 (single-pass + repeated header/footer stripping + layout check) unless you expect heavy multi-column academic PDFs requiring `PyMuPDF`.

7. **Context Window Budget (`RAG_MAX_CONTEXT_TOKENS`) & `top_k`:**
   - Recommend `rag_max_context_tokens=6000` alongside `chat_memory_max_tokens=2000` (keeping total prompt tokens under ~8,000, preserving fast TTFT and staying safe across OpenAI, Gemini Flash, and smaller local Ollama models), with `top_k=8` default and neighbor expansion capped to the top `4` body chunks.
