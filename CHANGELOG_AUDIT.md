# OP RAG Upgrade & Hardening Changelog (`audit/rag-op-upgrade`)

## 1. Executive Summary

Following the Phase 0 forensic audit ([AUDIT_REPORT.md](AUDIT_REPORT.md)), Phases 1–5 upgraded the **AI Knowledge Platform** from a baseline single-query RAG prototype into an **OP RAG** architecture with defense-in-depth multi-tenant security, non-blocking async execution, bilingual Spanish/English ingestion & lexical search, selective hybrid query planning, multi-signal second-stage reranking, `±1` neighbor window expansion, real-time citation validation, and rich frontend observability.

Key architectural outcomes:
- **Multi-Tenant Security & Stability (`CRIT-01`–`CRIT-05`, `HIGH-12`):** Enforced startup validation on production `JWT_SECRET_KEY`, defaulted `ALLOW_LEGACY_UNOWNED_ACCESS=false`, eliminated HNSW multi-tenant post-filtering starvation, offloaded CPU/blocking routines to `asyncio.to_thread`, added SQLAlchemy pool health checks, and shipped Alembic migration `0007` with `content_hash` and composite/GIN indexes.
- **OP RAG Core Engine (`HIGH-01`–`HIGH-10`):** Introduced `QueryPlannerService` (`0 ms` heuristic planner + selective `3.0s` bounded LLM planner), batched multi-query embeddings, cross-query RRF fusion, multi-signal second-stage `RerankService`, calibrated relevance floor (`0.22` dense / `0.40` lexical with automatic mock bypass), guaranteed `Chunk #0` Document Sheet injection, same-chapter `±1` neighbor stitching, token-budgeted context packing (`6000` tokens), and streaming/non-streaming `[Source N]` citation sanitization.
- **Frontend Resilience & UX (`HIGH-11`, `MED-01`, `MED-02`, `MED-09`, `LOW-01`):** Added premature SSE EOF detection, `HTTP 409 Conflict` duplicate upload recovery (`Replace existing`), exact `chunk_index` page offset jumping & highlighting, `MetricsBadge` OP telemetry inspection, citation metadata pills, stale direct-completion cancellation, and parallelized Vitest execution.

---

## 2. Prioritized Audit Resolution Matrix

### Critical (`CRIT-01`–`CRIT-05`)

| ID | Finding | Status | Resolution & Primary Files |
|---|---|---|---|
| `CRIT-01` | Weak default `jwt_secret_key` allowed in production | **Resolved** | Added `@model_validator` `validate_production_security` rejecting empty, `<32`-char, or default secrets when `ENVIRONMENT=production`; removed insecure fallback in `docker-compose.yml`. (`backend/app/config.py`, `docker-compose.yml`) |
| `CRIT-02` | `owner_id IS NULL` exposed to any authenticated user | **Resolved** | Added `allow_legacy_unowned_access: bool = False` across workspace & conversation dependencies/routers/services; blocked non-admin writes to unowned resources. (`backend/app/dependencies.py`, `backend/app/routers/workspaces.py`, `backend/app/services/conversation_service.py`) |
| `CRIT-03` | Uncalibrated RRF forced off-topic chunks into prompts | **Resolved** | Added calibrated floor gating (`rag_min_dense_similarity=0.22`, `rag_min_lexical_score=0.40`) admitting candidates clearing either floor, bypassed cleanly in mock/test mode and when `Chunk #0` is explicitly injected. (`backend/app/services/hybrid_search_service.py`, `backend/app/config.py`) |
| `CRIT-04` | Synchronous PDF, chunking, BM25, NumPy, `scrypt` blocked event loop | **Resolved** | Offloaded `scrypt` hashing/verification, PDF extraction + chunking, BM25 scoring, and SQLite NumPy cosine scoring via `asyncio.to_thread`. (`backend/app/services/auth_service.py`, `document_service.py`, `lexical_search_service.py`, `vector_search_service.py`) |
| `CRIT-05` | `pgvector` HNSW tenant post-filtering dropped results on small workspaces | **Resolved** | Dynamic candidate over-fetching (`max(top_k * 5, 50)`), `.offset(0)` safety, and exact workspace fallback (`<= 5000` chunks) when filtered HNSW results underflow. (`backend/app/services/vector_search_service.py`) |

### High (`HIGH-01`–`HIGH-12`)

| ID | Finding | Status | Resolution & Primary Files |
|---|---|---|---|
| `HIGH-01` | No query classification, decomposition, or coreference resolution | **Resolved** | Implemented `QueryPlannerService` (`factual`, `composite_multi_part`, `metadata_or_structure`, `global_summary_or_compare`, `conversational_followup`) with `0 ms` deterministic planning and selective bounded `3.0s` LLM planning. (`backend/app/services/query_planner_service.py`) |
| `HIGH-02` | Missing second-stage reranking, neighbor expansion, and context token cap | **Resolved** | Added multi-signal `RerankService.rerank` with per-document diversity & sub-query coverage, single-query SQL `±1` same-heading `_expand_neighbor_windows`, and `_pack_context_blocks` (`6000` token cap). (`backend/app/services/rerank_service.py`, `rag_service.py`) |
| `HIGH-03` | Redundant `selectinload(messages)` queries per RAG turn | **Resolved** | Added lightweight `get_conversation_record` without eager-loading full history when only workspace ownership/existence is needed, plus SQL `defer(embedding)` on lexical/ficha scans. (`backend/app/services/conversation_service.py`, `hybrid_search_service.py`, `rag_service.py`) |
| `HIGH-04` | `Chunk #0` metadata fragility, author regex false positives, double PDF parse, client leak | **Resolved** | Single-pass `extract_document_data`, strict `\b`-anchored author extraction (eliminating `"corporativo"`/`"nearby"` false matches), PDF outline TOC inside `Chunk #0`, `MetadataExtractorService.close()`, shared `OpenAIClient`. (`backend/app/services/text_extractor.py`, `metadata_extractor_service.py`, `document_service.py`) |
| `HIGH-05` | `TextExtractor` & `TextChunker` structural splitting defects | **Resolved** | Auto-strip cross-page repeated running headers/footers, join line-wrap hyphens preserving hyphenated compounds, scope page-number regex to PDFs preserving years/Roman `"I"`, prevent cover-to-TOC merging, enforce `len <= chunk_size`, and isolate headings per section. (`backend/app/services/text_extractor.py`, `text_chunker.py`) |
| `HIGH-06` | Lexical search lacked Spanish diacritic folding and Spanish stopwords | **Resolved** | Added `fold_accents` (Unicode NFKD normalization), bilingual ES+EN `DEFAULT_STOPWORDS`, `sanitize_fts_query`, and NFKD alignment in offline mock embeddings & `OpenAIClient` mock QA. (`backend/app/services/lexical_search_service.py`, `embedding_service.py`, `llm_client.py`, `backend/tests/conftest.py`) |
| `HIGH-07` | Out-of-range `[Source N]` citations unvalidated | **Resolved** | Implemented `validate_and_sanitize_citations` (non-streaming) and lookahead `_StreamingCitationSanitizer` (SSE streaming), stripping out-of-bounds `[Source N]` / `[Fuente N]` markers and reporting `invalid_citations_stripped` telemetry. (`backend/app/services/rag_service.py`) |
| `HIGH-08` | No duplicate detection, re-indexing, or upload magic-byte checks | **Resolved** | Added SHA-256 `content_hash` deduplication (`409 Conflict` with structured detail + `?on_duplicate=replace` atomic replacement), filename sanitization, `%PDF-` magic header verification, and `422` scanned 0-text rejection. (`backend/app/routers/documents.py`, `services/document_service.py`) |
| `HIGH-09` | Unbounded single-batch embeddings & ignored vector count mismatch | **Resolved** | Chunked embedding requests into configurable `embedding_batch_size=32` batches with strict per-batch vector count validation. (`backend/app/services/embedding_service.py`, `config.py`) |
| `HIGH-10` | SSE retry duplicated `user` row & post-stream DB error broke terminal events | **Resolved** | Coalesced pending duplicate `user` turns on retry (`is_retry_duplicate`) and isolated `_persist_stream_completion` errors so `metrics` + `done` SSE frames always emit after generation completes. (`backend/app/services/rag_service.py`) |
| `HIGH-11` | `ChunkViewerModal` & `inspectCitation` always fetched page `0` without metadata | **Resolved** | Computed exact target page offset `Math.floor(chunk_index / limit) * limit`, highlighted target chunk cards (`data-highlighted="true"`) with `scrollIntoView`, and surfaced `Document Sheet`, `Section`, `Page`, and `Window` pills. (`frontend/src/hooks/useDocuments.ts`, `components/Documents/ChunkViewerModal.tsx`, `components/MessageItem.tsx`, `App.tsx`) |
| `HIGH-12` | Missing DB indexes & unconfigured SQLAlchemy async pool; unscoped doc stats | **Resolved** | Created Alembic `0007` adding `documents.content_hash`, composite indexes, and PostgreSQL GIN FTS index; set `pool_pre_ping=True`, `pool_recycle=1800` for non-SQLite; scoped `list_documents_with_stats` by `workspace_id`. (`backend/alembic/versions/0007_harden_rag_indexes_and_content_hash.py`, `backend/app/db/session.py`, `services/document_service.py`) |

### Medium, Low & Dead-Code Cleanup Summary

- **`MED-01`, `MED-02`, `MED-09`, `LOW-01` (Frontend):** Guarded `executeCompletion` with sequence/abort cancellation; removed empty failed assistant placeholders on SSE `onError`; decoupled manual health check refreshes from redundant workspace/conversation reloads via `hasLoadedAuthenticatedDataRef`; added direct-chat scope badge next to `System Prompt`; detected premature SSE EOF without `done`/`error`; deduplicated shared `requestApiJson` & `isAbortError`; switched Vitest to parallel `pool: 'threads'` (`maxWorkers: 2`).
- **`MED-03`, `MED-05`, `MED-06`, `MED-07` (part), `MED-08`, `LOW-02` (part), `LOW-03`:** Hardened upload filenames and `%PDF-` headers; forwarded custom provider env vars & backend healthchecks in `docker-compose.yml` and removed `chunked_transfer_encoding off;` in `frontend/nginx.conf`; removed global `MAX(updated_at)` scans; standardized `estimate_tokens`; isolated test env in `conftest.py`; replaced session-wide `rollback()` in `auth_service` with `begin_nested()` savepoints; removed dead schemas/aliases across backend & frontend (`DocumentCreate`, `DocumentRead`, `DocumentDetailResponse`, `ChatMessageDetail`, `Citation`, `StreamCallbacks`, `ConversationRAGQueryParams`, `DocumentDetail`, `listDocuments`, `getDocumentChunks`, uppercase `Config` aliases).
- **Intentionally Preserved / Deferred:** Password `min_length=6` (`LOW-02` schema) preserved for compatibility with `AuthModal.tsx` contract; 2-role `admin`/`user` RBAC (`MED-04`) retained pending a dedicated role-migration phase; `backend/requirements.txt` (`MED-07`) left intact for existing dev setups.

---

## 3. Before vs. After Architecture Comparison

| Capability | Phase 0 Baseline | Phase 1–5 Upgraded Architecture |
|---|---|---|
| **Chunking Defaults** | `500` chars / `50` overlap | **`1000` chars / `150` overlap** (preserving heading boundaries, cover/TOC separation & caller overrides) |
| **PDF Extraction** | Two separate `pypdf` passes; kept headers/footers; broke line-wrap hyphens; silent on scans | **Single pass** (`extract_document_data`); repeated header/footer auto-strip; de-hyphenation; PDF outline TOC; `422` on 0-text scans |
| **Query Planning** | None (raw prompt sent directly to single-query RRF) | **Selective Hybrid Planner**: `0 ms` deterministic classifier + coreference/splitting; bounded `3.0s` LLM planner for complex queries only |
| **Retrieval & Reranking** | Single-query RRF (`k=60`); no minimum relevance floor; single unbatched embeddings call | **Batched sub-query embeddings** (`batch=32`); cross-query RRF; **5-signal local reranker** + diversity; calibrated **relevance floor** (`0.22` dense / `0.40` lexical) |
| **Context Continuity** | Isolated `500`-char chunks only; no Ficha guarantee | **Guaranteed `Chunk #0` Ficha injection** + single-query SQL **`±1` neighbor window stitching** (top 4 body chunks) + `6000`-token budget packer |
| **Citation Integrity** | Unchecked LLM `[Source N]` numbers | **Live streaming + post-generation validation** stripping out-of-range citations and logging `invalid_citations_stripped` |
| **Upload & Deduplication** | Allowed duplicate copies silently; raw basename | **SHA-256 `content_hash`** scoped to `workspace_id`; structured **`HTTP 409 Conflict`** + UI **"Replace existing"** (`?on_duplicate=replace`) |
| **Frontend Observability** | Basic 9-field telemetry; always jumped to chunk page `0` | **OP RAG planner/reranker/grounding inspector**; exact chunk page offset jump + target highlight; citation section/page/window/Ficha pills |

---

## 4. Final Verification Metrics (Post-Final Edit)

| Suite / Tool | Command | Result |
|---|---|---|
| **Backend Tests + Offline OP RAG Evals** | `.\backend\.venv\Scripts\python.exe -m pytest backend/tests -q` | **303 passed, 0 failed** (201.43s; 1 third-party `starlette.testclient` DeprecationWarning; includes 8 offline eval scenarios in `backend/tests/evals/test_rag_quality_suite.py`) |
| **Frontend Linter** | `cd frontend; npx oxlint` | **0 warnings, 0 errors** (48 files) |
| **Frontend Type Check** | `cd frontend; npx tsc -b` | **0 errors** |
| **Frontend Unit & Integration Tests** | `cd frontend; npx vitest run` | **15 test files passed, 98 tests passed** (`pool: 'threads'`, `maxWorkers: 2`) |
| **Frontend Production Build** | `cd frontend; npm run build` | **0 errors** (`dist/assets/index-D4DfY3JC.js` built cleanly) |

---

## 5. Live Manual QA Checklist (Real Spanish Multi-Chapter PDFs)

Run the full stack locally or with Docker Compose and verify against a real multi-chapter Spanish PDF (10+ pages, accented proper nouns, author page, table of contents, and running page headers/footers):

1. **Startup & Production Config Check:**
   - Verify `ENVIRONMENT=production` fails fast if `JWT_SECRET_KEY` is weak or `<32` chars; start Docker Compose (`docker compose up --build`) with a strong secret and valid `OPENAI_API_KEY`.
2. **Ingestion, TOC `Chunk #0` & Running Header Cleanup:**
   - Upload a Spanish multi-chapter PDF via `DocumentManagerModal`.
   - Open `ChunkViewerModal` and inspect **Chunk #0** (`Document Sheet (Chunk #0)` badge): confirm accurate title, authors (without sentence false positives), organizations, and extracted chapter outline/TOC.
   - Inspect **Chunks #1–#5**: confirm running page headers/footers are stripped, hyphenated line wraps are rejoined, and chapters keep accurate `Section` & `Page` badges.
3. **Duplicate Upload `409 Conflict` & Atomic Replacement:**
   - Re-upload the identical PDF: verify the amber **Duplicate Document Detected (`409 Conflict`)** banner appears without creating a second copy.
   - Click **"Replace existing"**: confirm re-indexing succeeds cleanly and total document count remains unchanged.
4. **Scanned PDF Rejection:**
   - Upload an image-only (0 selectable text) PDF: confirm HTTP `422` clear error message is surfaced in `DocumentUploader` / `DocumentManagerModal`.
5. **Spanish OP RAG Retrieval & Citation Jumping:**
   - Ask a **metadata/structure question** (`"¿Quién es el autor y cuáles son los capítulos principales del libro?"`): verify `Doc Sheet (#0)` reports `Injected` in `MetricsBadge` and `[Source 1]` links to Chunk #0.
   - Ask an **unaccented proper-noun query** (`"Que realizo Jose Martinez en Cordoba?"`): confirm accented chunks (`"José Martínez"`, `"Córdoba"`) are retrieved cleanly.
   - Ask a **composite two-part or comparative question** (`"Compara el Capítulo 1 y el Capítulo 3 sobre..."`): expand `MetricsBadge` -> verify `Composite Multi-Part` or `Global / Compare`, `sub_queries` chips, `Fused -> Reranked` counts, and `Neighbors Expanded`.
   - Click **"Inspect chunk"** on a deep citation (`Chunk #40+`): verify `ChunkViewerModal` opens directly on that chunk's page with **`Target Citation`** highlight active.
6. **Multi-Turn Coreference & Out-of-Scope Abstention:**
   - Ask a follow-up pronoun question (`"¿Y qué presupuesto aprobó él al año siguiente?"`): confirm `Follow-Up Coreference` resolves prior entities in `Sub-Queries`.
   - Ask an unrelated question (`"What is the boiling point of liquid helium?"`): confirm calibrated relevance floor (`0.22` dense / `0.40` lexical) gates noise out and the assistant declines to speculate without inventing `[Source N]` citations.
