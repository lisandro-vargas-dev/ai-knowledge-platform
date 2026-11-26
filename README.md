# AI Knowledge Platform

Enterprise-ready full-stack Retrieval-Augmented Generation (RAG) platform featuring multi-tenant workspace isolation, JWT authentication and RBAC, an OP RAG retrieval pipeline (selective hybrid query planning, batched multi-query embeddings, Reciprocal Rank Fusion + multi-signal reranking, calibrated relevance floors, `Chunk #0` Document Sheet injection, and `±1` neighbor window expansion), real-time Server-Sent Events (SSE) streaming with citation validation, persistent multi-turn conversation memory, and multi-stage Docker Compose orchestration.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, TypeScript 7, Vite 8, Tailwind CSS v4, `lucide-react`, `react-markdown`, `oxlint`, Vitest + Testing Library |
| **Reverse Proxy** | Nginx (`nginx:alpine`) with SPA history fallback, static immutable caching, security headers, and SSE anti-buffering |
| **Backend API** | Python 3.11, FastAPI, Uvicorn (multi-worker), Pydantic v2, `pydantic-settings`, `httpx` |
| **Persistence & Vector Engine** | PostgreSQL 16, `pgvector` (HNSW cosine index), GIN `tsvector` FTS index, SQLAlchemy 2.0 Async (`asyncpg`), Alembic migrations (`0001`–`0007`), `aiosqlite` (isolated test fallback) |
| **Retrieval & AI** | OpenAI-compatible SDK (OpenAI / OpenRouter / Ollama), batched embeddings (`text-embedding-3-small`, 1536d), Selective Hybrid Query Planner (`0 ms` heuristic + bounded `3.0s` LLM), NFKD bilingual BM25 (`es`/`en`), RRF + multi-signal reranking, `1000/150` section-aware chunking, single-pass `pypdf` |
| **Security & Auth** | Offloaded `scrypt` password hashing, HS256 JWT bearer authentication (enforced `>=32`-char secret in production), RBAC (`admin` / `user`), strict tenant isolation (`ALLOW_LEGACY_UNOWNED_ACCESS=false`) |
| **Packaging & Ops** | Multi-stage Dockerfiles (non-root backend user `appuser`), Docker Compose (`pgvector/pgvector:pg16`), active `/health` diagnostics, PowerShell launcher (`start-dev.ps1`) |

---

## Architecture Topology

```text
+-----------------------------------------------------------------------------+
|                           Client Browser (:3000)                            |
|                  React 19 + TypeScript + Vite SPA Bundle                    |
+--------------------------------------+--------------------------------------+
                                       | HTTP / Fetch / EventStream (/api/*)
                                       v
+-----------------------------------------------------------------------------+
|                     Frontend Container — Nginx (:80 -> :3000)               |
|  - Serves static SPA (/usr/share/nginx/html) with try_files fallback        |
|  - Immutable Cache-Control on /assets/*.js|css, no-cache on /index.html     |
|  - Security headers (X-Frame-Options, X-Content-Type-Options, Referrer)     |
|  - Reverse proxy ^/(api|auth)/ -> backend:8000 (strips /api prefix)         |
|  - SSE anti-buffering: proxy_buffering off, proxy_cache off, 300s timeout   |
+--------------------------------------+--------------------------------------+
                                       | Internal Docker Bridge (app-network)
                                       v
+-----------------------------------------------------------------------------+
|                   Backend Container — FastAPI + Uvicorn (:8000)             |
|  - Non-root runtime user (appuser), 2 Uvicorn workers, active /health       |
|  - JWT Auth & RBAC (auth_router) + Tenant Enforcement (dependencies.py)     |
|  - Document Ingestion: TXT / MD / PDF -> Recursive Chunker -> Embeddings    |
|  - Hybrid Retrieval: pgvector HNSW Cosine + BM25 Lexical + RRF Fusion       |
|  - Grounded RAG & SSE Streaming: sources -> tokens -> metrics -> done       |
|  - Persistent Multi-Turn Memory: token-budgeted sliding conversation window |
+------------------+---------------------------------------+------------------+
                   | SQLAlchemy 2.0 Async (asyncpg)        | Async HTTPS
                   v                                       v
+----------------------------------+     +------------------------------------+
|   PostgreSQL 16 + pgvector (:5432)|    | OpenAI-Compatible LLM & Embeddings |
|  - pgvector/pgvector:pg16        |     |  - OpenAI / OpenRouter / Ollama    |
|  - HNSW vector_cosine_ops index  |     |  - Configurable base URL & model   |
|  - Alembic schema migrations     |     +------------------------------------+
|  - Named volume: pgdata          |
+----------------------------------+
```

---

## 14-Milestone Completed Roadmap

| Milestone | Status | Commit | Core Capabilities Delivered |
|---|:---:|---|---|
| **M1** — FastAPI Baseline | `[x]` | `7420bfe` | Project layout, `GET /health` baseline, environment settings, PowerShell workflow |
| **M2** — LLM API Integration | `[x]` | `f7dce46` | Async `OpenAIClient`, `ChatService`, `POST /chat/completions`, typed error mapping |
| **M3** — React + TypeScript UI | `[x]` | `08a6ba8` | React 19 + Tailwind v4 chat interface, health badge, settings drawer, token counter |
| **M4** — PostgreSQL Persistence | `[x]` | `ad180be` | Async SQLAlchemy 2.0, Alembic migrations, `Workspace` & `Document` models, CRUD API |
| **M5** — Document Ingestion | `[x]` | `eec37c5` | `.txt`/`.md`/`.pdf` text extraction (`pypdf`), recursive chunking with overlap, 20 MB guard |
| **M6** — Vector Search (`pgvector`) | `[x]` | `f3629cf` | Batched `EmbeddingService`, `pgvector` HNSW cosine index, SQLite dialect fallback |
| **M7** — Grounded RAG Pipeline | `[x]` | `b19969a` | `RAGService` prompt grounding, anti-hallucination constraints, verifiable citations (`510454c` audit) |
| **M8** — End-to-End SSE Streaming | `[x]` | `c50e2cd` | Progressive token streaming (`sources`, `token`, `done`), abort/stop handling (`e6bf81c` hardening) |
| **M9** — Conversation Memory | `[x]` | `0ac2c37` | Persisted `Conversation` & `ChatMessage` threads, sidebar CRUD, token-budgeted sliding window |
| **M10** — Hybrid Search & RRF | `[x]` | `a2b3a6a` | BM25 lexical scoring, Reciprocal Rank Fusion (`RerankService`), mode switcher (`00ed73f` audit) |
| **M11** — Document Manager & Inspector | `[x]` | `0f0f13f` | Upload progress modal, document deletion, paginated `ChunkViewerModal` (`220b061` audit) |
| **M12** — Pipeline Observability | `[x]` | `5c7ff72` | Retrieval/TTFT/throughput `RAGMetrics`, SSE `metrics` frame, UI `MetricsBadge` (`63db0a6` hardening) |
| **M13** — Auth, RBAC & Multi-Tenancy | `[x]` | `8a0f19f` | JWT auth (`/auth/register`, `/login`, `/token`, `/me`), RBAC, workspace/thread isolation (`fa6953c` audit) |
| **M14** — Production Packaging & Docs | `[x]` | *HEAD* | Active DB/pgvector `/health` diagnostics (200/503), multi-stage Docker, Nginx SSE proxy, Compose, `start-dev.ps1` |

---

## Repository Structure

```text
ai-knowledge-platform/
├── backend/
│   ├── alembic/
│   │   ├── versions/                  # Schema migrations (0001 through 0007)
│   │   └── env.py                     # Async Alembic migration runner wired to Settings
│   ├── app/
│   │   ├── core/security.py           # Scrypt/legacy password hashing & HS256 JWT helpers
│   │   ├── db/                        # Declarative Base & AsyncSession lifecycle
│   │   ├── models/                    # User, Workspace, Document, DocumentChunk, Conversation, ChatMessage
│   │   ├── routers/                   # health, auth, workspaces, documents, search, rag, conversations
│   │   ├── schemas/                   # Typed Pydantic v2 request/response contracts
│   │   ├── services/                  # Ingestion, chunking, embeddings, query planner, hybrid/vector/BM25 search, RRF/rerank, RAG, auth
│   │   ├── chat_service.py            # Direct & streaming LLM completion orchestration
│   │   ├── config.py                  # pydantic-settings configuration
│   │   ├── dependencies.py            # JWT bearer auth & tenant ownership guards
│   │   ├── exceptions.py              # Domain LLM exception hierarchy
│   │   ├── llm_client.py              # Async OpenAI-compatible client wrapper
│   │   └── main.py                    # FastAPI app v1.0.0, lifespan, CORS, routers, error handlers
│   ├── tests/                         # Automated pytest suite + tests/evals/ 8-scenario OP RAG suite
│   ├── .dockerignore
│   ├── .env.example
│   ├── alembic.ini
│   ├── Dockerfile                     # Multi-stage python:3.11-slim builder + non-root appuser runtime
│   ├── pyproject.toml
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.ts              # Auth-aware fetch wrapper, SSE frame parser & streamRAGResponse
│   │   ├── components/                # Header, AuthModal, ChatInput, MessageList/Item, MetricsBadge, DocumentManagerModal, ChunkViewerModal, Sidebar
│   │   ├── context/                   # AuthContext & useAuth hook
│   │   ├── hooks/                     # useChat & useDocuments state hooks
│   │   ├── services/                  # authApi, conversationApi, documentApi
│   │   ├── test/                      # Vitest unit & integration test suites
│   │   └── types/                     # Strict TypeScript definitions
│   ├── .dockerignore
│   ├── .env.example
│   ├── Dockerfile                     # Multi-stage node:20-alpine builder + nginx:alpine runtime
│   ├── nginx.conf                     # SPA fallback, security/cache headers, /api & /auth proxy with SSE anti-buffering
│   ├── package.json
│   └── vite.config.ts
├── docs/                              # Product specification, progress notes, and runbooks
├── docker-compose.yml                 # Production orchestration: db (pgvector:pg16) + backend + frontend
├── start-dev.ps1                      # Windows PowerShell launcher (Docker Compose or Local Dev)
└── README.md
```

---

## Getting Started

### Option 1: Production Stack with Docker Compose (Recommended)

**Prerequisites:** Docker Desktop (or Docker Engine with `docker compose` v2).

1. *(Optional)* Set environment overrides in your shell or a root `.env` file before starting:
   ```powershell
   $env:JWT_SECRET_KEY = "replace-with-a-long-random-production-secret"
   $env:OPENAI_API_KEY = "sk-your-openai-or-openrouter-key"
   ```
2. Build and start PostgreSQL (`pgvector/pgvector:pg16`), the FastAPI backend (automatically executing `alembic upgrade head`), and the Nginx/React frontend:
   ```powershell
   docker compose up --build
   ```
   Or using the PowerShell helper:
   ```powershell
   .\start-dev.ps1 -Mode docker
   ```
3. Access the running services:
   - **Frontend Web UI (Nginx):** `http://localhost:3000`
   - **Frontend Proxy Healthcheck:** `http://localhost:3000/api/health`
   - **Backend Direct API:** `http://localhost:8000`
   - **Backend Health Diagnostics:** `http://localhost:8000/health`
   - **Interactive OpenAPI Docs:** `http://localhost:8000/docs`

To stop and remove containers (preserving the `pgdata` volume):
```powershell
docker compose down
```

---

### Option 2: Local Development (Windows PowerShell)

**Prerequisites:**
- **Windows 10 / 11 (64-bit)**
- **Python 3.11+**
- **Node.js 20+ LTS & npm**
- **PostgreSQL 16 + `pgvector`** (or Docker for DB-only execution)

#### Quick Launcher
Run the interactive launcher (or pass `-Mode local` directly):
```powershell
.\start-dev.ps1 -Mode local
```

#### Manual Setup

1. **Create virtual environment and install backend dependencies:**
   ```powershell
   py -3.11 -m venv backend\.venv
   .\backend\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
   ```
2. **Configure environment files:**
   ```powershell
   Copy-Item backend\.env.example backend\.env
   Copy-Item frontend\.env.example frontend\.env
   ```
3. **Run Alembic database migrations (against PostgreSQL):**
   ```powershell
   Set-Location backend
   ..\backend\.venv\Scripts\python.exe -m alembic upgrade head
   Set-Location ..
   ```
4. **Start Backend (port `8000`):**
   ```powershell
   .\backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
   ```
5. **Install & Start Frontend (port `5173`):**
   ```powershell
   npm --prefix frontend install
   npm --prefix frontend run dev
   ```
   Open `http://127.0.0.1:5173`. Vite proxies `/api/*` requests to `http://127.0.0.1:8000/*`.

---

## Environment Configuration Reference

### Backend (`backend/.env`)

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `AI Knowledge Platform Backend` | Application display name in OpenAPI metadata |
| `APP_VERSION` | `1.0.0` | Semantic version reported by FastAPI and `/health` |
| `ENVIRONMENT` | `development` | Active runtime environment (`development`, `production`, etc.) |
| `DEBUG` | `false` | Enables `DEBUG` logging and SQLAlchemy SQL echo |
| `CORS_ORIGINS` | `["http://localhost:5173", "http://127.0.0.1:5173"]` | JSON list of allowed CORS origins |
| `DATABASE_URL` | `postgresql+asyncpg://postgres:postgres@localhost:5432/ai_knowledge_platform` | Async SQLAlchemy connection string |
| `OPENAI_API_KEY` | `""` | API key for OpenAI-compatible LLM & embedding provider |
| `OPENAI_MODEL` | `gpt-4o-mini` | Default chat completion model |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL for OpenAI, OpenRouter, or local Ollama (`http://localhost:11434/v1`) |
| `OPENAI_TIMEOUT_SECONDS` | `30.0` | HTTP request timeout (`1.0`–`300.0` s) |
| `OPENAI_MAX_RETRIES` | `2` | Maximum automatic retries on transient errors (`0`–`10`) |
| `OPENAI_MAX_TOKENS` | `1024` | Default generation `max_tokens` (`1`–`128000`) |
| `OPENAI_TEMPERATURE` | `0.7` | Default sampling temperature (`0.0`–`2.0`) |
| `EMBEDDING_PROVIDER` | `auto` | Embedding provider mode (`auto`, `openai`, or `mock`) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Model identifier for chunk and query embeddings |
| `EMBEDDING_DIMENSIONS` | `1536` | Vector dimensionality (must match `document_chunks.embedding` schema) |
| `EMBEDDING_BATCH_SIZE` | `32` | Maximum chunk texts per embeddings API call (`1`–`512`) |
| `CHAT_MEMORY_WINDOW_SIZE` | `10` | Maximum recent historical turns included in multi-turn RAG prompts (`1`–`100`) |
| `CHAT_MEMORY_MAX_TOKENS` | `2000` | Estimated token budget for historical conversation context |
| `HYBRID_SEARCH_ENABLED` | `true` | Enables hybrid dense + BM25 search pipeline |
| `HYBRID_SEARCH_DEFAULT_MODE` | `hybrid` | Default retrieval strategy (`hybrid`, `semantic`, `lexical`) |
| `RRF_K` | `60` | Smoothing constant $k$ for Reciprocal Rank Fusion |
| `DENSE_WEIGHT` | `0.7` | Weight applied to dense vector rankings in RRF |
| `LEXICAL_WEIGHT` | `0.3` | Weight applied to BM25 lexical rankings in RRF |
| `RAG_LLM_PLANNER_MODE` | `auto` | Selective query planner mode (`auto`, `always`, `off`) |
| `RAG_PLANNER_TIMEOUT_SECONDS` | `3.0` | Timeout in seconds before falling back to `0 ms` heuristic plan (`0.5`–`30.0`) |
| `RAG_LLM_RERANKER_ENABLED` | `false` | Enables optional listwise LLM reranking on top local candidates |
| `RAG_MIN_DENSE_SIMILARITY` | `0.22` | Calibrated dense similarity floor active outside mock mode (`0.0`–`1.0`) |
| `RAG_MIN_LEXICAL_SCORE` | `0.40` | Calibrated BM25 lexical score floor active outside mock mode |
| `RAG_MAX_CONTEXT_TOKENS` | `6000` | Maximum estimated token budget for packed RAG source context |
| `RAG_NEIGHBOR_EXPAND_TOP_N` | `4` | Maximum number of top retrieved body chunks expanded with `±1` neighbors |
| `JWT_SECRET_KEY` | `dev-insecure-secret-key-change-in-prod-0987654321` | HMAC signing secret (startup fails in `production` if weak, default, or `<32` chars) |
| `JWT_ALGORITHM` | `HS256` | JWT signing algorithm |
| `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` | `1440` | Access token lifetime in minutes (default 24 hours) |
| `ALLOW_LEGACY_UNOWNED_ACCESS` | `false` | Disallows non-admin access to legacy `owner_id IS NULL` rows by default |

### Frontend (`frontend/.env`)

| Variable | Default | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `/api` | Base URL prefix used by the SPA (`vite.config.ts` and `nginx.conf` strip `/api` before forwarding to backend) |

---

## Active Infrastructure Healthcheck & API Overview

### `GET /health`

Performs a non-blocking, timeout-bounded `SELECT 1` connectivity check on the active `AsyncSession` and inspects the SQL dialect and vector engine:
- **PostgreSQL**: queries `SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';`
- **SQLite (test environment)**: reports `"sqlite_fallback"`

**Healthy Response (`200 OK`):**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "environment": "production",
  "timestamp": "2026-11-11T19:50:00Z",
  "database": {
    "status": "connected",
    "dialect": "postgresql",
    "vector_extension": "pgvector_0.7.0"
  }
}
```

**Unhealthy Response (`503 Service Unavailable`):**
Returned on timeout, operational error, or connection refusal with sanitized error details (credentials stripped):
```json
{
  "status": "unhealthy",
  "version": "1.0.0",
  "environment": "production",
  "timestamp": "2026-11-11T19:50:00Z",
  "database": {
    "status": "disconnected",
    "dialect": "postgresql",
    "vector_extension": "unavailable",
    "error": "OperationalError: connection refused..."
  },
  "detail": "OperationalError: connection refused..."
}
```

### Core API Endpoints

| Group | Endpoints |
|---|---|
| **Diagnostics** | `GET /health` |
| **Auth** | `POST /auth/register`, `POST /auth/login`, `POST /auth/token`, `GET /auth/me` |
| **Workspaces** | `POST /workspaces`, `GET /workspaces`, `GET /workspaces/{id}`, `PATCH /workspaces/{id}`, `DELETE /workspaces/{id}` |
| **Documents & Chunks** | `POST /workspaces/{id}/documents/upload`, `GET /workspaces/{id}/documents`, `GET /workspaces/{id}/documents/{doc_id}`, `DELETE /workspaces/{id}/documents/{doc_id}`, `GET /workspaces/{id}/documents/{doc_id}/chunks`, `GET /documents/{doc_id}/chunks` |
| **Search & RAG** | `POST /workspaces/{id}/search`, `POST /workspaces/{id}/rag`, `POST /workspaces/{id}/rag/stream` (SSE) |
| **Conversations** | `POST /conversations`, `GET /conversations`, `GET /conversations/{id}`, `PATCH /conversations/{id}`, `DELETE /conversations/{id}`, `GET /conversations/{id}/messages` |
| **Direct Chat** | `POST /chat/completions` |

---

## Testing & Quality Assurance

All automated suites run completely offline with zero live external API calls (using isolated in-memory SQLite fixtures, mocked LLM/embedding providers, and mocked `fetch` streams). For full audit resolution traceability and OP RAG evaluation metrics, see [CHANGELOG_AUDIT.md](CHANGELOG_AUDIT.md).

```powershell
# 1. Run all backend unit, integration, and 8-scenario OP RAG eval tests (pytest)
.\backend\.venv\Scripts\python.exe -m pytest -v backend/tests

# 2. Run all frontend tests (Vitest + Testing Library)
cd frontend; npx vitest run

# 3. Lint frontend codebase (oxlint)
cd frontend; npx oxlint

# 4. Type-check and build frontend production bundle
cd frontend; npx tsc -b; npm run build
```
