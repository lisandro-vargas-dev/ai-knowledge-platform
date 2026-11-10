# AI Knowledge Platform

AI-powered knowledge platform with a FastAPI backend, React + TypeScript frontend, PostgreSQL relational persistence with `pgvector` vector similarity search, document ingestion with chunking, and Retrieval-Augmented Generation (RAG) with source citations (Milestone 7 — RAG Pipeline with Sources).

## Project Overview & Current Scope

- **Milestone 1 (Completed):** FastAPI backend baseline with health check and environment configuration.
- **Milestone 2 (Completed):** OpenAI-compatible LLM service supporting local Ollama and OpenRouter/OpenAI.
- **Milestone 3 (Completed):** React 19 + TypeScript + Vite frontend with Tailwind CSS v4, direct LLM conversational interface, backend health check indicator, session token telemetry, and settings controls.
- **Milestone 4 (Completed):** PostgreSQL relational persistence layer with async SQLAlchemy 2.0, Alembic database migrations, Workspace and Document domain models, cascade deletion, REST API endpoints for workspaces, and zero-cost in-memory SQLite fixtures for automated testing.
- **Milestone 5 (Completed):** Document ingestion and recursive chunking pipeline. Supports plain text (`.txt`), Markdown (`.md`), and PDF (`.pdf`) formats. Extracts text and page metadata using `pypdf`, chunks content with configurable size (`500`) and overlap (`50`), stores `DocumentChunk` records with character and token counts, and exposes REST endpoints for document upload, retrieval, chunk inspection, and cascade deletion.
- **Milestone 6 (Completed):** Vector embeddings and similarity search with `pgvector`. Automatically generates vector embeddings for document chunks during ingestion using `EmbeddingService` (batched OpenAI-compatible client). Persists vector data in PostgreSQL via `pgvector` with HNSW cosine distance indexing (`0003_add_vector_embeddings.py`) and a dialect-aware fallback for SQLite test environments. Provides scoped vector similarity search (`POST /workspaces/{id}/search`) with `top_k`, cosine score thresholding, and strict workspace isolation.
- **Milestone 7 (Completed):** Grounded RAG pipeline with verifiable source citations (`POST /workspaces/{id}/rag`). Orchestrates query embedding, workspace-scoped vector retrieval, strict anti-hallucination prompt construction (`RAGService`), LLM answer synthesis (`ChatService`), and verified source citation attribution (`RAGSourceCitation`) with token usage telemetry.
- *Note:* Server-Sent Events (SSE) streaming is planned for Milestone 8.

---

## Repository Structure

```text
ai-knowledge-platform/
├── backend/
│   ├── alembic/                   # Alembic async migration environment and versions
│   │   ├── versions/              # Migration scripts (0001_initial_schema, 0002_document_chunks, 0003_add_vector_embeddings)
│   │   └── env.py                 # Async migration runner wired to application Settings
│   ├── app/
│   │   ├── db/                    # Database engine, sessionmaker, and Base
│   │   │   ├── base.py            # SQLAlchemy DeclarativeBase
│   │   │   └── session.py         # Async engine & get_db_session FastAPI dependency
│   │   ├── models/                # SQLAlchemy 2.0 domain models
│   │   │   ├── document.py        # Document model with foreign key & cascade
│   │   │   ├── document_chunk.py  # DocumentChunk model with pgvector VectorType & metrics
│   │   │   └── workspace.py       # Workspace model with documents relationship
│   │   ├── routers/               # REST API routers
│   │   │   ├── documents.py       # Document upload, listing, chunks, and deletion
│   │   │   ├── rag.py             # Grounded RAG endpoint (/workspaces/{id}/rag)
│   │   │   ├── search.py          # Vector similarity search (/workspaces/{id}/search)
│   │   │   └── workspaces.py      # CRUD endpoints for workspaces (/workspaces)
│   │   ├── schemas/               # Typed Pydantic request/response schemas
│   │   │   ├── chat.py            # Chat schemas & usage telemetry
│   │   │   ├── document.py        # Document & DocumentChunk schemas
│   │   │   ├── rag.py             # RAG query, source citation, and response schemas
│   │   │   ├── search.py          # Vector search request and response schemas
│   │   │   └── workspace.py       # Workspace CRUD schemas
│   │   ├── services/              # Ingestion, embeddings, search, and RAG service layer
│   │   │   ├── document_service.py # Ingestion orchestration with embedding generation
│   │   │   ├── embedding_service.py # Batched vector embeddings generation
│   │   │   ├── rag_service.py     # Grounded prompt builder & RAG synthesis pipeline
│   │   │   ├── text_chunker.py    # Recursive character text chunker with overlap
│   │   │   ├── text_extractor.py  # Extractor for TXT, Markdown, and PDF
│   │   │   └── vector_search_service.py # Workspace-scoped cosine similarity search
│   │   ├── chat_service.py        # LLM orchestration service
│   │   ├── config.py              # Settings via pydantic-settings & DB/vector config
│   │   ├── exceptions.py          # Custom domain LLM exception hierarchy
│   │   ├── llm_client.py          # Decoupled OpenAI client wrapper
│   │   └── main.py                # FastAPI app (v0.7.0), lifespan, CORS, and routers
│   ├── tests/                     # 103 automated pytest tests (100% passing)
│   │   ├── conftest.py            # Isolated async SQLite fixtures & mock embeddings
│   │   ├── test_documents_api.py  # Document upload, chunking, and cascade tests
│   │   ├── test_embedding_service.py # Unit tests for EmbeddingService & error cases
│   │   ├── test_rag.py            # Unit & integration tests for RAG grounding & isolation
│   │   ├── test_vector_search.py  # Vector search scoring, threshold & isolation tests
│   │   ├── test_text_chunker.py   # Unit tests for text chunker and overlap
│   │   ├── test_text_extractor.py # Unit tests for TXT, MD, and PDF extraction
│   │   ├── test_workspaces.py     # Workspace CRUD & cascade persistence tests
│   │   └── ...                    # Chat, health, schemas, and LLM client tests
│   ├── alembic.ini                # Alembic CLI configuration
│   ├── .env.example
│   ├── pyproject.toml
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   │   └── client.ts          # Typed API client, ApiError class, error parsing
│   │   ├── components/
│   │   │   ├── ChatInput.tsx      # Textarea with Enter/Shift+Enter controls
│   │   │   ├── ErrorBanner.tsx    # Diagnostic error banner with Retry/Dismiss
│   │   │   ├── Header.tsx         # Health indicator, active model, token counter
│   │   │   ├── MessageItem.tsx    # Message bubble with Markdown & telemetry
│   │   │   ├── MessageList.tsx    # Scrollable list, loading & honest empty state
│   │   │   └── SettingsPanel.tsx  # Collapsible inference settings overrides
│   │   ├── hooks/
│   │   │   └── useChat.ts         # Encapsulated chat state & business logic
│   │   ├── test/
│   │   │   ├── App.test.tsx       # Integration tests (health, send, retry, clear)
│   │   │   ├── client.test.ts     # Unit tests for API client & error mapping
│   │   │   └── setup.ts          # Testing library & JSDOM mocks
│   │   ├── types/
│   │   │   └── chat.ts            # Strict TypeScript interfaces
│   │   ├── App.tsx                # Main view layout
│   │   ├── index.css              # Tailwind CSS imports
│   │   └── main.tsx               # React DOM entrypoint
│   ├── .env.example
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts             # Tailwind plugin, dev proxy (/api), Vitest config
├── docs/
│   └── project-spec.md            # Product specification & milestone roadmap
└── README.md
```

---

## Prerequisites

- **Windows 11 (or 10) 64-bit**
- **Python 3.11+** (verified with Python 3.11.9)
- **Node.js 18+** and **npm** (verified with Node.js / npm 11.21.0)
- **Git**

---

## 1. Backend Setup & Run (Windows PowerShell)

### Installation

From the repository root:

```powershell
# Create virtual environment if not already present
py -3.11 -m venv backend\.venv

# Upgrade pip and install backend dependencies
.\backend\.venv\Scripts\python.exe -m pip install --upgrade pip
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

### Configuration

Copy the example environment file:

```powershell
Copy-Item backend\.env.example backend\.env
```

Key environment variables in `backend/.env`:
- `DATABASE_URL`: PostgreSQL async connection string (default: `postgresql+asyncpg://postgres:postgres@localhost:5432/ai_knowledge_platform`).
- `OPENAI_API_KEY`: API key for upstream LLM provider.
- `OPENAI_MODEL`: Default model (e.g. `gpt-4o-mini`).
- `OPENAI_BASE_URL`: Base URL (default: `https://api.openai.com/v1`, or local Ollama `http://localhost:11434/v1`).
- `EMBEDDING_MODEL`: Model identifier for text embeddings (default: `text-embedding-3-small`).
- `EMBEDDING_DIMENSIONS`: Vector dimensions produced by the model (default: `1536`).
- `CORS_ORIGINS`: Allowed origins (default: `["http://localhost:5173", "http://127.0.0.1:5173"]`).

### Database Migrations (Alembic)

To apply database schema migrations against PostgreSQL:

```powershell
Set-Location backend
..\backend\.venv\Scripts\python.exe -m alembic upgrade head
Set-Location ..
```

To create a new migration after updating models:

```powershell
Set-Location backend
..\backend\.venv\Scripts\python.exe -m alembic revision --autogenerate -m "description_of_change"
Set-Location ..
```

### Running Backend Tests

```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend/tests -v
```

### Starting Backend Server

Start Uvicorn bound to `127.0.0.1:8000`:

```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### Document Ingestion & Management API

Milestone 5 adds multipart document upload, text extraction, chunking, and querying endpoints:

- **Upload Document:**
  ```powershell
  # Using curl.exe (Windows built-in)
  curl.exe -F "file=@path/to/document.pdf" http://127.0.0.1:8000/workspaces/<workspace_id>/documents/upload

  # Using PowerShell Invoke-RestMethod
  $form = @{ file = Get-Item -Path "path/to/notes.md" }
  Invoke-RestMethod -Uri "http://127.0.0.1:8000/workspaces/<workspace_id>/documents/upload" -Method Post -Form $form
  ```

- **List Documents in Workspace:**
  ```powershell
  curl.exe http://127.0.0.1:8000/workspaces/<workspace_id>/documents
  ```

- **Inspect Document Details & Chunk Count:**
  ```powershell
  curl.exe http://127.0.0.1:8000/workspaces/<workspace_id>/documents/<document_id>
  ```

- **Inspect Extracted Chunks:**
  ```powershell
  curl.exe http://127.0.0.1:8000/workspaces/<workspace_id>/documents/<document_id>/chunks
  ```

- **Delete Document & Associated Chunks:**
  ```powershell
  curl.exe -X DELETE http://127.0.0.1:8000/workspaces/<workspace_id>/documents/<document_id>
  ```

### Vector Similarity Search API (pgvector)

Milestone 6 adds workspace-scoped semantic vector search using cosine similarity:

- **Endpoint:** `POST /workspaces/{workspace_id}/search`
- **Request Body:**
  ```json
  {
    "query": "vector indexing and cosine similarity",
    "top_k": 5,
    "score_threshold": 0.0
  }
  ```
- **PowerShell Example (Invoke-RestMethod):**
  ```powershell
  $body = @{
      query = "vector indexing and cosine similarity"
      top_k = 5
      score_threshold = 0.2
  } | ConvertTo-Json

  $response = Invoke-RestMethod -Uri "http://127.0.0.1:8000/workspaces/<workspace_id>/search" `
      -Method Post `
      -ContentType "application/json" `
      -Body $body

  $response.results | Format-Table document_name, similarity_score, chunk_index, content
  ```
- **cURL Example:**
  ```powershell
  curl.exe -X POST "http://127.0.0.1:8000/workspaces/<workspace_id>/search" `
    -H "Content-Type: application/json" `
    -d "{\"query\": \"neural networks\", \"top_k\": 3, \"score_threshold\": 0.1}"
  ```

### RAG Pipeline with Source Citations

Milestone 7 completes the end-to-end Retrieval-Augmented Generation pipeline with verifiable workspace-scoped citations:

```text
User Question
   │
   ▼
EmbeddingService.generate_embedding()  ──► Query Vector
   │
   ▼
VectorSearchService.search_similar_chunks()  ──► Top-K Workspace Chunks (pgvector)
   │
   ▼
RAGService.build_grounded_prompt()
   ├─► Context present: Strict anti-hallucination rules + [Source 1], [Source 2]...
   └─► No context: Honest fallback instruction (no speculation)
   │
   ▼
ChatService.complete()  ──► Grounded LLM Answer + Token Telemetry
   │
   ▼
RAGResponse (answer, sources[], model, usage, context_found)
```

- **Endpoint:** `POST /workspaces/{workspace_id}/rag`
- **Example Request Body:**
  ```json
  {
    "question": "How does vector indexing work in PostgreSQL?",
    "top_k": 5,
    "score_threshold": 0.2,
    "temperature": 0.2,
    "max_tokens": 1024
  }
  ```
- **Example Response Body (HTTP 200 OK):**
  ```json
  {
    "answer": "Vector indexing in PostgreSQL uses pgvector HNSW indexes for fast cosine similarity search [Source 1].",
    "sources": [
      {
        "chunk_id": "550e8400-e29b-41d4-a716-446655440000",
        "document_id": "123e4567-e89b-12d3-a456-426614174000",
        "document_name": "architecture_notes.md",
        "chunk_index": 2,
        "content": "PostgreSQL stores document embeddings via pgvector with HNSW cosine distance indexing.",
        "similarity_score": 0.89,
        "metadata_json": null
      }
    ],
    "model": "gpt-4o-mini",
    "usage": {
      "prompt_tokens": 240,
      "completion_tokens": 32,
      "total_tokens": 272
    },
    "context_found": true
  }
  ```
- **PowerShell Example (`Invoke-RestMethod`):**
  ```powershell
  $body = @{
      question = "How does vector indexing work in PostgreSQL?"
      top_k = 5
      score_threshold = 0.2
  } | ConvertTo-Json

  $response = Invoke-RestMethod -Uri "http://127.0.0.1:8000/workspaces/<workspace_id>/rag" `
      -Method Post `
      -ContentType "application/json" `
      -Body $body

  $response.answer
  $response.sources | Format-Table document_name, chunk_index, similarity_score
  ```

---

## 2. Frontend Setup & Run (Windows PowerShell)

### Installation

From the repository root:

```powershell
npm --prefix frontend install
```

### Configuration

Copy the example environment file:

```powershell
Copy-Item frontend\.env.example frontend\.env
```

`VITE_API_BASE_URL` defaults to `/api` which is forwarded by the Vite dev proxy to `http://127.0.0.1:8000`.

### Running Frontend Tests

Run Vitest unit and integration tests (16 tests, 100% mocked, 0 external calls):

```powershell
npm --prefix frontend test
```

### Building for Production

Compile TypeScript and build the production bundle:

```powershell
npm --prefix frontend run build
```

### Starting Frontend Dev Server

Launch the Vite development server (bound to `127.0.0.1:5173`):

```powershell
npm --prefix frontend run dev
```

Open your browser at `http://127.0.0.1:5173`.

---

## Verification Endpoints

1. **Direct Backend Health Check:**
   ```powershell
   Invoke-RestMethod -Uri http://127.0.0.1:8000/health -Method Get
   # Returns: {"status": "ok"}
   ```

2. **Frontend Dev Server Proxy Health Check:**
   ```powershell
   Invoke-RestMethod -Uri http://127.0.0.1:5173/api/health -Method Get
   # Returns: {"status": "ok"}
   ```
