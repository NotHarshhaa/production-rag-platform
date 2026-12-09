# Setup & Configuration Guide

This guide covers running **Production RAG Platform** locally, configuring real LLM/embedding/vector providers, and deploying with Docker Compose or Kubernetes.

---

## 1. Local Development Setup

### Prerequisites

- Python **3.11+**
- Git
- Docker & Docker Compose (optional, for PostgreSQL, Qdrant, Prometheus, and Grafana)

### Install

```bash
git clone https://github.com/NotHarshhaa/production-rag-platform.git
cd production-rag-platform

python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

Optional extras:

```bash
# Local sentence-transformers embeddings & cross-encoder reranker
pip install -e ".[embeddings-local]"

# OpenTelemetry distributed tracing
pip install -e ".[otel]"
```

### Run Out of the Box

With no `.env` file or API keys, the platform runs using deterministic hashing embeddings, a local JSON vector store (`./data/vectors.json`), SQLite (`./data/rag.db`), and a stub extractive LLM:

```bash
# Start the API (includes Web UI at http://localhost:8000)
uvicorn app.main:app --reload
```

- **Web UI:** <http://localhost:8000>
- **Interactive API Docs (Swagger):** <http://localhost:8000/docs>
- **Health Check:** <http://localhost:8000/health>
- **Prometheus Metrics:** <http://localhost:8000/metrics>

---

## 2. Provider Configuration

Copy `.env.example` to `.env` and adjust settings as needed:

```bash
cp .env.example .env
```

### OpenAI or OpenAI-Compatible LLM (OpenAI, vLLM, Ollama, LM Studio)

```dotenv
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-...
LLM_BASE_URL=https://api.openai.com/v1   # or http://localhost:11434/v1 for Ollama
```

Optional cost tracking (per 1,000 tokens):

```dotenv
LLM_COST_PROMPT_PER_1K=0.00015
LLM_COST_COMPLETION_PER_1K=0.0006
```

### Semantic Embeddings

Choose one of:

- **Local (`sentence-transformers`)** — requires `pip install -e ".[embeddings-local]"`:
  ```dotenv
  EMBEDDING_PROVIDER=sentence-transformers
  EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
  ```
- **OpenAI-compatible `/embeddings` endpoint**:
  ```dotenv
  EMBEDDING_PROVIDER=openai
  EMBEDDING_MODEL=text-embedding-3-small
  LLM_API_KEY=sk-...
  LLM_BASE_URL=https://api.openai.com/v1
  ```

### Cross-Encoder Reranking

Requires `pip install -e ".[embeddings-local]"`:

```dotenv
RERANK_ENABLED=true
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

### Production Storage (PostgreSQL + Qdrant)

```dotenv
DATABASE_URL=postgresql://rag:rag@localhost:5432/ragdb
VECTOR_STORE=qdrant
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=rag_chunks
```

> **Note:** Changing `EMBEDDING_PROVIDER` or `EMBEDDING_DIMENSION` after indexing documents requires clearing/recreating the vector collection and re-indexing existing documents so vector dimensions match.

---

## 3. Environment Variable Reference

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | Environment name (`development`, `production`) |
| `CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `DATABASE_URL` | `sqlite:///./data/rag.db` | SQLAlchemy database URL (SQLite or PostgreSQL) |
| `VECTOR_STORE` | `local` | `local`, `inmemory`, or `qdrant` |
| `VECTOR_STORE_PATH` | `./data/vectors.json` | File path when `VECTOR_STORE=local` |
| `QDRANT_URL` | `None` | Qdrant server URL (required for `qdrant`) |
| `QDRANT_API_KEY` | `None` | Optional Qdrant API key |
| `QDRANT_COLLECTION` | `rag_chunks` | Qdrant collection name |
| `EMBEDDING_PROVIDER` | `hashing` | `hashing`, `sentence-transformers`, or `openai` |
| `EMBEDDING_MODEL` | `""` | Model identifier for `sentence-transformers` or `openai` |
| `EMBEDDING_DIMENSION` | `384` | Dimension for `hashing` embeddings |
| `CHUNK_SIZE` | `800` | Max characters per chunk (min `100`) |
| `CHUNK_OVERLAP` | `120` | Overlap characters carried between chunks |
| `RETRIEVAL_TOP_K` | `5` | Default number of chunks returned |
| `RETRIEVAL_CANDIDATE_K` | `20` | Candidate pool size before RRF fusion |
| `HYBRID_RETRIEVAL` | `true` | Combine BM25 + vector search via RRF |
| `MIN_RELEVANCE_SCORE` | `0.0` | Minimum vector similarity threshold |
| `AGENTIC_MAX_SUBQUERIES` | `3` | Max sub-queries for `mode="agentic"` |
| `RERANK_ENABLED` | `false` | Enable cross-encoder reranking |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model name |
| `LLM_PROVIDER` | `stub` | `stub` or `openai` |
| `LLM_MODEL` | `gpt-4o-mini` | Model name for `openai` provider |
| `LLM_API_KEY` | `None` | API key for LLM (and `openai` embeddings) |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible base URL |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature |
| `LLM_MAX_TOKENS` | `1024` | Max completion tokens |
| `LLM_TIMEOUT_SECONDS` | `60.0` | HTTP timeout for LLM/embedding requests |
| `LLM_MAX_RETRIES` | `2` | Retry attempts on transient LLM errors |
| `MAX_UPLOAD_SIZE_MB` | `25` | Max upload file size in MB |
| `ALLOWED_EXTENSIONS` | `pdf,txt,md` | Allowed file extensions |
| `AUTH_ENABLED` | `false` | Require API keys on endpoints |
| `API_KEYS` | `""` | Comma-separated `key:tenant[:quota_per_min]` entries |
| `DEFAULT_TENANT` | `public` | Tenant used when auth is disabled or omitted |
| `ADMIN_KEYS` | `""` | Comma-separated API keys allowed on `/maintenance/*` |
| `INGESTION_MODE` | `sync` | `sync` (blocking) or `background` (worker pool, returns `202`) |
| `INGESTION_WORKERS` | `2` | Thread pool size for `background` mode |
| `RETENTION_DAYS` | `0` | Auto-delete documents untouched for N days (`0` disables) |
| `RETENTION_SWEEP_INTERVAL_SECONDS` | `3600` | Interval between background retention sweeps (min `60`) |
| `CONVERSATION_MAX_TURNS` | `10` | Max past turns replayed from stored conversations (`0` = all) |
| `QUERY_CACHE_TTL_SECONDS` | `300` | TTL for query cache (`0` disables) |
| `RATE_LIMIT_PER_MINUTE` | `0` | Per-IP rate limit per minute (`0` disables) |
| `TRUST_PROXY_HEADERS` | `false` | Read client IP from `X-Forwarded-For` behind a proxy/ingress |
| `LOG_LEVEL` | `INFO` | Logging level |
| `LOG_JSON` | `false` | Emit structured JSON logs |
| `METRICS_ENABLED` | `true` | Expose Prometheus `/metrics` |
| `OTEL_ENABLED` | `false` | Enable OpenTelemetry tracing |
| `OTEL_ENDPOINT` | `None` | OTLP gRPC endpoint |

---

## 4. Docker Compose Deployment

Start the full stack (API, PostgreSQL, Qdrant, Prometheus, Grafana):

```bash
docker compose up --build
```

Services started:

| Service | URL | Notes |
|---|---|---|
| API & Web UI | <http://localhost:8000> | Uses PostgreSQL + Qdrant |
| Qdrant | <http://localhost:6333> | Vector database |
| Prometheus | <http://localhost:9090> | Scrapes `api:8000/metrics` |
| Grafana | <http://localhost:3000> | Login `admin` / `admin`; pre-provisioned **RAG Platform Overview** dashboard |

Pass custom provider settings via environment variables:

```bash
LLM_PROVIDER=openai LLM_MODEL=gpt-4o-mini LLM_API_KEY=sk-... docker compose up --build
```

---

## 5. Kubernetes Deployment

Manifests for multi-replica deployment live in [`deploy/kubernetes/`](../deploy/kubernetes/README.md), including:

- `namespace.yaml`, `configmap.yaml`, `secret.yaml`
- `postgres.yaml` and `qdrant.yaml` StatefulSets
- `api.yaml` (Deployment with 2 replicas + HPA up to 6 pods)
- `ingress.yaml` (nginx ingress configured for SSE streaming)

See [`deploy/kubernetes/README.md`](../deploy/kubernetes/README.md) for deployment commands.
