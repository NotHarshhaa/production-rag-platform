# API & CLI Usage Guide

This guide covers authentication, document ingestion, retrieval modes, streaming, server-side conversations, and the CLI scripts.

---

## 1. Authentication & Multi-Tenancy

When `AUTH_ENABLED=true`, all endpoints except `/health` and `/metrics` require an API key sent via either:

- `X-API-Key: <your-key>`
- `Authorization: Bearer <your-key>`

Keys are configured in `API_KEYS` as comma-separated `key:tenant[:quota_per_minute]` entries:

```dotenv
AUTH_ENABLED=true
API_KEYS=sk-team-a:acme:60,sk-team-b:globex
ADMIN_KEYS=sk-team-a
```

- **Tenant isolation:** Every document, vector chunk, and conversation is scoped to the key's `tenant` server-side. Tenants cannot see or query each other's data.
- **Per-key quotas:** The optional third segment (`:60`) caps requests per minute for that key and returns `429 Too Many Requests` with `Retry-After: 60` when exceeded.
- **Admin endpoints:** `POST /maintenance/retention` requires a key listed in `ADMIN_KEYS` when auth is enabled (`403 Forbidden` otherwise).

---

## 2. Document Lifecycle

Supported formats: `.pdf`, `.txt`, `.md`, `.markdown` (configurable via `ALLOWED_EXTENSIONS`, max `MAX_UPLOAD_SIZE_MB`).

### Upload & Index

```bash
# Upload and index immediately
curl -F "file=@samples/deployment.md" \
  "http://localhost:8000/documents/upload?auto_index=true"
```

- **Sync mode (`INGESTION_MODE=sync`):** Returns `201 Created` with `"status": "indexed"`.
- **Background mode (`INGESTION_MODE=background`):** Returns `202 Accepted` with `"status": "uploaded"`. Poll `GET /documents/{id}` until `status` becomes `indexed` or `failed`.
- **Deduplication:** Uploading byte-identical content within the same tenant returns the existing document with `"duplicate": true`.

### Inspect, Update, Download, Delete

```bash
# List documents
curl http://localhost:8000/documents

# Inspect metadata
curl http://localhost:8000/documents/<document_id>

# Inspect indexed chunks and page numbers
curl http://localhost:8000/documents/<document_id>/chunks

# Retrieve extracted full raw text
curl http://localhost:8000/documents/<document_id>/raw

# Download original uploaded file
curl -OJ http://localhost:8000/documents/<document_id>/download

# Replace content and re-index in place
curl -X PUT -F "file=@updated.md" http://localhost:8000/documents/<document_id>

# Delete document and its vectors
curl -X DELETE http://localhost:8000/documents/<document_id>
```

---

## 3. Querying & Retrieval Modes

### Standard Query (`POST /query`)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does the deployment pipeline validate changes?",
    "top_k": 5,
    "mode": "hybrid",
    "include_citations": true,
    "include_chunks": true
  }'
```

**Supported `mode` values:**
- `"hybrid"` *(default when `HYBRID_RETRIEVAL=true`)*: Combines dense vector similarity and BM25 keyword search using Reciprocal Rank Fusion (RRF).
- `"semantic"`: Dense vector similarity only.
- `"agentic"`: Decomposes compound questions into focused sub-queries, retrieves each independently, and fuses results with RRF.

You can also restrict search to specific documents with `"document_ids": ["doc_id_1", "doc_id_2"]`.

### Retrieval Preview (`POST /retrieval/preview`)

Inspect vector scores, BM25 scores, fused chunks, and agentic sub-queries without calling the LLM:

```bash
curl -X POST http://localhost:8000/retrieval/preview \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does deployment work and how does rollback work?",
    "mode": "agentic",
    "top_k": 5
  }'
```

### Streaming Responses (`POST /query/stream`)

Returns `text/event-stream` Server-Sent Events (SSE) in order:
1. `event: retrieval` — retrieved chunks and metadata
2. `event: delta` — incremental text tokens (`{"text": "..."}`)
3. `event: done` — final answer, resolved citations, `groundedness_score`, `insufficient_context`, and `latency_ms` (or `event: error` on LLM failure)

```bash
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "How does deployment work?"}'
```

---

## 4. Server-Side Conversations

Persist multi-turn chat sessions per tenant instead of resending full message history:

```bash
# 1. Create a conversation
CONV=$(curl -s -X POST http://localhost:8000/conversations \
  -H "Content-Type: application/json" \
  -d '{"title": "Deployment Q&A"}' | python -c "import sys,json;print(json.load(sys.stdin)['id'])")

# 2. Ask a question within the conversation
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"How does deployment work?\", \"conversation_id\": \"$CONV\"}"

# 3. Follow up using stored context
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What happens if it fails?\", \"conversation_id\": \"$CONV\"}"

# 4. List, inspect, rename, or delete
curl http://localhost:8000/conversations
curl http://localhost:8000/conversations/$CONV
curl -X PATCH http://localhost:8000/conversations/$CONV \
  -H "Content-Type: application/json" -d '{"title": "CI/CD Pipeline"}'
curl -X DELETE http://localhost:8000/conversations/$CONV
```

---

## 5. Retention & Maintenance

When `RETENTION_DAYS > 0`, documents whose `updated_at` timestamp is older than `RETENTION_DAYS` are automatically deleted by the background sweeper. Re-indexing or replacing a document resets its age.

Trigger a retention sweep on demand (requires `ADMIN_KEYS` when auth is enabled):

```bash
curl -X POST http://localhost:8000/maintenance/retention \
  -H "X-API-Key: sk-team-a"
```

---

## 6. CLI Scripts

```bash
# Ingest a file or directory into the configured database + vector store
python scripts/ingest_documents.py samples/

# Ask a question from the command line
python scripts/query.py "How does the deployment pipeline validate changes?"
```
