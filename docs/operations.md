# Operations, Observability & Troubleshooting

This guide covers monitoring, multi-replica behavior, and common troubleshooting steps.

---

## 1. Health & Readiness

`GET /health` checks connectivity to both the relational database and the vector store, returning document and chunk counts:

- Returns `200 OK` with `"status": "ok"` when healthy.
- Returns `503 Service Unavailable` with `"status": "degraded"` if either the database or vector store is unreachable.

Use `/health` for Docker `HEALTHCHECK` and Kubernetes `livenessProbe` / `readinessProbe`.

---

## 2. Prometheus Metrics & Grafana

Prometheus metrics are exposed at `GET /metrics` (when `METRICS_ENABLED=true`). Unmatched routes (404s) are grouped under `route="unmatched"` to prevent label cardinality explosion.

| Metric | Type | Labels | Description |
|---|---|---|---|
| `rag_http_requests_total` | Counter | `method`, `route`, `status` | Total HTTP requests |
| `rag_http_request_latency_seconds` | Histogram | `method`, `route` | HTTP request latency |
| `rag_http_requests_in_progress` | Gauge | — | Active HTTP requests |
| `rag_retrieval_latency_seconds` | Histogram | — | Retrieval duration |
| `rag_retrieved_chunks` | Histogram | `mode` | Chunks returned per query |
| `rag_llm_latency_seconds` | Histogram | `provider` | LLM generation duration |
| `rag_llm_tokens_total` | Counter | `type` | `prompt` / `completion` tokens |
| `rag_llm_errors_total` | Counter | `provider` | LLM request/stream errors |
| `rag_llm_cost_usd_total` | Counter | — | Estimated LLM spend |
| `rag_query_cache_total` | Counter | `result` | `hit` / `miss` |
| `rag_ingestion_latency_seconds` | Histogram | `operation` | Indexing duration |
| `rag_documents_indexed_total` | Counter | `result` | `indexed` / `failed` |
| `rag_auth_quota_rejections_total` | Counter | — | Per-key quota `429` rejections |

When running with `docker compose up`, Grafana (<http://localhost:3000>, `admin`/`admin`) includes a pre-provisioned **RAG Platform Overview** dashboard.

---

## 3. OpenTelemetry Tracing

Install the `otel` extra and point `OTEL_ENDPOINT` at an OTLP gRPC collector:

```bash
pip install -e ".[otel]"
```

```dotenv
OTEL_ENABLED=true
OTEL_ENDPOINT=http://localhost:4317
```

---

## 4. Multi-Replica Deployment Notes

When running multiple API replicas (such as `deploy/kubernetes/api.yaml`):

- **Shared cache & BM25 invalidation:** Indexing or deleting a document increments a shared `corpus_revision` counter in PostgreSQL (`system_state` table). All pods detect the revision change and rebuild their BM25 index / invalidate their `QueryCache`.
- **Coordinated retention sweeps:** Pods claim a database lease (`retention_last_run` in `system_state`) before running `sweep_retention()`, preventing duplicate concurrent sweeps.
- **Reverse proxy IP detection:** Set `TRUST_PROXY_HEADERS=true` when running behind an ingress or load balancer so `RATE_LIMIT_PER_MINUTE` reads `X-Forwarded-For` instead of the proxy IP.
- **Per-process limits:** `SlidingWindowLimiter` (IP rate limits and per-key quotas) and `QueryCache` are in-memory per pod. If you need strict cluster-wide rate limits across pods, enforce them at the ingress/API gateway or back them with Redis.

---

## 5. Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `401 Unauthorized` | `AUTH_ENABLED=true` and missing/invalid key | Pass `X-API-Key` or `Authorization: Bearer` matching `API_KEYS` |
| `403 Forbidden` on `/maintenance/retention` | Key is valid but not in `ADMIN_KEYS` | Add the key to `ADMIN_KEYS` |
| `429 Too Many Requests` | IP rate limit or per-key quota exceeded | Wait for `Retry-After` (60s) or raise quota in `API_KEYS` / `RATE_LIMIT_PER_MINUTE` |
| `413 Payload Too Large` | File exceeds `MAX_UPLOAD_SIZE_MB` | Split the file or increase `MAX_UPLOAD_SIZE_MB` |
| `415 Unsupported Media Type` | File extension not in `ALLOWED_EXTENSIONS` | Convert to `.pdf`, `.txt`, or `.md` |
| `422` on indexing | PDF has no extractable text (e.g. scanned image) | Run OCR on the PDF before uploading |
| `502 Bad Gateway` on `/query` | Upstream LLM API error or timeout | Check `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_TIMEOUT_SECONDS` |
| `insufficient_context: true` | No chunks retrieved or `MIN_RELEVANCE_SCORE` too high | Verify documents are `indexed` (`GET /documents`), lower `MIN_RELEVANCE_SCORE`, or check embedding provider consistency |
| Qdrant dimension mismatch error | `EMBEDDING_PROVIDER` or `EMBEDDING_DIMENSION` changed on existing collection | Recreate the Qdrant collection and re-index documents |
