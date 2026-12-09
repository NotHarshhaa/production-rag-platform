"""Ingestion pipeline: persist uploads, extract text, chunk, embed, and index.

All operations accept an optional ``tenant_id``; when provided, documents
outside that tenant are invisible. Vector metadata carries ``tenant_id`` so
retrieval filtering enforces isolation at query time.
"""

import hashlib
import threading
import time
from dataclasses import dataclass

from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.core.logging import get_logger
from app.ingestion.chunking import chunk_document
from app.ingestion.loaders import detect_content_type, load_document
from app.observability.metrics import (
    DOCUMENTS_INDEXED,
    INGESTION_LATENCY,
)
from app.retrieval.vector_store import VectorRecord, VectorStore
from app.storage.database import DEFAULT_TENANT
from app.storage.repository import DocumentRepository

logger = get_logger(__name__)


class IngestionError(RuntimeError):
    """Raised when a document cannot be indexed."""


class DocumentNotFoundError(KeyError):
    """Raised when an operation references an unknown document id."""


class DuplicateDocumentError(RuntimeError):
    """Raised when replacing content would collide with another document."""


@dataclass
class IngestResult:
    document_id: str
    name: str
    status: str
    duplicate: bool


class IngestionPipeline:
    def __init__(
        self,
        repository: DocumentRepository,
        embeddings,
        vector_store: VectorStore,
        settings: Settings,
    ) -> None:
        self.repository = repository
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.settings = settings
        self._locks_guard = threading.Lock()
        self._doc_locks: dict[str, threading.Lock] = {}

    def _lock_for(self, document_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._doc_locks.get(document_id)
            if lock is None:
                lock = threading.Lock()
                self._doc_locks[document_id] = lock
            return lock

    def ingest(
        self,
        name: str,
        data: bytes,
        tenant_id: str = DEFAULT_TENANT,
        tags: dict[str, str] | None = None,
    ) -> tuple[str, bool]:
        """Persist an upload. Returns (document_id, is_duplicate).

        Duplicate detection is content-based and per tenant: a byte-identical
        file resolves to the existing document instead of creating a new row.
        """

        sha256 = hashlib.sha256(data).hexdigest()
        existing = self.repository.get_by_sha256(sha256, tenant_id)
        if existing is not None:
            logger.info(
                "Duplicate upload detected",
                extra={"file": name, "existing_document_id": existing.id},
            )
            return existing.id, True

        content_type = detect_content_type(name)
        try:
            document = self.repository.create(
                name=name,
                content_type=content_type,
                size_bytes=len(data),
                sha256=sha256,
                content=data,
                tenant_id=tenant_id,
                tags=tags,
            )
        except IntegrityError:
            existing = self.repository.get_by_sha256(sha256, tenant_id)
            if existing is not None:
                logger.info(
                    "Concurrent duplicate upload detected",
                    extra={"file": name, "existing_document_id": existing.id},
                )
                return existing.id, True
            raise
        logger.info(
            "Document stored",
            extra={"document_id": document.id, "file": name, "tenant": tenant_id},
        )
        return document.id, False

    def replace_document(
        self,
        document_id: str,
        name: str,
        data: bytes,
        tenant_id: str = DEFAULT_TENANT,
        tags: dict[str, str] | None = None,
    ) -> str:
        """Replace a document's content and re-index it. Returns the chunk count.

        Raises DuplicateDocumentError when the new content matches a different
        document in the same tenant (unique constraint on sha256 + tenant).
        """

        document = self.repository.get(document_id, tenant_id)
        if document is None:
            raise DocumentNotFoundError(document_id)

        sha256 = hashlib.sha256(data).hexdigest()
        conflicting = self.repository.get_by_sha256(sha256, tenant_id)
        if conflicting is not None and conflicting.id != document_id:
            raise DuplicateDocumentError(
                f"Content matches existing document {conflicting.id}"
            )

        content_type = detect_content_type(name)
        self.repository.replace_content(
            document_id,
            name=name,
            content_type=content_type,
            size_bytes=len(data),
            sha256=sha256,
            content=data,
            tags=tags,
        )
        logger.info("Document content replaced", extra={"document_id": document_id})
        return self.index_document(document_id)

    def index_document(self, document_id: str, tenant_id: str | None = None) -> int:
        """Index or re-index a stored document. Returns the chunk count.

        Re-indexing is idempotent: existing vectors for the document are
        replaced atomically from the client's point of view.
        """

        started = time.perf_counter()
        with self._lock_for(document_id):
            document = self.repository.get(document_id, tenant_id, include_content=True)
            if document is None:
                raise DocumentNotFoundError(document_id)

            try:
                loaded = load_document(document.name, document.content)
                chunks = chunk_document(
                    loaded, self.settings.chunk_size, self.settings.chunk_overlap
                )
                if not chunks:
                    raise IngestionError(
                        "No extractable text found; the document cannot be indexed"
                    )

                vectors = self.embeddings.embed_documents([chunk.text for chunk in chunks])
                self.vector_store.delete_document(document_id)
                doc_tags = {
                    f"tag_{k}": v for k, v in DocumentRepository.tags_of(document).items()
                }
                records = [
                    VectorRecord(
                        id=f"{document_id}:{chunk.index}",
                        vector=vector,
                        metadata={
                            "chunk_id": f"{document_id}:{chunk.index}",
                            "chunk_index": chunk.index,
                            "document_id": document_id,
                            "document_name": document.name,
                            "content_type": document.content_type,
                            "tenant_id": document.tenant_id,
                            "page": chunk.page,
                            "text": chunk.text,
                            **doc_tags,
                        },
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ]
                self.vector_store.add(records)
                self.repository.bump_corpus_revision()

                self.repository.update_status(
                    document_id, status="indexed", num_chunks=len(chunks)
                )
                duration = time.perf_counter() - started
                INGESTION_LATENCY.labels(operation="index").observe(duration)
                DOCUMENTS_INDEXED.labels(result="indexed").inc()
                logger.info(
                    "Document indexed",
                    extra={
                        "document_id": document_id,
                        "chunks": len(chunks),
                        "duration_ms": round(duration * 1000, 2),
                    },
                )
                return len(chunks)
            except IngestionError:
                self.repository.update_status(
                    document_id, status="failed", num_chunks=0, error="no extractable text"
                )
                DOCUMENTS_INDEXED.labels(result="failed").inc()
                raise
            except Exception as exc:
                self.repository.update_status(
                    document_id, status="failed", num_chunks=0, error=str(exc)
                )
                DOCUMENTS_INDEXED.labels(result="failed").inc()
                logger.exception("Indexing failed", extra={"document_id": document_id})
                raise IngestionError(f"Indexing failed: {exc}") from exc

    def delete_document(self, document_id: str, tenant_id: str | None = None) -> None:
        """Remove a document's vectors and metadata row."""

        with self._lock_for(document_id):
            document = self.repository.get(document_id, tenant_id)
            if document is None:
                raise DocumentNotFoundError(document_id)
            self.vector_store.delete_document(document_id)
            self.repository.bump_corpus_revision()
            self.repository.delete(document_id)
        logger.info("Document deleted", extra={"document_id": document_id})
