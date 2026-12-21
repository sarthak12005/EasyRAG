# Changelog

All notable changes to this project will be documented in this file.

## [0.3.0] - 2026-12-21

### Added
- **Full `asyncio` Parity**: `AsyncKnowledgeBase` now supports non-blocking `add`, `add_texts`, `sync`, `search`, `delete`, `save`, `load`, `astats`, `ahealth_check`, `export_records`, `import_records`, and `migrate_to`, with lock-safe concurrent collection initialization (`asyncio.Lock`) and thread-offloaded file discovery/chunking.
- **Phase 3 – Advanced Document Processing**: `XLSXLoader`, `PPTXLoader`, optional `ImageOCRLoader`, optional `DoclingLoader`, `PDFLoader` page-by-page streaming (`iter_load`) and OCR fallback (`ocr_enabled=True`), document versioning (`version`, `previous_checksum`, `updated_at`), and cross-path content deduplication (`duplicate_policy="skip" | "allow"`).
- **Phase 4 – Advanced Retrieval, Evaluation & Observability**: Pure-Python `BM25Index`, `reciprocal_rank_fusion()` (RRF), `mode="dense" | "keyword" | "hybrid"` search, optional `CrossEncoderReranker` (`rerank=True`), `RAGEvaluator` (`Recall@K`, `Precision@K`, `MRR`, `NDCG@K`, `p50`/`p95` latency, `compare()`), and `RAGMonitor` with `InMemorySink`, `JSONLSink`, and `CallbackSink`.
- **Phase 5 – Developer Integrations, REST API & Playground**: `easy-rag serve` CLI, standalone FastAPI `/v1/*` server with optional constant-time Bearer auth, built-in `/playground` web UI, `create_flask_blueprint()`, `EasyRAGRetriever` (LangChain-compatible), HMAC-SHA256 `WebhookDispatcher`, and `Dockerfile`.

## [0.2.0] - 2026-12-19

### Added
- `health_check()` on `KnowledgeBase` and `AsyncKnowledgeBase` reporting vector-store connectivity and embedding metadata without exposing secrets.
- `export_records()`, `import_records()`, and `migrate_to()` for moving indexed vectors between vector stores with optional re-embedding and dimension checks.
- `Retry-After` header support on embedding provider retries and sanitized final error messages.
- Opt-in Docker Compose integration test harness (`docker-compose.integration.yml` and `pytest -m integration_live`).

### Fixed
- Resolved `sentence-transformers` `get_embedding_dimension()` deprecation warning with backward-compatible fallback.

## [0.1.0] - 2026-12-18

### Added
- Initial release of `easy-rag` Python SDK (`KnowledgeBase` and `AsyncKnowledgeBase`).
- Document loaders for PDF (PyMuPDF, preserving page numbers), DOCX, TXT, Markdown, HTML, CSV, and JSON.
- Chunking strategies: `recursive`, `fixed`, `paragraph`, `sentence`, and `semantic`.
- Local-first default using `sentence-transformers` and `LocalVectorStore` (NumPy cosine similarity).
- Cloud embedding providers: `OpenAIEmbeddingProvider` and `GeminiEmbeddingProvider`.
- Vector store adapters: `LocalVectorStore`, `QdrantVectorStore`, `ChromaVectorStore`, and `PgVectorStore`.
- Safe, versioned SQLite-backed `.knowledge` portable storage (`kb.save()` / `KnowledgeBase.load()`).
- Incremental ingestion with SHA-256 checksums and directory synchronization (`kb.sync()`).
- Optional FastAPI router integration (`create_rag_router`).
- Comprehensive unit and integration test suite with `pytest`, `ruff`, `mypy`, and GitHub Actions CI.
