# Changelog

All notable changes to this project will be documented in this file.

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
