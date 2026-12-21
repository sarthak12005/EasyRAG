# EasyRAG

**Install once. Configure once. Ingest documents. Search knowledge.**

EasyRAG is an open-source, plug-and-play Python SDK that simplifies Retrieval-Augmented Generation (RAG) pipelines. Ingest PDFs, DOCX, TXT, Markdown, HTML, CSV, and JSON documents, generate local or cloud embeddings, store vectors locally or in cloud databases, and perform semantic search with just a few lines of Python.

---

## Why EasyRAG?

Building a production RAG pipeline usually requires wiring together file parsers, text splitters, checksum tracking, embedding APIs, vector database clients, and metadata filters. EasyRAG abstracts these repetitive operations behind a clean, LLM-independent SDK:

| Concern | Manual / Low-Level Setup | EasyRAG |
|---|---|---|
| Local prototyping | Spin up Docker or cloud vector DB | Zero-config `KnowledgeBase()` works out of the box |
| Document parsing | Separate parsers + page tracking | Unified loaders for PDF, DOCX, TXT, MD, HTML, CSV, JSON |
| Re-ingestion | Re-embeds unchanged files | SHA-256 checksum tracking skips unchanged documents |
| Persistence | Custom serialization | Safe, SQLite-backed `.knowledge` files (`save` / `load`) |
| Cloud migration | Rewrite ingestion & search code | Swap `vector_store="qdrant"` or `KnowledgeBase.from_env()` |
| LLM lock-in | Coupled to one LLM SDK | LLM-independent retrieval returning `SearchResult` objects |

---

## Key Features

- **Local-First Default**: Works out of the box with `sentence-transformers` and an in-process NumPy cosine-similarity store—no external database or API key required.
- **Portable `.knowledge` Files**: Save and reload your entire knowledge base (chunks, embeddings, manifest, config) as a single SQLite-backed file—no unsafe `pickle`.
- **Incremental Ingestion & Sync**: Tracks file SHA-256 checksums and deterministic chunk IDs so unchanged files are skipped, modified files replace only their own chunks, and `kb.sync()` cleans up deleted files.
- **Modular Document Loaders**: Built-in support for `.pdf` (preserving 1-indexed page numbers), `.docx`, `.txt`, `.md`, `.html`, `.csv`, and `.json`.
- **5 Chunking Strategies**: `recursive`, `fixed`, `paragraph`, `sentence`, and `semantic`.
- **Extensible Providers**: Local `sentence-transformers`, cloud `openai` and `gemini` embeddings; `local`, `qdrant`, `chroma`, `pgvector`, `pinecone`, `weaviate`, and `milvus` vector stores (plus custom adapter registration via `register_vector_store()`).
- **Async Ready**: Full `AsyncKnowledgeBase` for FastAPI and async Python applications, plus an optional `create_rag_router` helper.

---

## Installation

### From PyPI (once published)

```bash
# Core SDK (document loaders + local vector store)
pip install easy-knowledge-rag

# With local Sentence Transformers embeddings (recommended for local-first usage)
pip install "easy-knowledge-rag[local]"

# Optional cloud & database extras
pip install "easy-knowledge-rag[openai]"
pip install "easy-knowledge-rag[gemini]"
pip install "easy-knowledge-rag[qdrant]"
pip install "easy-knowledge-rag[chroma]"
pip install "easy-knowledge-rag[pgvector]"
pip install "easy-knowledge-rag[pinecone]"
pip install "easy-knowledge-rag[weaviate]"
pip install "easy-knowledge-rag[milvus]"
pip install "easy-knowledge-rag[fastapi]"

# Everything
pip install "easy-knowledge-rag[all]"
```

### Directly from GitHub

```bash
# Core SDK
pip install "git+https://github.com/sarthak12005/EasyRAG.git"

# With local Sentence Transformers embeddings
pip install "easy-knowledge-rag[local] @ git+https://github.com/sarthak12005/EasyRAG.git"
```

> **Note on model downloads & APIs:** Local mode (`sentence-transformers`) downloads the `all-MiniLM-L6-v2` weights from Hugging Face Hub on first use and processes all documents locally. Cloud providers (`openai`, `gemini`) send chunk text to their respective APIs and require API credentials.

---

## Quick Start

### 1. Zero-Configuration Local Usage

```python
from easy_rag import KnowledgeBase

kb = KnowledgeBase()

kb.add([
    "documents/company_policy.pdf",
    "documents/employee_handbook.docx",
    "documents/faq.txt",
])

results = kb.search("What is the company leave policy?", top_k=5)
for result in results:
    print(f"[{result.score:.3f}] {result.text}")
    print(result.metadata)
```

### 2. Environment-Based Configuration

```bash
RAG_EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=your_api_key

RAG_VECTOR_DB=qdrant
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key

RAG_COLLECTION=company_documents
```

```python
from easy_rag import KnowledgeBase

kb = KnowledgeBase.from_env()
kb.add("./documents/")
results = kb.search("Explain the payment process", top_k=5)
```

### 3. Metadata Filtering, Deletion, Sync & Portable Storage

```python
# Add with custom metadata
kb.add("./finance_docs/", metadata={"department": "finance"})

# Search with metadata filters
results = kb.search(
    query="What is the refund policy?",
    top_k=5,
    filters={"department": "finance"},
)

# Incremental directory sync (adds new, updates modified, removes deleted)
kb.sync("./documents/", delete_missing=True)

# Delete a document by document_id, filename, or stem
kb.delete("employee_handbook")

# Save & reload portable local knowledge base
kb.save("./storage/company.knowledge")
kb = KnowledgeBase.load("./storage/company.knowledge")
```

### 4. Async Usage (FastAPI / asyncio)

```python
from easy_rag import AsyncKnowledgeBase

kb = AsyncKnowledgeBase.from_env()
await kb.add("./documents/")
results = await kb.search("What is the company policy?", top_k=5)
```

---

## Supported Document Formats

| Format | Extensions | Notes |
|---|---|---|
| PDF | `.pdf` | Extracted via PyMuPDF (`fitz`); preserves 1-indexed `page` and `total_pages` |
| Word | `.docx` | Extracted via `python-docx` (paragraphs and tables) |
| Plain Text | `.txt` | Streaming UTF-8 / Latin-1 decoding |
| Markdown | `.md`, `.markdown` | Preserves structure and normalized breaks |
| HTML | `.html`, `.htm` | Extracted via BeautifulSoup; strips `<script>` and `<style>`, preserves `<title>` |
| CSV | `.csv` | Row-formatted text extraction |
| JSON | `.json` | Flattened key-path representation |
| Excel | `.xlsx`, `.xlsm` | Optional (`easy-knowledge-rag[office]`); read-only streaming preserving sheet names |
| PowerPoint | `.pptx` | Optional (`easy-knowledge-rag[office]`); preserves slide numbers, tables, and speaker notes |
| Images (OCR) | `.png`, `.jpg`, `.jpeg`, `.tiff` | Optional (`easy-knowledge-rag[ocr]`); enabled with `ocr_enabled=True` (also enables scanned PDF fallback) |
| Docling | `.pdf`, `.docx`, `.pptx`, `.html` | Optional `DoclingLoader` (`easy-knowledge-rag[docling]`) for Markdown table & layout extraction |

---

## Supported Vector Databases (7 Built-In + Custom)

Inspect available databases and what is installed in your environment at any time:

```python
from easy_rag import KnowledgeBase

for db in KnowledgeBase.available_vector_stores():
    print(db.name, "|", db.mode, "| installed:", db.installed, "| extra:", db.install_extra)
```

| Database (`RAG_VECTOR_DB`) | Mode | Install Extra | Score Semantics |
|---|---|---|---|
| `local` (default) | Local (NumPy + SQLite `.knowledge`) | Built-in | Cosine similarity `[-1.0, 1.0]` |
| `qdrant` | Local disk, in-memory, or Qdrant Cloud | `easy-knowledge-rag[qdrant]` | Cosine similarity `[-1.0, 1.0]` |
| `chroma` | Local ephemeral or persistent directory | `easy-knowledge-rag[chroma]` | `1.0 - cosine_distance` |
| `pgvector` | PostgreSQL + `pgvector` | `easy-knowledge-rag[pgvector]` | `1.0 - (embedding <=> query_vector)` |
| `pinecone` | Pinecone managed index (uses `collection_name` as namespace) | `easy-knowledge-rag[pinecone]` | Index metric score (higher is more similar) |
| `weaviate` | Local Docker or Weaviate Cloud | `easy-knowledge-rag[weaviate]` | `1.0 - distance` |
| `milvus` | Milvus Lite local file, server, or Zilliz Cloud | `easy-knowledge-rag[milvus]` | Cosine similarity |

Similarity scores are **not directly comparable across different vector databases**.

---

## Error Handling

All exceptions inherit from `EasyRAGError`:

- `ConfigurationError` — invalid settings or missing credentials/optional packages
- `DocumentLoadError` / `UnsupportedFileFormatError` — unreadable, corrupted, or unsupported files
- `ChunkingError` — invalid chunk size/overlap or unknown strategy
- `EmbeddingError` — embedding API or model failure or dimension mismatch
- `VectorStoreError` — vector DB connection, collection, or query failure
- `RetrievalError` — invalid search query or `top_k`
- `StorageError` — corrupted or incompatible `.knowledge` file
- `IndexingError` — invalid sync target directory

Batch `kb.add()` reports per-file failures in `result.failed_files` without aborting valid documents.

---

## Hybrid Search, Evaluation, Monitoring & REST API Server

```python
from easy_rag import KnowledgeBase, RAGEvaluator

kb = KnowledgeBase(monitoring=True, duplicate_policy="skip", ocr_enabled=False)
kb.add("./documents/")

# Hybrid BM25 + dense search (Reciprocal Rank Fusion)
hits = kb.search("ERR-4092 webhook signature", top_k=5, mode="hybrid")

# Offline retrieval evaluation
evaluator = RAGEvaluator(kb)
report = evaluator.evaluate("./evaluation_dataset.json", k_values=(1, 3, 5), mode="hybrid")
print(report.summary())

# Operational telemetry (never logs document contents or API keys)
print(kb.monitor.summary())
```

Run the standalone REST API server + built-in Playground UI:

```bash
pip install "easy-knowledge-rag[fastapi]"
easy-rag serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000/playground
```

---

## Roadmap

- Managed cloud sync connectors (S3, Google Drive, Notion, GitHub)
- Hosted workspaces, billing, and historical evaluation dashboards
- Enterprise multi-tenancy, RBAC, SSO, and audit logs

## Commercial & Custom RAG Services

Need help deploying EasyRAG in production, building custom document/OCR pipelines, or migrating large PDF collections? Open an issue or reach out via GitHub: https://github.com/sarthak12005/EasyRAG

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Licensed under the [MIT License](LICENSE).
