# Contributing to EasyRAG

Thank you for contributing to EasyRAG!

## Development Setup

```bash
git clone https://github.com/easy-rag/easy-rag.git
cd easy-rag
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[local,dev]"
```

## Running Tests & Quality Checks

```bash
pytest
ruff check src tests
mypy src
```

## Architecture Guidelines

- Keep `src/easy_rag/core/` independent of third-party vector DB or embedding SDKs.
- Use lazy imports for optional provider packages (`openai`, `google-genai`, `qdrant-client`, `chromadb`, `psycopg`, `fastapi`).
- Never log or serialize API keys or raw document contents by default.
- Add unit and integration tests for every new loader, chunker, embedder, or vector store adapter.
