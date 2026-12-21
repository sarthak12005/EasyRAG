"""Standalone FastAPI REST API server for EasyRAG."""

from __future__ import annotations

import hmac
import os
from typing import Any, Literal

from easy_rag.exceptions import ConfigurationError
from easy_rag.knowledge_base import AsyncKnowledgeBase
from easy_rag.server.playground import PLAYGROUND_HTML


def create_app(
    kb: AsyncKnowledgeBase | None = None,
    *,
    api_key: str | None = None,
    enable_playground: bool = True,
) -> Any:
    """Create a FastAPI application exposing versioned ``/v1/*`` EasyRAG endpoints.

    Requires ``fastapi`` (install with ``pip install 'easy-knowledge-rag[fastapi]'``).
    If ``api_key`` (or ``EASY_RAG_API_KEY``) is set, mutating and search endpoints
    require ``Authorization: Bearer <key>`` verified in constant time.
    """
    try:
        from fastapi import Depends, FastAPI, Header, HTTPException
        from fastapi import Path as FastAPIPath
        from fastapi.responses import HTMLResponse
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ConfigurationError(
            "REST API server requires 'fastapi'. "
            "Install it with: pip install 'easy-knowledge-rag[fastapi]'"
        ) from exc

    active_kb = kb or AsyncKnowledgeBase.from_env()
    expected_key = api_key if api_key is not None else os.getenv("EASY_RAG_API_KEY")

    def require_auth(authorization: str | None = Header(default=None)) -> None:
        if not expected_key:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer API key")
        provided = authorization[7:].strip()
        if not hmac.compare_digest(provided, expected_key):
            raise HTTPException(status_code=403, detail="Invalid API key")

    class IngestTextsRequest(BaseModel):
        texts: list[str] = Field(..., min_length=1, max_length=500)
        metadatas: list[dict[str, Any]] | None = None
        document_ids: list[str] | None = None

    class SearchRequest(BaseModel):
        query: str = Field(..., min_length=1, max_length=4000)
        top_k: int = Field(default=5, ge=1, le=100)
        mode: Literal["dense", "keyword", "hybrid"] = "dense"
        rerank: bool = False
        filters: dict[str, Any] | None = None
        score_threshold: float | None = None

    app = FastAPI(title="EasyRAG API Server", version="0.2.0")

    @app.get("/v1/health")
    async def health() -> dict[str, Any]:
        return await active_kb.ahealth_check()

    @app.get("/v1/stats", dependencies=[Depends(require_auth)])
    async def stats() -> dict[str, Any]:
        return await active_kb.astats()

    @app.get("/v1/documents", dependencies=[Depends(require_auth)])
    async def list_documents() -> dict[str, Any]:
        docs = [
            {
                "document_id": entry.document_id,
                "filename": entry.filename,
                "version": entry.version,
                "chunk_count": len(entry.chunk_ids),
                "indexed_at": entry.indexed_at.isoformat(),
                "updated_at": entry.updated_at.isoformat() if entry.updated_at else None,
            }
            for entry in active_kb.manifest.documents.values()
        ]
        return {"documents": docs, "count": len(docs)}

    @app.post("/v1/documents", dependencies=[Depends(require_auth)])
    async def ingest_documents(payload: IngestTextsRequest) -> dict[str, Any]:
        result = await active_kb.add_texts(
            payload.texts,
            metadatas=payload.metadatas,
            document_ids=payload.document_ids,
        )
        return result.model_dump(mode="json")

    @app.delete("/v1/documents/{document_id}", dependencies=[Depends(require_auth)])
    async def delete_document(
        document_id: str = FastAPIPath(..., min_length=1, max_length=256),
    ) -> dict[str, Any]:
        deleted = await active_kb.delete(document_id)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"deleted_chunks": deleted}

    @app.post("/v1/search", dependencies=[Depends(require_auth)])
    async def search(payload: SearchRequest) -> dict[str, Any]:
        hits = await active_kb.search(
            query=payload.query,
            top_k=payload.top_k,
            filters=payload.filters,
            score_threshold=payload.score_threshold,
            mode=payload.mode,
            rerank=payload.rerank,
        )
        return {"results": [h.model_dump(mode="json") for h in hits]}

    if enable_playground:
        @app.get("/playground", response_class=HTMLResponse)
        async def playground() -> str:
            return PLAYGROUND_HTML

    return app
