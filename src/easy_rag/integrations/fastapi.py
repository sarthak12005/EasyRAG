"""FastAPI router integration for EasyRAG."""

from __future__ import annotations

from typing import Any, Literal

from easy_rag.exceptions import ConfigurationError
from easy_rag.knowledge_base import AsyncKnowledgeBase


def create_rag_router(kb: AsyncKnowledgeBase, prefix: str = "/rag") -> Any:
    """Create a FastAPI APIRouter exposing search, stats, and delete endpoints.

    Requires ``fastapi`` (install with ``pip install 'easy-knowledge-rag[fastapi]'``).
    """
    try:
        from fastapi import APIRouter, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ConfigurationError(
            "FastAPI integration requires 'fastapi'. "
            "Install it with: pip install 'easy-knowledge-rag[fastapi]'"
        ) from exc

    class SearchRequest(BaseModel):
        query: str = Field(..., min_length=1)
        top_k: int = Field(default=5, ge=1, le=100)
        mode: Literal["dense", "keyword", "hybrid"] = "dense"
        rerank: bool = False
        filters: dict[str, Any] | None = None
        score_threshold: float | None = None

    router = APIRouter(prefix=prefix, tags=["EasyRAG"])

    @router.post("/search")
    async def search_endpoint(payload: SearchRequest) -> dict[str, Any]:
        results = await kb.search(
            query=payload.query,
            top_k=payload.top_k,
            filters=payload.filters,
            score_threshold=payload.score_threshold,
            mode=payload.mode,
            rerank=payload.rerank,
        )
        return {"results": [r.model_dump() for r in results]}

    @router.delete("/documents/{document_id}")
    async def delete_endpoint(document_id: str) -> dict[str, Any]:
        deleted = await kb.delete(document_id)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"deleted_chunks": deleted}

    @router.get("/stats")
    async def stats_endpoint() -> dict[str, Any]:
        return await kb.astats()

    return router
