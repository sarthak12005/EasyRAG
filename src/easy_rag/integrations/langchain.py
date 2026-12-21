"""LangChain-compatible retriever adapter for EasyRAG."""

from __future__ import annotations

from typing import Any, Literal

from easy_rag.knowledge_base import KnowledgeBase


class EasyRAGRetriever:
    """Lightweight retriever wrapping ``KnowledgeBase`` for LangChain-style pipelines.

    Returns ``langchain_core.documents.Document`` objects when ``langchain-core``
    is installed, or plain dicts with ``page_content`` and ``metadata`` otherwise.
    """

    def __init__(
        self,
        kb: KnowledgeBase,
        *,
        top_k: int = 5,
        mode: Literal["dense", "keyword", "hybrid"] = "hybrid",
        rerank: bool = False,
        filters: dict[str, Any] | None = None,
    ) -> None:
        self.kb = kb
        self.top_k = top_k
        self.mode = mode
        self.rerank = rerank
        self.filters = filters

    def invoke(self, query: str) -> list[Any]:
        """Retrieve relevant documents for a query string."""
        hits = self.kb.search(
            query=query,
            top_k=self.top_k,
            filters=self.filters,
            mode=self.mode,
            rerank=self.rerank,
        )
        try:
            from langchain_core.documents import Document as LCDocument

            return [
                LCDocument(
                    page_content=h.text,
                    metadata={**h.metadata, "score": h.score, "document_id": h.document_id},
                )
                for h in hits
            ]
        except ImportError:
            return [
                {
                    "page_content": h.text,
                    "metadata": {**h.metadata, "score": h.score, "document_id": h.document_id},
                }
                for h in hits
            ]

    def get_relevant_documents(self, query: str) -> list[Any]:
        """Alias for compatibility with legacy LangChain retrievers."""
        return self.invoke(query)
