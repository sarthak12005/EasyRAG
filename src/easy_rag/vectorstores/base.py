"""Base vector store interface and record models."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from easy_rag.models.search_result import SearchResult


class CollectionConfig(BaseModel):
    """Configuration for creating or validating a vector collection."""

    name: str = "default"
    dimension: int = Field(gt=0)
    distance: Literal["cosine", "dot", "euclidean"] = "cosine"


class VectorRecord(BaseModel):
    """A vector record stored in a VectorStore."""

    id: str
    document_id: str
    text: str
    vector: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)


class VectorStore(ABC):
    """Abstract base class for vector database adapters."""

    @abstractmethod
    def create_collection(self, config: CollectionConfig) -> None:
        """Create or ensure the target collection exists with matching dimension."""

    @abstractmethod
    def upsert(self, records: list[VectorRecord]) -> None:
        """Insert or update vector records."""

    @abstractmethod
    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        """Perform similarity search and return ranked SearchResult items."""

    @abstractmethod
    def delete(self, ids: list[str]) -> int:
        """Delete records by their chunk/record IDs. Returns count deleted."""

    @abstractmethod
    def delete_by_document_id(self, document_id: str) -> int:
        """Delete all records belonging to a document ID. Returns count deleted."""

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored vector records."""

    def validate_connection(self) -> bool:
        """Verify that the vector store is reachable and ready."""
        return True

    async def acreate_collection(self, config: CollectionConfig) -> None:
        await asyncio.to_thread(self.create_collection, config)

    async def aupsert(self, records: list[VectorRecord]) -> None:
        await asyncio.to_thread(self.upsert, records)

    async def asearch(
        self,
        vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        return await asyncio.to_thread(self.search, vector, top_k, filters, score_threshold)

    async def adelete(self, ids: list[str]) -> int:
        return await asyncio.to_thread(self.delete, ids)

    async def adelete_by_document_id(self, document_id: str) -> int:
        return await asyncio.to_thread(self.delete_by_document_id, document_id)

    async def acount(self) -> int:
        return await asyncio.to_thread(self.count)

    async def avalidate_connection(self) -> bool:
        return await asyncio.to_thread(self.validate_connection)
