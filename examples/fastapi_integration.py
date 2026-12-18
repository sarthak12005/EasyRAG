"""FastAPI async integration example."""

from fastapi import FastAPI

from easy_rag import AsyncKnowledgeBase
from easy_rag.integrations import create_rag_router

app = FastAPI(title="EasyRAG API")
kb = AsyncKnowledgeBase.from_env()
app.include_router(create_rag_router(kb, prefix="/rag"))
