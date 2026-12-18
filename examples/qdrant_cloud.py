"""Environment-based Qdrant Cloud + OpenAI example."""

from easy_rag import KnowledgeBase


def main() -> None:
    # Set RAG_EMBEDDING_PROVIDER=openai, OPENAI_API_KEY=...,
    # RAG_VECTOR_DB=qdrant, QDRANT_URL=..., QDRANT_API_KEY=..., RAG_COLLECTION=company_documents
    kb = KnowledgeBase.from_env()
    kb.add("./documents/")

    results = kb.search("Explain the payment process", top_k=5)
    for res in results:
        print(res.score, res.metadata.get("filename"), res.text[:120])


if __name__ == "__main__":
    main()
