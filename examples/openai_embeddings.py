"""Explicit OpenAI embeddings example."""

from easy_rag import KnowledgeBase


def main() -> None:
    kb = KnowledgeBase(
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        collection_name="openai_docs",
    )
    kb.add("./documents/")
    results = kb.search("How do I onboard new employees?", top_k=3)
    for res in results:
        print(res.score, res.text)


if __name__ == "__main__":
    main()
