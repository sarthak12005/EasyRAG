"""Portable local storage (.knowledge) example."""

from easy_rag import KnowledgeBase


def main() -> None:
    kb = KnowledgeBase()
    kb.add("./documents/")
    kb.save("./storage/company.knowledge")

    reloaded = KnowledgeBase.load("./storage/company.knowledge")
    results = reloaded.search("What is the refund policy?", top_k=5)
    for res in results:
        print(res.score, res.text[:120])


if __name__ == "__main__":
    main()
