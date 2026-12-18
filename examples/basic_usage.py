"""Zero-configuration local usage example."""

from easy_rag import KnowledgeBase


def main() -> None:
    kb = KnowledgeBase()
    kb.add(
        [
            "documents/company_policy.pdf",
            "documents/employee_handbook.docx",
            "documents/faq.txt",
        ]
    )

    results = kb.search("What is the company leave policy?", top_k=5)
    for result in results:
        print(f"[{result.score:.3f}] {result.text}")
        print(f"  metadata: {result.metadata}")


if __name__ == "__main__":
    main()
