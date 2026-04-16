"""
Step 3: Interactive REPL — type any sentence and get the top-3 most similar
documents from PostgreSQL. Optionally filter by category.

Available categories in the demo data:
  geography | technology | science | nature
"""

from langchain_postgres import PGVector
from config import CONN_STR, COLLECTION_NAME, embeddings

CATEGORIES = {"geography", "technology", "science", "nature"}


def print_results(results_with_scores: list) -> None:
    if not results_with_scores:
        print("  (no results)\n")
        return
    for i, (doc, score) in enumerate(results_with_scores, 1):
        print(f"  {i}. [{score:.4f}]  {doc.page_content}")
        print(f"           {doc.metadata}")
    print()


def main():
    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=CONN_STR,
        use_jsonb=True,
    )
    print("Connected to PostgreSQL vector DB.")
    print(f"Filter by category (optional): {', '.join(sorted(CATEGORIES))}")
    print("Press Ctrl+C to quit.\n")

    while True:
        try:
            query = input("Query: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not query:
            continue

        cat = input(f"Category filter (leave blank for none): ").strip().lower()
        search_filter = {"category": cat} if cat in CATEGORIES else None

        if cat and cat not in CATEGORIES:
            print(f"  Unknown category '{cat}', searching without filter.\n")

        print()
        results = vectorstore.similarity_search_with_score(
            query,
            k=3,
            filter=search_filter,
        )
        print_results(results)


if __name__ == "__main__":
    main()
