"""
Step 2: Explore the four main search modes that LangChain PGVector exposes.

  A) similarity_search            — top-k most similar documents
  B) similarity_search_with_score — same, but includes cosine similarity score
  C) max_marginal_relevance_search (MMR) — balances relevance with diversity
  D) similarity_search + filter   — restrict results by metadata

All four embed your query with Gemini and hit PostgreSQL in one round-trip.
"""

from langchain_postgres import PGVector
from config import CONN_STR, COLLECTION_NAME, embeddings

# Re-attach to the existing collection (no data is deleted here)
vectorstore = PGVector(
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
    connection=CONN_STR,
    use_jsonb=True,
)

DIVIDER = "=" * 60


# ── A) Basic similarity search ────────────────────────────────────────────────
print(f"\n{DIVIDER}")
print("A) similarity_search  (top-3, no scores)")
print(DIVIDER)
query = "How do neural networks work?"
results = vectorstore.similarity_search(query, k=3)
print(f"Query: {query}\n")
for i, doc in enumerate(results, 1):
    print(f"  {i}. {doc.page_content}")
    print(f"     metadata: {doc.metadata}")


# ── B) Similarity search with score ──────────────────────────────────────────
print(f"\n{DIVIDER}")
print("B) similarity_search_with_score  (cosine similarity, higher = more similar)")
print(DIVIDER)
query = "Tell me about databases and SQL."
results = vectorstore.similarity_search_with_score(query, k=3)
print(f"Query: {query}\n")
for i, (doc, score) in enumerate(results, 1):
    print(f"  {i}. [{score:.4f}]  {doc.page_content}")


# ── C) MMR — Maximal Marginal Relevance ───────────────────────────────────────
# fetch_k candidates are retrieved, then MMR re-ranks them to maximise
# both relevance to the query AND diversity among the returned documents.
# Useful when you don't want all results to say the same thing.
print(f"\n{DIVIDER}")
print("C) max_marginal_relevance_search  (relevant AND diverse)")
print(DIVIDER)
query = "European cities and landmarks"
results = vectorstore.max_marginal_relevance_search(query, k=3, fetch_k=8)
print(f"Query: {query}\n")
for i, doc in enumerate(results, 1):
    print(f"  {i}. {doc.page_content}")
    print(f"     metadata: {doc.metadata}")


# ── D) Filtered search ────────────────────────────────────────────────────────
# Only documents whose metadata matches the filter are considered.
# The filter dict uses exact-match by default.
print(f"\n{DIVIDER}")
print("D) similarity_search with metadata filter  (category = 'technology')")
print(DIVIDER)
query = "programming and software"
results = vectorstore.similarity_search(
    query,
    k=3,
    filter={"category": "technology"},
)
print(f"Query: {query}\n")
for i, doc in enumerate(results, 1):
    print(f"  {i}. {doc.page_content}")
    print(f"     metadata: {doc.metadata}")

print(f"\n{DIVIDER}")
print("Run 03_interactive.py for a live query REPL.")
print(DIVIDER)
