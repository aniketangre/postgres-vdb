"""
Step 1: Embed documents and store them in PostgreSQL using LangChain PGVector.

Key concepts:
  - langchain_core.documents.Document  — wraps text + arbitrary metadata dict
  - PGVector.from_documents()          — embeds + inserts in one call
  - pre_delete_collection=True         — wipes old data so re-runs are safe
  - Metadata (category, source)        — stored as JSONB; used for filtering in 02_search.py
"""

from langchain_core.documents import Document
from langchain_postgres import PGVector

from config import CONN_STR, COLLECTION_NAME, embeddings

# ── Documents with metadata ───────────────────────────────────────────────────
# Each Document has:
#   page_content  — the text that gets embedded
#   metadata      — any dict; stored in Postgres, usable for filtered search
documents = [
    # geography
    Document(page_content="The Eiffel Tower is located in Paris, France.",
             metadata={"category": "geography", "region": "europe"}),
    Document(page_content="Berlin is the capital city of Germany.",
             metadata={"category": "geography", "region": "europe"}),
    Document(page_content="The Great Wall of China stretches over 21,000 kilometres.",
             metadata={"category": "geography", "region": "asia"}),

    # technology
    Document(page_content="Python is a popular programming language for data science.",
             metadata={"category": "technology", "topic": "programming"}),
    Document(page_content="PostgreSQL supports vector similarity search via pgvector.",
             metadata={"category": "technology", "topic": "database"}),
    Document(page_content="SQL stands for Structured Query Language.",
             metadata={"category": "technology", "topic": "database"}),

    # AI / machine learning
    Document(page_content="Machine learning models learn patterns from training data.",
             metadata={"category": "technology", "topic": "AI"}),
    Document(page_content="Neural networks are inspired by the human brain.",
             metadata={"category": "technology", "topic": "AI"}),

    # science
    Document(page_content="The speed of light is approximately 299,792 km/s.",
             metadata={"category": "science", "topic": "physics"}),
    Document(page_content="Photosynthesis converts sunlight into chemical energy in plants.",
             metadata={"category": "science", "topic": "biology"}),

    # nature
    Document(page_content="The Amazon rainforest produces 20% of the world's oxygen.",
             metadata={"category": "nature", "region": "south_america"}),
    Document(page_content="Coffee is one of the most traded commodities in the world.",
             metadata={"category": "nature", "topic": "food"}),
]

# ── Ingest ────────────────────────────────────────────────────────────────────
print(f"Sending {len(documents)} documents to Gemini for embedding...")

vectorstore = PGVector.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name=COLLECTION_NAME,
    connection=CONN_STR,
    pre_delete_collection=True,   # drop + recreate the collection on each run
    use_jsonb=True,               # store metadata as JSONB (enables filtering)
)

print(f"Ingested {len(documents)} documents into collection '{COLLECTION_NAME}'.")
print("Run 02_search.py next.")
