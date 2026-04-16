# PostgreSQL as a Vector Database

A learning project that demonstrates how to use PostgreSQL as a vector database using [pgvector](https://github.com/pgvector/pgvector), [LangChain](https://python.langchain.com/), and Google Gemini embeddings.

Text documents are embedded into 3072-dimensional vectors and stored in PostgreSQL. Queries are matched by **semantic meaning** rather than keywords — so *"What is the capital of France?"* retrieves *"The Eiffel Tower is located in Paris"* even though no words overlap.

## Stack

| Component | Technology |
|---|---|
| Vector store | PostgreSQL 18 + pgvector |
| Embeddings | Google Gemini (`gemini-embedding-001`) |
| Vector store abstraction | LangChain `PGVector` |
| DB driver | psycopg v3 |

## Prerequisites

- PostgreSQL 18 with the pgvector extension
- Python 3.12+
- A [Google AI Studio](https://aistudio.google.com) API key (free tier works)

Install the pgvector system package:
```bash
sudo apt install postgresql-18-pgvector
```

## Setup

**1. Clone and create a virtual environment**
```bash
git clone https://github.com/aniketangre/postgres-vdb.git
cd postgres-vdb
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Configure credentials**
```bash
cp .env.example .env
```
Edit `.env` with your Gemini API key and PostgreSQL password:
```
GEMINI_API_KEY=your_key_here
DB_NAME=vectordb
DB_USER=postgres
DB_PASSWORD=your_postgres_password
DB_HOST=localhost
DB_PORT=5432
```

To set or reset the PostgreSQL password:
```bash
sudo -u postgres psql -c "ALTER USER postgres PASSWORD 'yourpassword';"
```

**3. Run in order**
```bash
python setup_db.py       # one-time: creates the database and enables pgvector
python 01_ingest.py      # embeds 12 sample documents and stores them
python 02_search.py      # runs all 4 search modes
python 03_interactive.py # live search REPL
```

## Search modes

`02_search.py` demonstrates four ways to query the vector store:

| Mode | Method | When to use |
|---|---|---|
| Basic | `similarity_search` | Top-k most similar documents |
| With scores | `similarity_search_with_score` | When you need a confidence score (0–1) |
| Diverse | `max_marginal_relevance_search` | Avoid redundant results (ideal for RAG) |
| Filtered | `similarity_search(filter=...)` | Restrict by metadata (category, region, etc.) |

## Inspect the database

```bash
sudo -u postgres psql -d vectordb -c \
  "SELECT document, cmetadata FROM langchain_pg_embedding;"
```

LangChain creates two tables automatically:
- `langchain_pg_collection` — collection metadata
- `langchain_pg_embedding` — text, JSONB metadata, and vector per document

## Project structure

```
├── config.py           # DB connection string + GeminiEmbeddings class (shared)
├── setup_db.py         # One-time DB and extension setup
├── 01_ingest.py        # Load and embed sample documents
├── 02_search.py        # Four search mode demonstrations
├── 03_interactive.py   # Interactive search REPL
├── requirements.txt
└── .env.example
```

## Note on embeddings

`langchain-google-genai` v4.x is not used for embeddings. A custom `GeminiEmbeddings` class in `config.py` calls the `google-genai` SDK directly — this avoids an API version incompatibility in the LangChain wrapper. See `CLAUDE.md` for details.
