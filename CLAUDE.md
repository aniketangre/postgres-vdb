# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

A learning project demonstrating PostgreSQL as a vector database using `pgvector`, LangChain's `PGVector` store, and Gemini embeddings. Scripts are numbered to reflect the intended run order.

## Environment

- Python 3.12 virtual environment at `.venv/`
- PostgreSQL 18 running locally on WSL2 Ubuntu (port 5432)
- `pgvector` system package: `postgresql-18-pgvector`
- Credentials in `.env` (copy from `.env.example`)

## Run order

```bash
python setup_db.py       # one-time: creates 'vectordb' DB + enables pgvector extension
python 01_ingest.py      # embeds 12 documents and loads them into PGVector
python 02_search.py      # demonstrates all 4 search modes
python 03_interactive.py # live REPL for querying the vector store
```

Re-running `01_ingest.py` is safe — it uses `pre_delete_collection=True` to wipe and reload.

## Inspect the database

```bash
sudo -u postgres psql -d vectordb -c "SELECT document, cmetadata FROM langchain_pg_embedding;"
```

LangChain creates two tables: `langchain_pg_collection` (collection metadata) and `langchain_pg_embedding` (text + JSONB metadata + vector).

## Architecture

### `config.py` — shared hub imported by all scripts

Exports three things:
- `CONN_STR` — `postgresql+psycopg://` URL built from `.env`; password is `quote_plus`-encoded to handle special characters
- `COLLECTION_NAME` — LangChain collection name (`"documents"`)
- `embeddings` — instance of `GeminiEmbeddings` (custom LangChain-compatible class)

### `GeminiEmbeddings` (defined in `config.py`)

A thin wrapper around `google.genai.Client` that implements LangChain's `Embeddings` interface (`embed_documents` / `embed_query`). It exists because `langchain-google-genai` v4.x hard-codes the `v1beta` endpoint which does not serve `gemini-embedding-001` — this class calls `v1beta` directly and works correctly.

- Model: `gemini-embedding-001` (3072 dimensions)
- `embed_documents` uses `task_type="RETRIEVAL_DOCUMENT"`
- `embed_query` uses `task_type="RETRIEVAL_QUERY"`

### Search modes in `02_search.py`

| Method | Returns | Use case |
|---|---|---|
| `similarity_search` | `[Document]` | Basic top-k retrieval |
| `similarity_search_with_score` | `[(Document, float)]` | When confidence score matters |
| `max_marginal_relevance_search` | `[Document]` | Diverse results (RAG context building) |
| `similarity_search(filter=...)` | `[Document]` | Scoped by JSONB metadata |

## Key gotchas

- `setup_db.py` uses psycopg keyword arguments (not a URL string) to avoid breakage when the password contains special characters like `@`.
- `langchain-google-genai` is **not** used — it is in `requirements.txt` as a transitive dependency only. Do not switch embeddings back to `GoogleGenerativeAIEmbeddings`.
- The available Gemini embedding model for this API key is `gemini-embedding-001` (not `text-embedding-004`). Verify available models with `client.models.list()` if the API key changes.
