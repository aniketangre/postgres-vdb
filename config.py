"""
Shared config: loads .env and exposes the DB connection string + a LangChain-
compatible embeddings object backed by the google-genai SDK (already installed
as a transitive dependency -- no extra packages needed).

We bypass langchain-google-genai entirely because its v4.x wrapper hard-codes
the v1beta API endpoint, which does not serve text-embedding-004.  Instead we
talk directly to the v1 endpoint via google.genai.Client.
"""

import os
from urllib.parse import quote_plus
from dotenv import load_dotenv

from google import genai
from google.genai.types import EmbedContentConfig, HttpOptions
from langchain_core.embeddings import Embeddings

load_dotenv()

# ── PostgreSQL connection string ──────────────────────────────────────────────
# quote_plus encodes special characters in the password (e.g. @, #, !)
_password = quote_plus(os.environ["DB_PASSWORD"])
CONN_STR = (
    f"postgresql+psycopg://{os.environ['DB_USER']}:{_password}"
    f"@{os.getenv('DB_HOST', 'localhost')}:{os.getenv('DB_PORT', '5432')}"
    f"/{os.environ['DB_NAME']}"
)

COLLECTION_NAME = "documents"

# ── Gemini embeddings (direct SDK, v1 endpoint) ───────────────────────────────
class GeminiEmbeddings(Embeddings):
    """
    LangChain-compatible embeddings using google-genai SDK.

    Implements the two methods LangChain requires:
      embed_documents(texts)  — called when inserting into the vector store
      embed_query(text)       — called when searching
    """

    def __init__(self, api_key: str, model: str = "gemini-embedding-001"):
        self._client = genai.Client(
            api_key=api_key,
            http_options=HttpOptions(api_version="v1beta"),
        )
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        response = self._client.models.embed_content(
            model=self._model,
            contents=texts,
            config=EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        return [e.values for e in response.embeddings]

    def embed_query(self, text: str) -> list[float]:
        response = self._client.models.embed_content(
            model=self._model,
            contents=[text],
            config=EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        return response.embeddings[0].values


embeddings = GeminiEmbeddings(api_key=os.environ["GEMINI_API_KEY"])
