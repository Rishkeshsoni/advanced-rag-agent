"""Application configuration and environment settings."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys
    openai_api_key: str = ""
    cohere_api_key: str = ""

    # Qdrant Vector Store
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    qdrant_local_path: str = "./data/qdrant_db"
    qdrant_collection_name: str = "advanced_rag_chunks"

    # Models
    openai_llm_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    cohere_rerank_model: str = "rerank-english-v3.0"

    # Parent-Child Chunking
    parent_chunk_size: int = 1000
    parent_chunk_overlap: int = 100
    child_chunk_size: int = 200
    child_chunk_overlap: int = 20

    # Hybrid Search & ReRank Compression
    hybrid_top_k: int = 20
    rerank_top_n: int = 5
    rerank_min_score: float = 0.25
    rrf_k: int = 60

    # Local Persistence Paths
    docstore_path: str = "./data/docstore/parents.json"
    mem0_storage_path: str = "./data/mem0_db"

    def ensure_directories(self) -> None:
        """Create local persistence directories if they do not exist."""
        Path(self.qdrant_local_path).mkdir(parents=True, exist_ok=True)
        Path(self.docstore_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.mem0_storage_path).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
