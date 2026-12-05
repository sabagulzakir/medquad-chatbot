"""Centralized application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings for dataset processing, RAG, API, and UI."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM API Configuration (Anthropic Claude + optional Google Gemini)
    llm_provider: str = Field(default="auto", description="auto | anthropic | gemini")
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    claude_model: str = Field(default="claude-sonnet-4-20250514")
    claude_max_tokens: int = Field(default=1024, ge=64, le=8192)
    claude_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    gemini_model: str = Field(default="gemini-3-flash-preview")

    # Paths
    medquad_data_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw" / "MedQuAD")
    sample_data_dir: Path = Field(default=PROJECT_ROOT / "data" / "sample")
    processed_data_path: Path = Field(
        default=PROJECT_ROOT / "data" / "processed" / "medquad_qa.jsonl"
    )
    chroma_persist_dir: Path = Field(default=PROJECT_ROOT / "data" / "chroma_db")
    chroma_collection_name: str = Field(default="medquad_qa")

    # Embedding model (BAAI BGE)
    embedding_model_name: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_batch_size: int = Field(default=64, ge=1, le=512)
    embedding_device: str = Field(default="cpu")
    embedding_backend: str = Field(
        default="sentence-transformers",
        description="sentence-transformers (torch) | onnx (lightweight, no torch)",
    )

    # RAG settings
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_relevance_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    rag_max_history_turns: int = Field(default=6, ge=0, le=20)

    # Server & client settings
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    backend_url: str = Field(default="http://127.0.0.1:8000")
    log_level: str = Field(default="INFO")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
