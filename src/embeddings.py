"""BAAI BGE embedding wrapper with normalized query and document encoding."""

from __future__ import annotations

import logging
from typing import Protocol, Sequence

logger = logging.getLogger(__name__)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers used by the vector store and RAG pipeline."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of passage texts."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        ...


class BAAIEmbedder:
    """Lazy-loading wrapper around SentenceTransformer for BAAI BGE models."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str = "cpu",
        batch_size: int = 64,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model = None

    @property
    def model(self):
        """Lazily load the SentenceTransformer model on first use."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s on device=%s", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def _format_query(self, query: str) -> str:
        """Apply the BGE retrieval instruction prefix for BAAI BGE models."""
        cleaned = query.strip()
        if "bge" in self.model_name.lower() and not cleaned.startswith(BGE_QUERY_INSTRUCTION):
            return f"{BGE_QUERY_INSTRUCTION}{cleaned}"
        return cleaned

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized embeddings for a sequence of document strings."""
        if not texts:
            return []

        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding for a user query."""
        formatted = self._format_query(query)
        vector = self.model.encode(
            formatted,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)
