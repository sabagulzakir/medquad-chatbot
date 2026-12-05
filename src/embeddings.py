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


class OnnxBGEEmbedder(BAAIEmbedder):
    """Torch-free BGE embedder using the model's official ONNX export.

    Produces the same CLS-pooled, L2-normalized vectors as SentenceTransformer, at a
    fraction of the memory, which lets the app run on small free hosting tiers.
    """

    MAX_LENGTH = 512

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64, **_: object) -> None:
        super().__init__(model_name=model_name, device="cpu", batch_size=batch_size)
        self._session = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        logger.info("Loading ONNX embedding model %s", self.model_name)
        model_path = hf_hub_download(self.model_name, "onnx/model.onnx")
        tokenizer_path = hf_hub_download(self.model_name, "tokenizer.json")
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer.enable_truncation(max_length=self.MAX_LENGTH)
        self._tokenizer.enable_padding()
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        import numpy as np

        self._load()
        input_names = {i.name for i in self._session.get_inputs()}
        results: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            encodings = self._tokenizer.encode_batch(list(texts[start : start + self.batch_size]))
            feeds = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            }
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
            hidden = self._session.run(None, feeds)[0]
            cls = hidden[:, 0]
            if self.normalize_embeddings:
                cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)
            results.extend(cls.astype(float).tolist())
        return results

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts) if texts else []

    def embed_query(self, query: str) -> list[float]:
        return self._encode([self._format_query(query)])[0]


def create_embedder(backend: str, model_name: str, device: str = "cpu", batch_size: int = 64) -> BAAIEmbedder:
    """Build the embedder selected by EMBEDDING_BACKEND."""
    if backend.strip().lower() == "onnx":
        return OnnxBGEEmbedder(model_name=model_name, batch_size=batch_size)
    return BAAIEmbedder(model_name=model_name, device=device, batch_size=batch_size)
