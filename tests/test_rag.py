"""Tests for Phases 3 & 4: BAAI embedder formatting, ChromaDB storage, and RAG pipeline."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import pytest

from src.dataset import process_medquad_directory
from src.embeddings import BGE_QUERY_INSTRUCTION, BAAIEmbedder
from src.rag import RAGPipeline
from src.vector_store import ChromaVectorStore

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"

VOCAB = [
    "diabetes",
    "insulin",
    "glucose",
    "symptoms",
    "thirst",
    "prevent",
    "blood",
    "pressure",
    "hypertension",
    "arteries",
    "treated",
    "medications",
    "sodium",
]


class DeterministicKeywordEmbedder:
    """Offline deterministic embedder projecting keyword frequencies into unit vectors."""

    @staticmethod
    def _encode_one(text: str) -> list[float]:
        lowered = text.lower()
        vec = [float(lowered.count(term)) for term in VOCAB]
        # Small bias dimension so completely unseen texts still produce a valid unit vector.
        vec.append(0.05)
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


def test_bge_query_instruction_formatting():
    embedder = BAAIEmbedder(model_name="BAAI/bge-small-en-v1.5")
    formatted = embedder._format_query("What is diabetes?")
    assert formatted.startswith(BGE_QUERY_INSTRUCTION)
    assert formatted.endswith("What is diabetes?")

    non_bge = BAAIEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
    assert non_bge._format_query("What is diabetes?") == "What is diabetes?"


def test_chromadb_persistence_and_reset(tmp_path: Path):
    records = process_medquad_directory(SAMPLE_DIR)
    embedder = DeterministicKeywordEmbedder()
    chroma_dir = tmp_path / "chroma"

    store = ChromaVectorStore(persist_dir=chroma_dir, collection_name="test_medquad")
    upserted = store.upsert_records(records, embedder=embedder, batch_size=2)
    assert upserted == 5
    assert store.count() == 5

    # Re-open persisted collection from disk.
    reopened = ChromaVectorStore(persist_dir=chroma_dir, collection_name="test_medquad")
    assert reopened.count() == 5

    reopened.reset_collection()
    assert reopened.count() == 0


def test_rag_pipeline_retrieval_and_threshold_filtering():
    records = process_medquad_directory(SAMPLE_DIR)
    embedder = DeterministicKeywordEmbedder()
    store = ChromaVectorStore(persist_dir=None, collection_name="rag_test")
    store.upsert_records(records, embedder=embedder)

    rag = RAGPipeline(
        vector_store=store,
        embedder=embedder,
        top_k=3,
        relevance_threshold=0.5,
    )

    result = rag.retrieve("What are the symptoms of diabetes with thirst and glucose?")
    assert result.has_relevant_context is True
    assert len(result.sources) >= 1
    assert result.sources[0].focus == "Type 2 Diabetes"
    assert "[Source 1]" in result.context_block
    assert result.top_score >= 0.5

    # Question-type metadata filter
    treatment_only = rag.retrieve("high blood pressure medications", qtype_filter="treatment")
    assert all(src.qtype == "treatment" for src in treatment_only.sources)

    # Irrelevant query should be filtered out by the threshold
    irrelevant = rag.retrieve("quantum mechanics orbital angular momentum", relevance_threshold=0.8)
    assert irrelevant.has_relevant_context is False
    assert irrelevant.sources == []
    assert irrelevant.context_block == ""


def test_rag_empty_query_raises():
    store = ChromaVectorStore(persist_dir=None, collection_name="empty_test")
    rag = RAGPipeline(vector_store=store, embedder=DeterministicKeywordEmbedder())
    with pytest.raises(ValueError):
        rag.retrieve("   ")
