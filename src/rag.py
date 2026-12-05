"""RAG retrieval pipeline: query embedding, ChromaDB search, relevance filtering, and source formatting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.embeddings import EmbeddingProvider
from src.vector_store import ChromaVectorStore


@dataclass(slots=True)
class RetrievedSource:
    """Single retrieved medical knowledge item with relevance score and metadata."""

    record_id: str
    question: str
    answer: str
    focus: str
    source: str
    url: str
    qtype: str
    semantic_group: str
    similarity_score: float
    document_text: str
    title: str = ""

    def resolved_title(self) -> str:
        """Return document title, falling back to focus or question."""
        return (self.title or self.focus or self.question).strip()

    def supporting_excerpt(self, max_chars: int = 280) -> str:
        """Return a concise supporting excerpt from the retrieved passage."""
        text = (self.answer or "").strip()
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."

    def to_dict(self) -> dict[str, object]:
        """Serialize source metadata for API responses and UI rendering."""
        return {
            "record_id": self.record_id,
            "title": self.resolved_title(),
            "question": self.question,
            "answer": self.answer,
            "snippet": self.supporting_excerpt(),
            "focus": self.focus,
            "source": self.source,
            "url": self.url,
            "qtype": self.qtype,
            "semantic_group": self.semantic_group,
            "similarity_score": round(self.similarity_score, 4),
        }


@dataclass(slots=True)
class RAGResult:
    """Output of the retrieval stage before LLM response generation."""

    query: str
    sources: list[RetrievedSource] = field(default_factory=list)
    has_relevant_context: bool = False
    context_block: str = ""
    top_score: float = 0.0


class RAGPipeline:
    """Coordinates query embedding, vector retrieval, relevance checking, and context assembly."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedder: EmbeddingProvider,
        top_k: int = 5,
        relevance_threshold: float = 0.45,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold

    @staticmethod
    def distance_to_similarity(distance: float) -> float:
        """Convert Chroma cosine distance (0=identical, 2=opposite) to [0, 1] similarity."""
        similarity = 1.0 - float(distance)
        return max(0.0, min(1.0, similarity))

    @staticmethod
    def format_context_block(sources: list[RetrievedSource]) -> str:
        """Format retrieved MedQuAD passages into numbered citations for the LLM."""
        if not sources:
            return ""

        sections: list[str] = []
        for idx, src in enumerate(sources, start=1):
            header = f"[Source {idx}] Title: {src.resolved_title()} | Organization: {src.source or 'MedQuAD'}"
            if src.focus:
                header += f" | Topic: {src.focus}"
            if src.qtype:
                header += f" | Type: {src.qtype}"
            header += f" | Relevance: {src.similarity_score:.2f}"

            lines = [
                header,
                f"Matched Question: {src.question}",
                f"Reference Answer: {src.answer}",
            ]
            if src.url:
                lines.append(f"URL: {src.url}")
            sections.append("\n".join(lines))

        return "\n\n---\n\n".join(sections)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        relevance_threshold: Optional[float] = None,
        qtype_filter: Optional[str] = None,
    ) -> RAGResult:
        """Retrieve relevant MedQuAD records for a user query."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must not be empty.")

        k = top_k if top_k is not None else self.top_k
        threshold = (
            relevance_threshold
            if relevance_threshold is not None
            else self.relevance_threshold
        )

        query_embedding = self.embedder.embed_query(cleaned_query)
        where = {"qtype": qtype_filter.lower()} if qtype_filter else None
        raw = self.vector_store.query(query_embedding=query_embedding, top_k=k, where=where)

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        candidates: list[RetrievedSource] = []
        top_score = 0.0
        for rec_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
            score = self.distance_to_similarity(dist)
            top_score = max(top_score, score)
            if score < threshold:
                continue

            meta = meta or {}
            candidates.append(
                RetrievedSource(
                    record_id=str(meta.get("record_id") or rec_id),
                    question=str(meta.get("question") or ""),
                    answer=str(meta.get("answer") or ""),
                    focus=str(meta.get("focus") or ""),
                    source=str(meta.get("source") or "MedQuAD"),
                    url=str(meta.get("url") or ""),
                    qtype=str(meta.get("qtype") or "general"),
                    semantic_group=str(meta.get("semantic_group") or ""),
                    similarity_score=score,
                    document_text=str(doc_text or ""),
                    title=str(meta.get("title") or meta.get("focus") or ""),
                )
            )

        candidates.sort(key=lambda item: item.similarity_score, reverse=True)
        context_block = self.format_context_block(candidates)

        return RAGResult(
            query=cleaned_query,
            sources=candidates,
            has_relevant_context=len(candidates) > 0,
            context_block=context_block,
            top_score=round(top_score, 4),
        )
