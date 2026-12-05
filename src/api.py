"""FastAPI backend exposing Onco-Neuro RAG chat, ingestion, stats, and health endpoints."""

from __future__ import annotations

import inspect
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.dataset import process_medquad_directory, save_records_jsonl
from src.embeddings import BAAIEmbedder, EmbeddingProvider, create_embedder
from src.language import prepare_retrieval_query
from src.llm import (
    MEDICAL_DISCLAIMER,
    LLMConfigurationError,
    LLMProvider,
    LLMServiceError,
    create_llm_client,
)
from src.rag import RAGPipeline, RetrievedSource
from src.safety import UNSUPPORTED_MEDICAL_MESSAGES, detect_emergency, validate_and_screen_input
from src.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class HistoryMessage(BaseModel):
    """Single conversational turn from the client."""

    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    """Request payload for the /chat endpoint."""

    message: str = Field(..., min_length=1, max_length=2000)
    history: list[HistoryMessage] = Field(default_factory=list)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    relevance_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    qtype_filter: Optional[str] = Field(default=None, max_length=64)
    language: Optional[str] = Field(default="auto", max_length=32)


class SourceResponse(BaseModel):
    """Serialized retrieved medical source returned alongside an answer."""

    record_id: str
    title: str = ""
    question: str
    answer: str
    snippet: str = ""
    focus: str
    source: str
    url: str
    qtype: str
    semantic_group: str
    similarity_score: float


class ChatResponse(BaseModel):
    """Response payload for /chat."""

    answer: str
    sources: list[SourceResponse]
    has_relevant_context: bool
    top_score: float
    model: str
    disclaimer: str = MEDICAL_DISCLAIMER
    detected_language: str = "english"
    response_type: str = "medical_answer"
    is_emergency: bool = False
    emergency_category: Optional[str] = None


class IngestRequest(BaseModel):
    """Request payload to trigger dataset ingestion."""

    input_dir: Optional[str] = None
    use_sample: bool = False
    max_records: Optional[int] = Field(default=None, ge=1)
    reset: bool = False


class IngestResponse(BaseModel):
    """Response payload after dataset ingestion."""

    indexed_count: int
    total_collection_count: int
    source_dir: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    collection_name: str
    indexed_documents: int
    embedding_model: str
    claude_model: str
    claude_configured: bool


class StatsResponse(BaseModel):
    """Vector store and RAG configuration statistics."""

    collection_name: str
    indexed_documents: int
    embedding_model: str
    rag_top_k: int
    rag_relevance_threshold: float
    claude_model: str


def _no_context_reply(indexed_count: int, language: str = "english") -> str:
    """Build a safe, non-hallucinating fallback message when retrieval yields no matches."""
    if indexed_count == 0:
        return (
            "The Onco-Neuro medical knowledge base is currently empty (0 indexed documents). "
            "Please run the ingestion pipeline first so I can answer using verified medical sources."
        )
    return UNSUPPORTED_MEDICAL_MESSAGES.get(language, UNSUPPORTED_MEDICAL_MESSAGES["english"])


def _append_verified_citations(answer: str, sources: list[RetrievedSource]) -> str:
    """Ensure every evidence-based answer includes verified source references and URLs."""
    if not sources or "sources:" in answer.lower():
        return answer

    seen_keys: set[tuple[str, str, str]] = set()
    lines: list[str] = ["", "**Sources:**"]
    for src in sources:
        title = src.resolved_title()
        org = src.source or "MedQuAD"
        url = (src.url or "").strip()
        dedup_key = (org, title, url)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        if url:
            lines.append(f"- **{org}** — {title} ({url})")
        else:
            lines.append(f"- **{org}** — {title}")

    return f"{answer.rstrip()}\n" + "\n".join(lines)


def _call_llm(
    llm: LLMProvider,
    query: str,
    context_block: str,
    history: list[dict[str, str]],
    response_language: str,
) -> str:
    """Invoke LLM provider while preserving compatibility with minimal test doubles."""
    params = inspect.signature(llm.generate_answer).parameters
    if "response_language" in params:
        return llm.generate_answer(
            query=query,
            context_block=context_block,
            history=history,
            response_language=response_language,
        )
    return llm.generate_answer(
        query=query,
        context_block=context_block,
        history=history,
    )


def create_app(
    settings: Optional[Settings] = None,
    embedder: Optional[EmbeddingProvider] = None,
    vector_store: Optional[ChromaVectorStore] = None,
    rag_pipeline: Optional[RAGPipeline] = None,
    llm_client: Optional[LLMProvider] = None,
) -> FastAPI:
    """Create and configure the FastAPI application with optional injected dependencies."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        logging.basicConfig(
            level=getattr(logging, cfg.log_level.upper(), logging.INFO),
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        active_embedder = embedder or create_embedder(
            backend=cfg.embedding_backend,
            model_name=cfg.embedding_model_name,
            device=cfg.embedding_device,
            batch_size=cfg.embedding_batch_size,
        )
        active_store = vector_store or ChromaVectorStore(
            persist_dir=cfg.chroma_persist_dir,
            collection_name=cfg.chroma_collection_name,
        )
        active_rag = rag_pipeline or RAGPipeline(
            vector_store=active_store,
            embedder=active_embedder,
            top_k=cfg.rag_top_k,
            relevance_threshold=cfg.rag_relevance_threshold,
        )
        active_llm = llm_client or create_llm_client(cfg)

        app_instance.state.settings = cfg
        app_instance.state.embedder = active_embedder
        app_instance.state.vector_store = active_store
        app_instance.state.rag = active_rag
        app_instance.state.llm = active_llm
        logger.info(
            "Onco-Neuro RAG API ready | collection=%s | docs=%d | llm=%s",
            cfg.chroma_collection_name,
            active_store.count(),
            active_llm.model,
        )
        yield

    application = FastAPI(
        title="Onco-Neuro Assistant RAG API",
        description=(
            "Bilingual (English, Urdu, Roman Urdu) medical RAG API focused on Cancer & Oncology, "
            "Neurological Disorders, and Mental & Brain Health."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request) -> HealthResponse:
        store: ChromaVectorStore = request.app.state.vector_store
        llm: LLMProvider = request.app.state.llm
        app_cfg: Settings = request.app.state.settings
        configured = llm.is_configured() if hasattr(llm, "is_configured") else True
        return HealthResponse(
            status="ok",
            collection_name=store.collection_name,
            indexed_documents=store.count(),
            embedding_model=app_cfg.embedding_model_name,
            claude_model=llm.model,
            claude_configured=configured,
        )

    @application.get("/stats", response_model=StatsResponse, tags=["System"])
    def stats(request: Request) -> StatsResponse:
        store: ChromaVectorStore = request.app.state.vector_store
        rag: RAGPipeline = request.app.state.rag
        llm: LLMProvider = request.app.state.llm
        app_cfg: Settings = request.app.state.settings
        return StatsResponse(
            collection_name=store.collection_name,
            indexed_documents=store.count(),
            embedding_model=app_cfg.embedding_model_name,
            rag_top_k=rag.top_k,
            rag_relevance_threshold=rag.relevance_threshold,
            claude_model=llm.model,
        )

    @application.post("/chat", response_model=ChatResponse, tags=["RAG"])
    def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        rag: RAGPipeline = request.app.state.rag
        store: ChromaVectorStore = request.app.state.vector_store
        llm: LLMProvider = request.app.state.llm

        # Step 1 & 2 & 3: Input Validation -> Language Handling -> Emergency Risk Detection
        safety = validate_and_screen_input(
            payload.message,
            preferred_language=payload.language,
        )
        if safety.action in {"greeting", "farewell", "irrelevant"}:
            return ChatResponse(
                answer=safety.response,
                sources=[],
                has_relevant_context=False,
                top_score=0.0,
                model=llm.model,
                disclaimer="",
                detected_language=safety.detected_language,
                response_type=safety.action,
                is_emergency=False,
            )

        if safety.action == "emergency":
            return ChatResponse(
                answer=safety.response,
                sources=[],
                has_relevant_context=False,
                top_score=0.0,
                model=llm.model,
                detected_language=safety.detected_language,
                response_type="emergency",
                is_emergency=True,
                emergency_category=safety.emergency_category,
            )

        # Cross-lingual retrieval preparation (Urdu / Roman Urdu -> English search terms)
        translator = llm if hasattr(llm, "translate_query_to_english") else None
        retrieval_query = prepare_retrieval_query(
            payload.message,
            detected_language=safety.detected_language,
            translator=translator,
        )

        # Re-run emergency detection on translated English query for non-English inputs.
        if safety.detected_language != "english":
            translated_emergency = detect_emergency(
                payload.message,
                detected_language=safety.detected_language,
                translated_english_text=retrieval_query,
            )
            if translated_emergency is not None:
                return ChatResponse(
                    answer=translated_emergency.response,
                    sources=[],
                    has_relevant_context=False,
                    top_score=0.0,
                    model=llm.model,
                    detected_language=safety.detected_language,
                    response_type="emergency",
                    is_emergency=True,
                    emergency_category=translated_emergency.emergency_category,
                )

        # Step 4: ChromaDB Semantic Retrieval
        try:
            rag_result = rag.retrieve(
                query=retrieval_query,
                top_k=payload.top_k,
                relevance_threshold=payload.relevance_threshold,
                qtype_filter=payload.qtype_filter,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        # Step 5: Unsupported / Insufficient Evidence Gate
        if not rag_result.has_relevant_context:
            return ChatResponse(
                answer=_no_context_reply(store.count(), language=safety.detected_language),
                sources=[],
                has_relevant_context=False,
                top_score=rag_result.top_score,
                model=llm.model,
                detected_language=safety.detected_language,
                response_type="unsupported",
                is_emergency=False,
            )

        # Step 6: Evidence-Based Answer Generation
        history_dicts = [{"role": msg.role, "content": msg.content} for msg in payload.history]
        try:
            answer = _call_llm(
                llm=llm,
                query=payload.message.strip(),
                context_block=rag_result.context_block,
                history=history_dicts,
                response_language=safety.detected_language,
            )
        except LLMConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except LLMServiceError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

        # Step 7: Verified Citations
        answer_with_citations = _append_verified_citations(answer, rag_result.sources)
        sources = [SourceResponse(**src.to_dict()) for src in rag_result.sources]
        return ChatResponse(
            answer=answer_with_citations,
            sources=sources,
            has_relevant_context=True,
            top_score=rag_result.top_score,
            model=llm.model,
            detected_language=safety.detected_language,
            response_type="medical_answer",
            is_emergency=False,
        )

    @application.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
    def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
        app_cfg: Settings = request.app.state.settings
        store: ChromaVectorStore = request.app.state.vector_store
        active_embedder: EmbeddingProvider = request.app.state.embedder

        if payload.input_dir:
            source_dir = Path(payload.input_dir)
        elif payload.use_sample:
            source_dir = app_cfg.sample_data_dir
        else:
            source_dir = app_cfg.medquad_data_dir

        try:
            records = process_medquad_directory(
                source_dir,
                deduplicate=True,
                max_records=payload.max_records,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        save_records_jsonl(records, app_cfg.processed_data_path)
        if payload.reset:
            store.reset_collection()

        indexed = store.upsert_records(
            records,
            embedder=active_embedder,
            batch_size=app_cfg.embedding_batch_size,
        )
        return IngestResponse(
            indexed_count=indexed,
            total_collection_count=store.count(),
            source_dir=str(source_dir),
        )

    return application


app = create_app()
