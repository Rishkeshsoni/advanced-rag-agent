"""FastAPI application entrypoint and dependency wiring."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from langchain_core.documents import Document

from app.agent.rag_agent import AdvancedRAGAgent
from app.compression.reranker import CohereContextCompressor
from app.memory.semantic_memory import SemanticMemoryManager
from app.retrieval.docstore import ParentDocumentStore
from app.retrieval.hybrid_retriever import ParentChildHybridRetriever
from app.retrieval.ingestion import DocumentIngestor
from app.schemas import (
    ChatRequest,
    ChatResponse,
    IngestRequest,
    IngestResponse,
    MemoryItemSchema,
    SourceSchema,
    TelemetrySchema,
    UserMemoriesResponse,
)
from configs.settings import Settings, get_settings


class AppContainer:
    """Holds singleton service instances for the FastAPI app lifecycle."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.parent_store = ParentDocumentStore(self.settings.docstore_path)
        self.ingestor = DocumentIngestor(self.settings, parent_store=self.parent_store)
        self.retriever = ParentChildHybridRetriever(
            dense_search_fn=self.ingestor.dense_search,
            sparse_search_fn=self.ingestor.sparse_search,
            parent_store=self.parent_store,
            top_k=self.settings.hybrid_top_k,
            rrf_k=self.settings.rrf_k,
        )
        self.compressor = CohereContextCompressor(self.settings)
        self.memory_manager = SemanticMemoryManager(self.settings)
        self.agent = AdvancedRAGAgent(
            settings=self.settings,
            retriever=self.retriever,
            compressor=self.compressor,
            memory_manager=self.memory_manager,
        )


def create_app(container: Optional[AppContainer] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    state_container = container or AppContainer()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        sample_dir = Path("data/sample_docs")
        if state_container.parent_store.count() == 0 and sample_dir.exists():
            state_container.ingestor.ingest_directory(sample_dir)
        yield

    application = FastAPI(
        title="Advanced RAG Agent with Context Compression & Semantic Memory",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.container = state_container

    def get_container() -> AppContainer:
        return application.state.container

    @application.get("/health")
    def health_check(svc: AppContainer = Depends(get_container)) -> dict:
        return {
            "status": "ok",
            "parents_indexed": svc.parent_store.count(),
        }

    @application.post("/api/chat", response_model=ChatResponse)
    def chat_endpoint(
        payload: ChatRequest,
        svc: AppContainer = Depends(get_container),
    ) -> ChatResponse:
        try:
            result = svc.agent.run(
                query=payload.query,
                user_id=payload.user_id,
                session_id=payload.session_id,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc

        return ChatResponse(
            response=result.response,
            user_id=result.user_id,
            session_id=result.session_id,
            sources=[SourceSchema(**src) for src in result.sources],
            memories_used=result.memories_used,
            telemetry=TelemetrySchema(
                retrieval_latency_ms=result.telemetry.retrieval_latency_ms,
                rerank_latency_ms=result.telemetry.rerank_latency_ms,
                generation_latency_ms=result.telemetry.generation_latency_ms,
                total_latency_ms=result.telemetry.total_latency_ms,
            ),
        )

    @application.get("/api/users/{user_id}/memories", response_model=UserMemoriesResponse)
    def get_user_memories(
        user_id: str,
        svc: AppContainer = Depends(get_container),
    ) -> UserMemoriesResponse:
        memories = svc.memory_manager.get_user_memories(user_id=user_id)
        return UserMemoriesResponse(
            user_id=user_id,
            count=len(memories),
            memories=[MemoryItemSchema(**m) for m in memories],
        )

    @application.post("/api/ingest", response_model=IngestResponse)
    def ingest_documents(
        payload: IngestRequest,
        svc: AppContainer = Depends(get_container),
    ) -> IngestResponse:
        docs = [
            Document(page_content=item.content, metadata={"source": item.source})
            for item in payload.documents
        ]
        stats = svc.ingestor.ingest_documents(docs)
        return IngestResponse(**stats)

    return application


app = create_app()
