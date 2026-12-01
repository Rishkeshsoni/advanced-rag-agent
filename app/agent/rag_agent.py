"""Advanced RAG Agent orchestrating hybrid retrieval, Cohere ReRank, Mem0 memory, and LLM generation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.compression.reranker import CohereContextCompressor
from app.memory.semantic_memory import SemanticMemoryManager
from app.retrieval.hybrid_retriever import ParentChildHybridRetriever
from configs.settings import Settings


@dataclass
class TelemetryMetrics:
    """Execution latency telemetry in milliseconds."""

    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float


@dataclass
class AgentResult:
    """Structured output from AdvancedRAGAgent.run()."""

    response: str
    user_id: str
    session_id: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    memories_used: List[str] = field(default_factory=list)
    telemetry: TelemetryMetrics = field(
        default_factory=lambda: TelemetryMetrics(0.01, 0.01, 0.01, 0.03)
    )


class AdvancedRAGAgent:
    """End-to-end RAG agent with parent-document hybrid search, ReRank compression, and Mem0 memory."""

    def __init__(
        self,
        settings: Settings,
        retriever: ParentChildHybridRetriever,
        compressor: CohereContextCompressor,
        memory_manager: SemanticMemoryManager,
        llm: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.compressor = compressor
        self.memory_manager = memory_manager
        self._llm = llm

    def _get_llm(self) -> Any:
        if self._llm is None:
            self._llm = ChatOpenAI(
                model=self.settings.openai_llm_model,
                temperature=0.2,
                api_key=self.settings.openai_api_key or None,
            )
        return self._llm

    @staticmethod
    def _build_system_prompt(persona_block: str, contexts: List[Document]) -> str:
        if contexts:
            formatted_contexts = "\n\n".join(
                f"[Source {idx + 1} | {doc.metadata.get('source', 'unknown')}]:\n{doc.page_content}"
                for idx, doc in enumerate(contexts)
            )
        else:
            formatted_contexts = "No external knowledge base context matched this query."

        return (
            "You are an Advanced RAG Assistant.\n\n"
            f"### User Persona & Preferences\n{persona_block}\n\n"
            "### Retrieved & Re-Ranked Context\n"
            f"{formatted_contexts}\n\n"
            "Use the retrieved context when relevant to answer accurately. "
            "Always respect the user's persisted style, language, and brevity preferences."
        )

    def run(self, query: str, user_id: str, session_id: str) -> AgentResult:
        """Execute hybrid retrieval, Cohere ReRank, memory injection, LLM generation, and fact extraction."""
        total_start = time.perf_counter()

        # 1. Hybrid Dense + Sparse Parent-Document Retrieval
        retrieval_start = time.perf_counter()
        candidates = self.retriever.invoke(query)
        retrieval_latency_ms = round(max((time.perf_counter() - retrieval_start) * 1000.0, 0.01), 2)

        # 2. Cohere ReRank & Context Compression (top 20 -> top 5)
        compressed_docs, rerank_latency_ms = self.compressor.compress(query=query, candidates=candidates)

        # 3. Long-Term Semantic Memory Lookup & Persona Adaptation
        memories = self.memory_manager.search_memories(user_id=user_id, query=query)
        persona_block = self.memory_manager.format_persona_prompt(memories)
        system_prompt = self._build_system_prompt(persona_block, compressed_docs)

        # 4. LLM Generation
        gen_start = time.perf_counter()
        llm = self._get_llm()
        ai_message = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=query),
            ]
        )
        response_text = ai_message.content if hasattr(ai_message, "content") else str(ai_message)
        generation_latency_ms = round(max((time.perf_counter() - gen_start) * 1000.0, 0.01), 2)

        # 5. Extract & Persist New Semantic Facts from Interaction
        self.memory_manager.extract_and_save(
            user_id=user_id,
            session_id=session_id,
            user_message=query,
            assistant_message=response_text,
        )

        total_latency_ms = round(max((time.perf_counter() - total_start) * 1000.0, 0.01), 2)

        sources = [
            {
                "parent_id": doc.metadata.get("parent_id"),
                "source": doc.metadata.get("source", "unknown"),
                "relevance_score": doc.metadata.get("relevance_score"),
                "rrf_score": doc.metadata.get("rrf_score"),
                "snippet": doc.page_content[:200],
            }
            for doc in compressed_docs
        ]

        return AgentResult(
            response=response_text,
            user_id=user_id,
            session_id=session_id,
            sources=sources,
            memories_used=memories,
            telemetry=TelemetryMetrics(
                retrieval_latency_ms=retrieval_latency_ms,
                rerank_latency_ms=rerank_latency_ms,
                generation_latency_ms=generation_latency_ms,
                total_latency_ms=total_latency_ms,
            ),
        )
