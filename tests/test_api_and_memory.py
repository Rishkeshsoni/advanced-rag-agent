"""Tests for FastAPI endpoints, latency telemetry, and multi-session semantic memory adaptation."""

from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.agent.rag_agent import AdvancedRAGAgent
from app.compression.reranker import CohereContextCompressor
from app.main import AppContainer, create_app
from app.memory.semantic_memory import SemanticMemoryManager
from app.retrieval.docstore import ParentDocumentStore
from app.retrieval.hybrid_retriever import ParentChildHybridRetriever
from configs.settings import Settings


class InMemoryFakeMem0:
    """In-memory mock of Mem0 Memory client for deterministic multi-session tests."""

    def __init__(self) -> None:
        self.store: Dict[str, List[Dict[str, Any]]] = {}

    def add(self, messages: List[Dict[str, str]], user_id: str, metadata: Dict[str, Any] | None = None):
        user_facts = self.store.setdefault(user_id, [])
        for msg in messages:
            text = msg.get("content", "")
            if "python" in text.lower() and "brief" in text.lower():
                user_facts.append(
                    {
                        "id": f"mem-{len(user_facts) + 1}",
                        "memory": "Works in Python and prefers brief, code-only responses.",
                        "metadata": metadata or {},
                    }
                )
        return {"results": user_facts}

    def get_all(self, user_id: str):
        return {"results": list(self.store.get(user_id, []))}

    def search(self, query: str, user_id: str, limit: int = 5):
        return {"results": list(self.store.get(user_id, []))[:limit]}


class FakePersonaLLM:
    """Mock LLM that adapts output based on injected persona system prompt."""

    def invoke(self, messages: List[Any]) -> AIMessage:
        system_content = messages[0].content
        human_content = messages[1].content

        if "Python" in system_content and "code-only" in system_content and "merge sort" in human_content.lower():
            return AIMessage(
                content=(
                    "```python\n"
                    "def merge_sort(arr):\n"
                    "    if len(arr) <= 1:\n"
                    "        return arr\n"
                    "    mid = len(arr) // 2\n"
                    "    left = merge_sort(arr[:mid])\n"
                    "    right = merge_sort(arr[mid:])\n"
                    "    return sorted(left + right)\n"
                    "```"
                )
            )
        return AIMessage(content="Preference noted. I will tailor future responses accordingly.")


class FakeCohereCompressor:
    def compress_documents(self, documents, query):
        return [
            Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "relevance_score": 0.88},
            )
            for doc in documents[:5]
        ]


def _build_test_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        openai_api_key="test-openai-key",
        cohere_api_key="test-cohere-key",
        qdrant_local_path=str(tmp_path / "qdrant"),
        docstore_path=str(tmp_path / "docstore" / "parents.json"),
        mem0_storage_path=str(tmp_path / "mem0"),
    )
    container = object.__new__(AppContainer)
    container.settings = settings
    container.ingestor = None
    store = ParentDocumentStore(settings.docstore_path)
    store.mset([("p1", Document(page_content="Python merge sort reference.", metadata={"parent_id": "p1", "source": "algo.md"}))])

    retriever = ParentChildHybridRetriever(
        dense_search_fn=lambda q, k: [Document(page_content="merge sort", metadata={"parent_id": "p1"})],
        sparse_search_fn=lambda q, k: [Document(page_content="merge sort", metadata={"parent_id": "p1"})],
        parent_store=store,
        top_k=20,
        rrf_k=60,
    )
    compressor = CohereContextCompressor(settings=settings, compressor=FakeCohereCompressor())
    memory_manager = SemanticMemoryManager(settings=settings, memory_client=InMemoryFakeMem0())

    container.parent_store = store
    container.retriever = retriever
    container.compressor = compressor
    container.memory_manager = memory_manager
    container.agent = AdvancedRAGAgent(
        settings=settings,
        retriever=retriever,
        compressor=compressor,
        memory_manager=memory_manager,
        llm=FakePersonaLLM(),
    )

    app = create_app(container=container)
    return TestClient(app)


def test_chat_endpoint_returns_valid_telemetry(tmp_path: Path) -> None:
    """Verify /api/chat returns all required positive latency telemetry fields."""
    client = _build_test_client(tmp_path)
    resp = client.post(
        "/api/chat",
        json={
            "query": "Explain hybrid search",
            "user_id": "usr_1",
            "session_id": "sess_1",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    telemetry = data["telemetry"]
    assert telemetry["retrieval_latency_ms"] > 0
    assert telemetry["rerank_latency_ms"] > 0
    assert telemetry["generation_latency_ms"] > 0
    assert telemetry["total_latency_ms"] > 0


def test_multi_session_memory_persona_adaptation(tmp_path: Path) -> None:
    """Verify fact extraction in session 1 adapts LLM output in session 2."""
    client = _build_test_client(tmp_path)

    # Step 1: Send preference in session 1
    r1 = client.post(
        "/api/chat",
        json={
            "query": "Hello! I work in Python and prefer brief, code-only responses.",
            "user_id": "usr_99",
            "session_id": "sess_a",
        },
    )
    assert r1.status_code == 200

    # Step 2: Check /api/users/usr_99/memories
    mem_resp = client.get("/api/users/usr_99/memories")
    assert mem_resp.status_code == 200
    mem_data = mem_resp.json()
    assert mem_data["count"] >= 1
    assert any("python" in m["memory"].lower() for m in mem_data["memories"])

    # Step 3: New session adapts response to code-only Python
    r2 = client.post(
        "/api/chat",
        json={
            "query": "Write a quick merge sort routine.",
            "user_id": "usr_99",
            "session_id": "sess_b",
        },
    )
    assert r2.status_code == 200
    r2_data = r2.json()
    assert "```python" in r2_data["response"]
    assert "def merge_sort" in r2_data["response"]
    assert len(r2_data["memories_used"]) >= 1
