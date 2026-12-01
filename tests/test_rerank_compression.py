"""Tests for Cohere ReRank context compression and minimum relevance score filtering."""

from pathlib import Path
from typing import List, Sequence

from langchain_core.documents import Document

from app.compression.reranker import CohereContextCompressor, filter_by_relevance_score
from configs.settings import Settings


class MockCohereCompressor:
    """Mocks CohereRerank.compress_documents returning scored documents."""

    def __init__(self, scored_docs: List[Document]) -> None:
        self._scored_docs = scored_docs

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
    ) -> List[Document]:
        return list(self._scored_docs)


def test_filter_by_relevance_score_drops_low_scoring_chunks() -> None:
    """Chunks below min_score threshold must be dropped and results capped at top_n."""
    docs = [
        Document(page_content="doc1", metadata={"relevance_score": 0.91}),
        Document(page_content="doc2", metadata={"relevance_score": 0.12}),
        Document(page_content="doc3", metadata={"relevance_score": 0.64}),
        Document(page_content="doc4", metadata={"relevance_score": 0.24}),
        Document(page_content="doc5", metadata={"relevance_score": 0.50}),
    ]

    filtered = filter_by_relevance_score(docs, min_score=0.25, top_n=5)
    contents = [d.page_content for d in filtered]

    assert contents == ["doc1", "doc3", "doc5"]


def test_cohere_context_compressor_drops_below_threshold_and_tracks_latency(tmp_path: Path) -> None:
    """CohereContextCompressor should drop sub-threshold chunks and return positive latency."""
    settings = Settings(
        cohere_api_key="test-key",
        rerank_min_score=0.30,
        rerank_top_n=5,
        qdrant_local_path=str(tmp_path / "qdrant"),
        docstore_path=str(tmp_path / "docstore" / "parents.json"),
        mem0_storage_path=str(tmp_path / "mem0"),
    )

    candidates = [
        Document(page_content=f"candidate {i}", metadata={"parent_id": f"p{i}"})
        for i in range(20)
    ]

    mock_rerank_output = [
        Document(page_content="candidate 0", metadata={"parent_id": "p0", "relevance_score": 0.95}),
        Document(page_content="candidate 1", metadata={"parent_id": "p1", "relevance_score": 0.78}),
        Document(page_content="candidate 2", metadata={"parent_id": "p2", "relevance_score": 0.29}),
        Document(page_content="candidate 3", metadata={"parent_id": "p3", "relevance_score": 0.05}),
    ]

    compressor = CohereContextCompressor(
        settings=settings,
        compressor=MockCohereCompressor(mock_rerank_output),
    )

    compressed, latency_ms = compressor.compress(query="test query", candidates=candidates)

    assert len(compressed) == 2
    assert [d.metadata["parent_id"] for d in compressed] == ["p0", "p1"]
    assert latency_ms > 0
