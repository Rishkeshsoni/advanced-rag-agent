"""Tests for Reciprocal Rank Fusion (RRF) and Parent-Document retrieval mapping."""

from pathlib import Path

from langchain_core.documents import Document

from app.retrieval.docstore import ParentDocumentStore
from app.retrieval.hybrid_retriever import (
    ParentChildHybridRetriever,
    reciprocal_rank_fusion,
)


def test_rrf_merges_dense_and_sparse_rankings_correctly() -> None:
    """Documents appearing in both dense and sparse results should rank highest via RRF."""
    dense_results = [
        Document(page_content="child A", metadata={"parent_id": "pA"}),
        Document(page_content="child B", metadata={"parent_id": "pB"}),
        Document(page_content="child C", metadata={"parent_id": "pC"}),
    ]
    sparse_results = [
        Document(page_content="child B", metadata={"parent_id": "pB"}),
        Document(page_content="child D", metadata={"parent_id": "pD"}),
        Document(page_content="child A", metadata={"parent_id": "pA"}),
    ]

    fused = reciprocal_rank_fusion([dense_results, sparse_results], k=60)
    fused_ids = [doc.metadata["parent_id"] for doc in fused]

    # pB (rank 2 + rank 1) > pA (rank 1 + rank 3) > pD (rank 2 only) > pC (rank 3 only)
    assert fused_ids == ["pB", "pA", "pD", "pC"]
    assert fused[0].metadata["rrf_score"] > fused[1].metadata["rrf_score"]
    assert fused[1].metadata["rrf_score"] > fused[2].metadata["rrf_score"]


def test_parent_child_hybrid_retriever_maps_and_deduplicates_parents(tmp_path: Path) -> None:
    """Matched child chunks must resolve to full parent documents and deduplicate by parent_id."""
    store = ParentDocumentStore(tmp_path / "parents.json")
    parent_1 = Document(
        page_content="Full parent context about Reciprocal Rank Fusion and hybrid search.",
        metadata={"parent_id": "p1", "source": "rag.md"},
    )
    parent_2 = Document(
        page_content="Full parent context about Cohere ReRank compression.",
        metadata={"parent_id": "p2", "source": "rerank.md"},
    )
    store.mset([("p1", parent_1), ("p2", parent_2)])

    def mock_dense(query: str, k: int):
        return [
            Document(page_content="child 1a", metadata={"parent_id": "p1"}),
            Document(page_content="child 2a", metadata={"parent_id": "p2"}),
        ]

    def mock_sparse(query: str, k: int):
        return [
            Document(page_content="child 1b", metadata={"parent_id": "p1"}),
        ]

    retriever = ParentChildHybridRetriever(
        dense_search_fn=mock_dense,
        sparse_search_fn=mock_sparse,
        parent_store=store,
        top_k=20,
        rrf_k=60,
    )

    results = retriever.invoke("hybrid search")

    assert len(results) == 2
    assert results[0].metadata["parent_id"] == "p1"
    assert results[0].page_content == parent_1.page_content
    assert results[1].metadata["parent_id"] == "p2"
    assert results[1].page_content == parent_2.page_content
