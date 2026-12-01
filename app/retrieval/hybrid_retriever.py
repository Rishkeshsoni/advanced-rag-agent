"""Hybrid Dense + Sparse Retriever with Reciprocal Rank Fusion and Parent-Document mapping."""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Dict, List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from app.retrieval.docstore import ParentDocumentStore


def _document_key(doc: Document, id_key: str = "parent_id") -> str:
    """Return a stable deduplication key for a Document."""
    if id_key in doc.metadata and doc.metadata[id_key]:
        return str(doc.metadata[id_key])
    if "doc_id" in doc.metadata and doc.metadata["doc_id"]:
        return str(doc.metadata["doc_id"])
    return hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()


def reciprocal_rank_fusion(
    ranked_lists: List[List[Document]],
    k: int = 60,
    top_n: Optional[int] = None,
    id_key: str = "parent_id",
) -> List[Document]:
    """Merge multiple ranked document lists using Reciprocal Rank Fusion (RRF).

    Score formula: sum(1 / (k + rank)) where rank is 1-indexed.
    """
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}

    for doc_list in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, doc in enumerate(doc_list, start=1):
            key = _document_key(doc, id_key=id_key)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)

            scores[key] = scores.get(key, 0.0) + (1.0 / (k + rank))
            if key not in doc_map:
                doc_map[key] = doc

    sorted_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)
    if top_n is not None:
        sorted_keys = sorted_keys[:top_n]

    fused: List[Document] = []
    for key in sorted_keys:
        base_doc = doc_map[key]
        metadata = dict(base_doc.metadata)
        metadata["rrf_score"] = round(scores[key], 6)
        fused.append(Document(page_content=base_doc.page_content, metadata=metadata))
    return fused


class ParentChildHybridRetriever(BaseRetriever):
    """Combines dense vector search and sparse BM25 search via RRF, mapping child hits to parent nodes."""

    dense_search_fn: Callable[[str, int], List[Document]]
    sparse_search_fn: Callable[[str, int], List[Document]]
    parent_store: ParentDocumentStore
    top_k: int = Field(default=20)
    rrf_k: int = Field(default=60)
    parent_id_key: str = Field(default="parent_id")

    model_config = {"arbitrary_types_allowed": True}

    def _map_children_to_parents(self, child_docs: List[Document]) -> List[Document]:
        """Resolve child chunks to their full parent documents while preserving rank order."""
        parents: List[Document] = []
        seen_parents: set[str] = set()

        for child in child_docs:
            parent_id = child.metadata.get(self.parent_id_key)
            if parent_id:
                if parent_id in seen_parents:
                    continue
                parent_doc = self.parent_store.get(str(parent_id))
                if parent_doc is not None:
                    seen_parents.add(str(parent_id))
                    merged_meta = dict(parent_doc.metadata)
                    merged_meta["matched_child_snippet"] = child.page_content[:120]
                    if "rrf_score" in child.metadata:
                        merged_meta["rrf_score"] = child.metadata["rrf_score"]
                    parents.append(
                        Document(
                            page_content=parent_doc.page_content,
                            metadata=merged_meta,
                        )
                    )
                    continue

            # Fallback if child has no parent mapping
            key = _document_key(child, id_key=self.parent_id_key)
            if key not in seen_parents:
                seen_parents.add(key)
                parents.append(child)

        return parents

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        """Run dense + sparse retrieval, fuse with RRF, and return top_k parent documents."""
        candidate_limit = max(self.top_k * 2, 20)
        dense_hits = self.dense_search_fn(query, candidate_limit)
        sparse_hits = self.sparse_search_fn(query, candidate_limit)

        fused_children = reciprocal_rank_fusion(
            [dense_hits, sparse_hits],
            k=self.rrf_k,
            id_key=self.parent_id_key,
        )
        parent_docs = self._map_children_to_parents(fused_children)
        return parent_docs[: self.top_k]
