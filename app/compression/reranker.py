"""Cohere ReRank context compression and score-threshold filtering."""

from __future__ import annotations

import time
from typing import Any, List, Optional, Sequence, Tuple

try:
    from langchain_classic.retrievers import ContextualCompressionRetriever
except ImportError:
    from langchain.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from configs.settings import Settings


def filter_by_relevance_score(
    documents: Sequence[Document],
    min_score: float = 0.25,
    top_n: int = 5,
) -> List[Document]:
    """Filter compressed documents below min_score and return at most top_n sorted by score."""
    filtered: List[Document] = []
    for doc in documents:
        score = doc.metadata.get("relevance_score")
        if score is None:
            continue
        if float(score) >= min_score:
            filtered.append(doc)

    filtered.sort(key=lambda d: float(d.metadata.get("relevance_score", 0.0)), reverse=True)
    return filtered[:top_n]


def build_compression_retriever(
    base_retriever: BaseRetriever,
    settings: Settings,
) -> ContextualCompressionRetriever:
    """Construct a LangChain ContextualCompressionRetriever backed by CohereRerank."""
    compressor = CohereRerank(
        model=settings.cohere_rerank_model,
        top_n=settings.rerank_top_n,
        cohere_api_key=settings.cohere_api_key or None,
    )
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )


class CohereContextCompressor:
    """Compresses hybrid-search candidate documents using Cohere ReRank and score filtering."""

    def __init__(
        self,
        settings: Settings,
        compressor: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self._compressor = compressor

    def _get_compressor(self) -> Any:
        if self._compressor is None:
            self._compressor = CohereRerank(
                model=self.settings.cohere_rerank_model,
                top_n=self.settings.rerank_top_n,
                cohere_api_key=self.settings.cohere_api_key or None,
            )
        return self._compressor

    def compress(
        self,
        query: str,
        candidates: List[Document],
    ) -> Tuple[List[Document], float]:
        """Re-rank candidate documents and drop chunks below the minimum relevance score.

        Returns:
            Tuple of (filtered top-N documents, rerank_latency_ms).
        """
        start = time.perf_counter()
        if not candidates:
            elapsed_ms = max((time.perf_counter() - start) * 1000.0, 0.01)
            return [], round(elapsed_ms, 2)

        # Fallback gracefully if no Cohere API key is configured and no mock compressor was injected
        if self._compressor is None and not self.settings.cohere_api_key:
            elapsed_ms = max((time.perf_counter() - start) * 1000.0, 0.01)
            return candidates[: self.settings.rerank_top_n], round(elapsed_ms, 2)

        compressor = self._get_compressor()
        reranked = compressor.compress_documents(documents=candidates, query=query)
        filtered = filter_by_relevance_score(
            reranked,
            min_score=self.settings.rerank_min_score,
            top_n=self.settings.rerank_top_n,
        )
        elapsed_ms = max((time.perf_counter() - start) * 1000.0, 0.01)
        return filtered, round(elapsed_ms, 2)
