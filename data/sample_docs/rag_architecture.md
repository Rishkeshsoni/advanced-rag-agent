# Advanced RAG Architecture Guide

## Hybrid Dense + Sparse Retrieval
Production RAG pipelines combine dense semantic embeddings with sparse lexical keyword matching (BM25).
Dense vectors capture conceptual similarity and paraphrases, whereas BM25 excels at exact identifiers, error codes, and technical terms.
Reciprocal Rank Fusion (RRF) merges ranked lists using `score(d) = sum(1 / (k + rank(d)))` with `k = 60` by default, producing a robust unified ranking without needing score calibration across heterogeneous engines.

## Parent-Document Retrieval
Indexing small child chunks (200 characters) improves retrieval precision because each embedding represents a focused concept.
However, LLMs need broader surrounding context to reason accurately without hallucinations.
Parent-document retrieval maps each matched child chunk via `parent_id` to its larger parent document node (1000 characters) stored in a local document repository.

## Cohere ReRank Context Compression
Retrieving 20 candidate parent documents provides high recall, but passing all 20 to an LLM increases token costs and noise.
Cohere ReRank (`rerank-english-v3.0`) scores query-document pairs cross-attentionally and compresses the context window to the top 5 highest-scoring documents above a minimum relevance threshold.

## Long-Term Semantic Memory with Mem0
Multi-session AI assistants use Mem0 to extract durable user facts, coding language preferences, and formatting style choices from conversations.
On subsequent sessions, persisted facts are retrieved for the `user_id` and injected into the system prompt for persona adaptation.
