# Advanced RAG Memory Agent

Production-grade **Advanced RAG Agent** featuring **Hybrid Dense + Sparse Search (RRF)**, **Parent-Document Retrieval**, **Cohere ReRank Context Compression**, **Mem0 Long-Term Semantic Memory**, and **FastAPI Latency Telemetry**.

- **Repository**: https://github.com/Rishkeshsoni/advanced-rag-agent

## Architecture Overview

1. **Parent-Document & Hybrid RRF Retriever (`app/retrieval/`)**
   - Splits documents into `1000`-character parent nodes (persisted in a local JSON docstore) and `200`-character child chunks.
   - Runs dense semantic search (Qdrant + OpenAI embeddings) alongside sparse lexical search (BM25) and merges ranked results via Reciprocal Rank Fusion (`k=60`), resolving child hits back to their full parent context.
2. **Cohere ReRank Context Compression (`app/compression/`)**
   - Compresses the top `20` hybrid candidates using Cohere `rerank-english-v3.0` down to the top `5` highest-scoring documents above `RERANK_MIN_SCORE` (`0.25`).
3. **Long-Term Semantic Memory (`app/memory/`)**
   - Integrates **Mem0** to extract user facts, preferred coding languages, and response style preferences across sessions and inject them into the LLM system prompt for persona adaptation.
4. **FastAPI Server & Telemetry (`app/main.py`, `main.py`)**
   - `POST /api/chat`: Returns the generated answer, cited sources, active user memories, and latency telemetry (`retrieval_latency_ms`, `rerank_latency_ms`, `generation_latency_ms`, `total_latency_ms`).
   - `GET /api/users/{user_id}/memories`: Returns all persisted semantic facts for a user.
   - `POST /api/ingest`: Ingests new documents into the parent-child hybrid index.
   - `GET /health`: Service health and indexed parent document count.

## Project Structure

```text
advanced-rag-agent/
├── app/
│   ├── agent/              # AdvancedRAGAgent orchestration & telemetry
│   ├── compression/        # Cohere ReRank & score threshold filtering
│   ├── memory/             # Mem0 semantic memory manager
│   ├── retrieval/          # ParentDocumentStore, DocumentIngestor, Hybrid RRF
│   ├── main.py             # FastAPI app & routes
│   └── schemas.py          # Pydantic request/response models
├── configs/
│   └── settings.py         # Pydantic BaseSettings (.env loader)
├── data/
│   └── sample_docs/        # Sample RAG architecture knowledge base
├── tests/
│   ├── test_retrieval_fusion.py
│   ├── test_rerank_compression.py
│   └── test_api_and_memory.py
├── main.py                 # Root ASGI entrypoint (`uvicorn main:app --reload`)
├── postman_collection.json # Postman v2.1 API collection
├── requirements.txt
└── .env.example
```

## Installation

1. Configure `.env` file (`OPENAI_API_KEY`, `COHERE_API_KEY`, `QDRANT_URL`):
   ```bash
   cp .env.example .env
   ```
   > For persistent local Qdrant without a separate Docker container, set `QDRANT_URL=:local:`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run FastAPI:
   ```bash
   uvicorn main:app --reload
   ```
4. Run tests:
   ```bash
   pytest
   ```

## API Collection

Import `postman_collection.json` into Postman or Bruno to test `/health`, `/api/ingest`, `/api/chat`, and `/api/users/{user_id}/memories`.
