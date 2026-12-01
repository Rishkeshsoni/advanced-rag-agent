"""Pydantic request and response schemas for the FastAPI server."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User query string.")
    user_id: str = Field(..., min_length=1, description="Unique user identifier.")
    session_id: str = Field(..., min_length=1, description="Chat session identifier.")


class TelemetrySchema(BaseModel):
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float


class SourceSchema(BaseModel):
    parent_id: Optional[str] = None
    source: str = "unknown"
    relevance_score: Optional[float] = None
    rrf_score: Optional[float] = None
    snippet: str = ""


class ChatResponse(BaseModel):
    response: str
    user_id: str
    session_id: str
    sources: List[SourceSchema] = Field(default_factory=list)
    memories_used: List[str] = Field(default_factory=list)
    telemetry: TelemetrySchema


class MemoryItemSchema(BaseModel):
    id: str
    memory: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class UserMemoriesResponse(BaseModel):
    user_id: str
    count: int
    memories: List[MemoryItemSchema] = Field(default_factory=list)


class IngestDocumentItem(BaseModel):
    content: str = Field(..., min_length=1)
    source: str = Field(default="api_upload")


class IngestRequest(BaseModel):
    documents: List[IngestDocumentItem] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    parents_indexed: int
    children_indexed: int
