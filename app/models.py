"""Pydantic request and response models."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Incoming chat request."""

    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    session_id: str | None = Field(None, description="Optional session ID for context")


class ChatResponse(BaseModel):
    """Chat response from the agent."""

    answer: str
    sources: list[str] = Field(default_factory=list)
    session_id: str | None = None


class IngestRequest(BaseModel):
    """Request to ingest new documents into the knowledge base."""

    content: str = Field(..., min_length=1, description="Document content to ingest")
    metadata: dict | None = Field(None, description="Optional metadata for the document")


class IngestResponse(BaseModel):
    """Response after document ingestion."""

    status: str
    chunks_added: int


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    vector_store_ready: bool
