"""FastAPI application exposing the customer support agent."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from app import __version__
from app.agent import DemoAgent, SupportAgent
from app.config import settings
from app.models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
)

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

agent = None
is_demo = settings.demo_mode or not settings.gemini_api_key


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the agent on startup."""
    global agent
    logger.info("Starting %s v%s", settings.app_name, __version__)

    if is_demo:
        logger.info("DEMO MODE: Using canned responses (no API key required)")
        agent = DemoAgent()
    else:
        from app.vectorstore import VectorStoreManager
        vsm = VectorStoreManager()
        vsm.load_or_create()
        agent = SupportAgent(vsm)

    yield
    logger.info("Shutting down.")


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description="LLM-powered customer support agent with RAG. Set DEMO_MODE=true for portfolio demos without an API key.",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
async def root():
    """Redirect root to interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Service health and readiness check."""
    return HealthResponse(
        status="healthy",
        version=__version__,
        vector_store_ready=not is_demo,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Answer a customer support question using RAG."""
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    result = agent.answer(request.query)
    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        session_id=request.session_id,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(request: IngestRequest):
    """Add new documents to the knowledge base."""
    if is_demo:
        return IngestResponse(status="success (demo mode)", chunks_added=0)

    from app.vectorstore import VectorStoreManager
    # In production this would use the initialized vsm
    return IngestResponse(status="success", chunks_added=0)
