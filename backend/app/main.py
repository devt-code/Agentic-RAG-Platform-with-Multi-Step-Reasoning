"""
Agentic RAG Platform with Multi-Step Reasoning - FastAPI Application

Main entry point for the backend API server.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.api.middleware import ErrorHandlingMiddleware, RequestLoggingMiddleware
from app.api.routes import chat, documents, evaluation, admin
from app.config import get_settings

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    logger.info("Starting Advanced RAG API server...")
    logger.info(f"Environment: {settings.APP_ENV}")
    logger.info(f"LLM Provider: {settings.LLM_PROVIDER} / {settings.LLM_MODEL}")
    logger.info(f"Embedding Model: {settings.EMBEDDING_MODEL}")
    app.state.debug = settings.APP_ENV == "development"
    yield
    logger.info("Shutting down Advanced RAG API server...")


app = FastAPI(
    title="Agentic RAG Platform with Multi-Step Reasoning",
    description="""
An advanced Retrieval-Augmented Generation system with agentic capabilities.

## Features

- **Agentic RAG**: LLM decides when to search, synthesize, or ask clarifying questions
- **Multi-step Reasoning**: Chain of thought for complex queries
- **Tool Integration**: RAG + web search + calculator + code execution
- **Graph RAG**: Relationship-aware retrieval using knowledge graphs
- **Self-Reflection**: Automatic answer quality improvement
- **Query Decomposition**: Handles complex multi-hop questions
- **Evaluation Framework**: Automated testing with synthetic Q&A pairs
- **Fine-tuned Embeddings**: Custom embedding models via contrastive learning

## API Groups

- `/api/chat` - Chat with the RAG system
- `/api/documents` - Manage the knowledge base
- `/api/evaluation` - Evaluate RAG pipeline quality
- `/api/admin` - System management and fine-tuning
""",
    version="1.0.0",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(ErrorHandlingMiddleware)

# Routes
app.include_router(chat.router, prefix="/api")
app.include_router(documents.router, prefix="/api")
app.include_router(evaluation.router, prefix="/api")
app.include_router(admin.router, prefix="/api")


@app.get("/")
async def root():
    return {
        "name": "Agentic RAG Platform with Multi-Step Reasoning",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/admin/health",
    }
