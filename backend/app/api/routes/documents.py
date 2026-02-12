"""Document management API routes."""

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from loguru import logger
from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.document_processor import DocumentProcessor
from app.core.vector_store import VectorStore
from app.graph_rag.knowledge_graph import KnowledgeGraphManager
from app.models.database import Document, DocumentChunk, get_db
from app.models.schemas import DocumentCreate, DocumentResponse

settings = get_settings()
router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/", response_model=DocumentResponse)
async def create_document(
    doc: DocumentCreate,
    db: AsyncSession = Depends(get_db),
):
    """Create a document from text content and index it."""
    try:
        # Create document record
        document = Document(
            title=doc.title,
            source=doc.source,
            content=doc.content,
            metadata_=doc.metadata,
        )
        db.add(document)
        await db.flush()

        # Process and chunk the document
        processor = DocumentProcessor()
        chunks = processor.chunk_text(doc.content, document.id, doc.metadata)

        # Add chunks to vector store
        vector_store = VectorStore()
        await vector_store.add_chunks(db, chunks)

        await db.commit()

        chunk_count = len(chunks)
        logger.info(f"Created document '{doc.title}' with {chunk_count} chunks")

        return DocumentResponse(
            id=document.id,
            title=document.title,
            source=document.source,
            content=document.content[:500] + "..." if len(document.content) > 500 else document.content,
            metadata=document.metadata_ or {},
            created_at=document.created_at,
            chunk_count=chunk_count,
        )

    except Exception as e:
        logger.error(f"Document creation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    """Upload a file (PDF, DOCX, TXT, HTML, MD) and index it."""
    # Validate file size
    content = await file.read()
    if len(content) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE_MB}MB",
        )

    try:
        # Extract text from file
        processor = DocumentProcessor()
        text = processor.extract_text(content, file.filename)

        if not text.strip():
            raise HTTPException(status_code=400, detail="Could not extract text from file")

        # Create document
        document = Document(
            title=title or file.filename,
            source=file.filename,
            content=text,
            metadata_={"filename": file.filename, "content_type": file.content_type},
        )
        db.add(document)
        await db.flush()

        # Chunk and embed
        chunks = processor.chunk_text(text, document.id)
        vector_store = VectorStore()
        await vector_store.add_chunks(db, chunks)

        await db.commit()

        return DocumentResponse(
            id=document.id,
            title=document.title,
            source=document.source,
            content=text[:500] + "..." if len(text) > 500 else text,
            metadata=document.metadata_ or {},
            created_at=document.created_at,
            chunk_count=len(chunks),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{document_id}/build-graph")
async def build_knowledge_graph(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Build knowledge graph from a document's chunks."""
    # Get document chunks
    result = await db.execute(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
    )
    chunks = result.scalars().all()

    if not chunks:
        raise HTTPException(status_code=404, detail="Document not found or has no chunks")

    # Build knowledge graph
    kg_manager = KnowledgeGraphManager()
    stats = await kg_manager.build_from_chunks(
        db, [chunk.content for chunk in chunks], document_id
    )

    return {"status": "success", **stats}


@router.get("/", response_model=list[DocumentResponse])
async def list_documents(
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
):
    """List all documents."""
    result = await db.execute(
        select(Document)
        .order_by(Document.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    documents = result.scalars().all()

    responses = []
    for doc in documents:
        chunk_count = await db.execute(
            select(func.count(DocumentChunk.id))
            .where(DocumentChunk.document_id == doc.id)
        )
        responses.append(DocumentResponse(
            id=doc.id,
            title=doc.title,
            source=doc.source,
            content=doc.content[:500] + "..." if len(doc.content) > 500 else doc.content,
            metadata=doc.metadata_ or {},
            created_at=doc.created_at,
            chunk_count=chunk_count.scalar() or 0,
        ))

    return responses


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get a specific document."""
    result = await db.execute(
        select(Document).where(Document.id == document_id)
    )
    document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    chunk_count = await db.execute(
        select(func.count(DocumentChunk.id))
        .where(DocumentChunk.document_id == document.id)
    )

    return DocumentResponse(
        id=document.id,
        title=document.title,
        source=document.source,
        content=document.content,
        metadata=document.metadata_ or {},
        created_at=document.created_at,
        chunk_count=chunk_count.scalar() or 0,
    )


@router.delete("/{document_id}")
async def delete_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Delete a document and all its chunks."""
    result = await db.execute(
        select(Document).where(Document.id == document_id)
    )
    document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    await db.delete(document)
    await db.commit()

    return {"status": "deleted", "document_id": str(document_id)}


@router.post("/search")
async def search_documents(
    query: str,
    k: int = 5,
    strategy: str = "hybrid",
    db: AsyncSession = Depends(get_db),
):
    """Search documents using various retrieval strategies."""
    from app.rag.retriever import AdvancedRetriever

    retriever = AdvancedRetriever()
    results = await retriever.retrieve(db, query, k=k, strategy=strategy)

    return [
        {
            "chunk_id": str(chunk.id),
            "document_id": str(chunk.document_id),
            "content": chunk.content,
            "score": score,
            "metadata": chunk.metadata_ or {},
        }
        for chunk, score in results
    ]
