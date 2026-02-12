"""Admin API routes for system management and fine-tuning."""

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.fine_tuning.contrastive_learning import ContrastiveLearningDataset
from app.fine_tuning.embedding_trainer import EmbeddingTrainer
from app.graph_rag.knowledge_graph import KnowledgeGraphManager
from app.models.database import get_db
from app.models.schemas import FineTuneRequest, SystemStats

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.get("/stats", response_model=SystemStats)
async def get_system_stats(
    db: AsyncSession = Depends(get_db),
):
    """Get system-wide statistics."""
    try:
        docs = await db.execute(text("SELECT COUNT(*) FROM documents"))
        chunks = await db.execute(text("SELECT COUNT(*) FROM document_chunks"))
        entities = await db.execute(text("SELECT COUNT(*) FROM kg_entities"))
        relations = await db.execute(text("SELECT COUNT(*) FROM kg_relations"))
        conversations = await db.execute(text("SELECT COUNT(*) FROM conversations"))
        evaluations = await db.execute(text("SELECT COUNT(*) FROM evaluation_runs"))

        return SystemStats(
            total_documents=docs.scalar() or 0,
            total_chunks=chunks.scalar() or 0,
            total_entities=entities.scalar() or 0,
            total_relations=relations.scalar() or 0,
            total_conversations=conversations.scalar() or 0,
            total_evaluations=evaluations.scalar() or 0,
        )
    except Exception as e:
        logger.error(f"Stats error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/fine-tune")
async def fine_tune_embeddings(
    request: FineTuneRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Fine-tune the embedding model using contrastive learning on domain data.
    
    This will:
    1. Generate contrastive learning pairs from the knowledge base
    2. Train a sentence-transformer model
    3. Save the fine-tuned model
    """
    try:
        # Generate training data
        dataset_generator = ContrastiveLearningDataset()
        pairs = await dataset_generator.generate_dataset(
            db, sample_size=request.sample_size, strategy="mixed"
        )

        if not pairs:
            raise HTTPException(
                status_code=400,
                detail="Not enough data for fine-tuning. Add more documents first.",
            )

        # Split into train/eval
        split_idx = int(len(pairs) * 0.9)
        train_pairs = pairs[:split_idx]
        eval_pairs = pairs[split_idx:]

        # Train
        trainer = EmbeddingTrainer()
        results = await trainer.train(
            training_pairs=train_pairs,
            epochs=request.epochs,
            batch_size=request.batch_size,
            learning_rate=request.learning_rate,
            evaluation_pairs=eval_pairs if eval_pairs else None,
        )

        return results

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Fine-tuning error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/fine-tune/models")
async def list_fine_tuned_models():
    """List all fine-tuned embedding models."""
    trainer = EmbeddingTrainer()
    return trainer.list_models()


@router.get("/graph/stats")
async def get_graph_stats(
    db: AsyncSession = Depends(get_db),
):
    """Get knowledge graph statistics."""
    kg_manager = KnowledgeGraphManager()
    return await kg_manager.get_stats(db)


@router.post("/graph/build-all")
async def build_graph_for_all_documents(
    db: AsyncSession = Depends(get_db),
):
    """Build knowledge graph from all document chunks."""
    from sqlalchemy import select
    from app.models.database import DocumentChunk

    result = await db.execute(
        select(DocumentChunk).order_by(DocumentChunk.chunk_index)
    )
    chunks = result.scalars().all()

    if not chunks:
        raise HTTPException(status_code=400, detail="No document chunks found")

    kg_manager = KnowledgeGraphManager()
    stats = await kg_manager.build_from_chunks(
        db, [chunk.content for chunk in chunks]
    )

    return {"status": "success", **stats}


@router.get("/health")
async def health_check(
    db: AsyncSession = Depends(get_db),
):
    """System health check."""
    try:
        await db.execute(text("SELECT 1"))
        db_status = "healthy"
    except Exception:
        db_status = "unhealthy"

    return {
        "status": "ok" if db_status == "healthy" else "degraded",
        "database": db_status,
    }
