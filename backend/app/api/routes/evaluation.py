"""Evaluation API routes."""

import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.evaluation.evaluator import RAGEvaluator
from app.evaluation.synthetic_generator import SyntheticDataGenerator
from app.models.database import EvaluationRun, get_db
from app.models.schemas import (
    EvaluationConfig,
    EvaluationRunResponse,
    SyntheticQAPair,
)

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


@router.post("/run")
async def run_evaluation(
    config: EvaluationConfig,
    db: AsyncSession = Depends(get_db),
):
    """
    Run a complete evaluation of the RAG pipeline.
    
    This will:
    1. Generate synthetic Q&A pairs from indexed documents
    2. Run each question through the RAG pipeline
    3. Compute metrics (faithfulness, relevancy, correctness, etc.)
    4. Return aggregated results
    """
    try:
        evaluator = RAGEvaluator()
        results = await evaluator.run_evaluation(db, config)
        return results
    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/generate-synthetic")
async def generate_synthetic_data(
    sample_size: int = 20,
    db: AsyncSession = Depends(get_db),
):
    """Generate synthetic Q&A pairs for evaluation or inspection."""
    try:
        generator = SyntheticDataGenerator()
        pairs = await generator.generate(db, sample_size=sample_size)
        return [pair.model_dump() for pair in pairs]
    except Exception as e:
        logger.error(f"Synthetic generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/evaluate-custom")
async def evaluate_custom_pairs(
    pairs: List[SyntheticQAPair],
    db: AsyncSession = Depends(get_db),
):
    """Evaluate the RAG system with custom Q&A pairs."""
    try:
        evaluator = RAGEvaluator()
        results = await evaluator.evaluate_custom(db, pairs)
        return results
    except Exception as e:
        logger.error(f"Custom evaluation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/runs", response_model=list[EvaluationRunResponse])
async def list_evaluation_runs(
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
):
    """List all evaluation runs."""
    result = await db.execute(
        select(EvaluationRun)
        .order_by(EvaluationRun.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    runs = result.scalars().all()

    return [
        EvaluationRunResponse(
            id=run.id,
            name=run.name,
            status=run.status,
            config=run.config or {},
            results=run.results or {},
            created_at=run.created_at,
            completed_at=run.completed_at,
        )
        for run in runs
    ]


@router.get("/runs/{run_id}", response_model=EvaluationRunResponse)
async def get_evaluation_run(
    run_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get details of a specific evaluation run."""
    result = await db.execute(
        select(EvaluationRun).where(EvaluationRun.id == run_id)
    )
    run = result.scalar_one_or_none()

    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found")

    return EvaluationRunResponse(
        id=run.id,
        name=run.name,
        status=run.status,
        config=run.config or {},
        results=run.results or {},
        created_at=run.created_at,
        completed_at=run.completed_at,
    )
