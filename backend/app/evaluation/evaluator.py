"""End-to-end RAG evaluation framework."""

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.orchestrator import AgentOrchestrator
from app.config import get_settings
from app.evaluation.metrics import RAGMetrics
from app.evaluation.synthetic_generator import SyntheticDataGenerator
from app.models.database import EvaluationRun
from app.models.schemas import EvaluationConfig, EvaluationMetrics, SyntheticQAPair

settings = get_settings()


class RAGEvaluator:
    """
    End-to-end evaluation framework for the RAG system.
    
    Workflow:
    1. Generate synthetic Q&A pairs from the knowledge base
    2. Run each question through the RAG pipeline
    3. Compute metrics comparing generated vs expected answers
    4. Aggregate results and store the evaluation run
    """

    def __init__(
        self,
        metrics: Optional[RAGMetrics] = None,
        generator: Optional[SyntheticDataGenerator] = None,
    ):
        self.metrics = metrics or RAGMetrics()
        self.generator = generator or SyntheticDataGenerator()

    async def run_evaluation(
        self,
        db: AsyncSession,
        config: EvaluationConfig,
    ) -> Dict[str, Any]:
        """Run a complete evaluation pipeline."""
        start_time = time.time()

        # Create evaluation run record
        eval_run = EvaluationRun(
            name=config.name,
            config=config.model_dump(),
            status="running",
        )
        db.add(eval_run)
        await db.flush()

        try:
            # Step 1: Generate synthetic test data
            logger.info(f"Generating {config.sample_size} synthetic Q&A pairs...")
            qa_pairs = await self.generator.generate(
                db, sample_size=config.sample_size
            )

            if not qa_pairs:
                eval_run.status = "failed"
                eval_run.results = {"error": "No Q&A pairs generated. Add documents first."}
                await db.commit()
                return {"error": "No Q&A pairs generated"}

            # Step 2: Run RAG pipeline on each question
            logger.info(f"Evaluating {len(qa_pairs)} questions...")
            orchestrator = AgentOrchestrator()

            all_results = []
            sample_details = []

            for i, pair in enumerate(qa_pairs):
                try:
                    result = await self._evaluate_single(
                        db, orchestrator, pair, config
                    )
                    all_results.append(result["metrics"])
                    sample_details.append(result)

                    if (i + 1) % 10 == 0:
                        logger.info(f"Evaluated {i + 1}/{len(qa_pairs)} questions")

                except Exception as e:
                    logger.warning(f"Evaluation failed for question {i+1}: {e}")
                    continue

            # Step 3: Aggregate metrics
            if all_results:
                aggregated = RAGMetrics.aggregate_metrics(all_results)
            else:
                aggregated = {}

            elapsed = time.time() - start_time

            # Build final results
            results = {
                "summary": aggregated,
                "total_samples": len(qa_pairs),
                "successful_evaluations": len(all_results),
                "failed_evaluations": len(qa_pairs) - len(all_results),
                "elapsed_seconds": round(elapsed, 2),
                "avg_latency_ms": round(
                    sum(d.get("latency_ms", 0) for d in sample_details) / max(len(sample_details), 1), 2
                ),
                "samples": sample_details[:20],  # Store first 20 detailed results
                "config": config.model_dump(),
            }

            # Update evaluation run
            eval_run.status = "completed"
            eval_run.results = results
            eval_run.completed_at = datetime.now(timezone.utc)
            await db.commit()

            logger.info(
                f"Evaluation completed: {len(all_results)} samples, "
                f"{elapsed:.1f}s elapsed"
            )

            return results

        except Exception as e:
            eval_run.status = "failed"
            eval_run.results = {"error": str(e)}
            await db.commit()
            logger.error(f"Evaluation failed: {e}")
            raise

    async def _evaluate_single(
        self,
        db: AsyncSession,
        orchestrator: AgentOrchestrator,
        pair: SyntheticQAPair,
        config: EvaluationConfig,
    ) -> Dict[str, Any]:
        """Evaluate a single Q&A pair."""
        start_time = time.time()

        # Run through RAG pipeline
        response = await orchestrator.process_query(
            db=db,
            query=pair.question,
            use_reflection=config.use_agent,
        )

        latency_ms = (time.time() - start_time) * 1000

        # Extract retrieved contexts
        retrieved_contexts = [s.content for s in response.sources]

        # Compute metrics
        metrics = await self.metrics.compute_all(
            question=pair.question,
            answer=response.message,
            expected_answer=pair.expected_answer,
            context=pair.context,
            retrieved_contexts=retrieved_contexts,
        )

        return {
            "question": pair.question,
            "expected_answer": pair.expected_answer,
            "generated_answer": response.message,
            "question_type": pair.question_type,
            "difficulty": pair.difficulty,
            "metrics": metrics,
            "latency_ms": round(latency_ms, 2),
            "num_sources": len(response.sources),
            "num_reasoning_steps": len(response.reasoning_steps),
        }

    async def evaluate_custom(
        self,
        db: AsyncSession,
        qa_pairs: List[SyntheticQAPair],
        config: Optional[EvaluationConfig] = None,
    ) -> Dict[str, Any]:
        """Evaluate with custom Q&A pairs (not auto-generated)."""
        if not config:
            config = EvaluationConfig(name="custom_evaluation")

        orchestrator = AgentOrchestrator()
        all_results = []

        for pair in qa_pairs:
            try:
                result = await self._evaluate_single(db, orchestrator, pair, config)
                all_results.append(result["metrics"])
            except Exception as e:
                logger.warning(f"Custom evaluation failed: {e}")

        aggregated = RAGMetrics.aggregate_metrics(all_results) if all_results else {}

        return {
            "summary": aggregated,
            "total_samples": len(qa_pairs),
            "successful_evaluations": len(all_results),
        }
