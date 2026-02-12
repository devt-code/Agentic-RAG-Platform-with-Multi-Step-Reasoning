"""RAG evaluation metrics for measuring system quality."""

from typing import Any, Dict, List, Optional

import numpy as np
from loguru import logger

from app.core.embeddings import EmbeddingManager
from app.core.llm import LLMManager


class RAGMetrics:
    """
    Comprehensive metrics for RAG system evaluation.
    
    Metrics:
    - Faithfulness: Is the answer grounded in the context?
    - Answer Relevancy: Does the answer address the question?
    - Context Precision: Are retrieved chunks relevant?
    - Context Recall: Are all necessary chunks retrieved?
    - Correctness: Is the answer factually correct?
    - Hallucination Rate: How often does the system hallucinate?
    """

    def __init__(
        self,
        llm_manager: Optional[LLMManager] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
    ):
        self.llm = llm_manager or LLMManager(temperature=0.0)
        self.embedding_manager = embedding_manager or EmbeddingManager()

    async def compute_all(
        self,
        question: str,
        answer: str,
        expected_answer: str,
        context: str,
        retrieved_contexts: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Compute all metrics for a single Q&A pair."""
        results = {}

        results["faithfulness"] = await self.faithfulness(answer, context)
        results["answer_relevancy"] = await self.answer_relevancy(question, answer)
        results["correctness"] = await self.correctness(answer, expected_answer)

        if retrieved_contexts:
            results["context_precision"] = await self.context_precision(
                question, retrieved_contexts
            )
            results["context_recall"] = await self.context_recall(
                expected_answer, retrieved_contexts
            )

        results["hallucination_score"] = await self.hallucination_detection(
            answer, context
        )

        return results

    async def faithfulness(self, answer: str, context: str) -> float:
        """
        Measure whether the answer is grounded in the provided context.
        Score: 0.0 (completely unfaithful) to 1.0 (fully grounded)
        """
        prompt = f"""Evaluate the faithfulness of the answer to the given context.

Context:
{context[:3000]}

Answer:
{answer}

Faithfulness means every claim in the answer is supported by the context.

Steps:
1. Extract all claims/statements from the answer
2. For each claim, check if it's supported by the context
3. Calculate the fraction of supported claims

Respond with ONLY a number between 0.0 and 1.0:"""

        return await self._get_score(prompt)

    async def answer_relevancy(self, question: str, answer: str) -> float:
        """
        Measure how well the answer addresses the question.
        Score: 0.0 (irrelevant) to 1.0 (perfectly relevant)
        """
        # Use embedding similarity between question and answer
        try:
            q_emb = await self.embedding_manager.embed_query(question)
            a_emb = await self.embedding_manager.embed_query(answer)
            similarity = self.embedding_manager.cosine_similarity(q_emb, a_emb)
            
            # Also use LLM for nuanced evaluation
            prompt = f"""Rate how well this answer addresses the question.

Question: {question}
Answer: {answer}

Score from 0.0 (completely irrelevant) to 1.0 (perfectly addresses the question).
Respond with ONLY a number:"""
            
            llm_score = await self._get_score(prompt)
            
            # Weighted combination
            return 0.4 * similarity + 0.6 * llm_score
        except Exception:
            return 0.5

    async def context_precision(
        self, question: str, retrieved_contexts: List[str]
    ) -> float:
        """
        Measure the precision of retrieved contexts.
        What fraction of retrieved contexts are relevant to the question?
        """
        if not retrieved_contexts:
            return 0.0

        relevant_count = 0
        for ctx in retrieved_contexts:
            prompt = f"""Is this context relevant to answering the question?

Question: {question}
Context: {ctx[:500]}

Respond with ONLY "yes" or "no":"""

            response = await self.llm.generate(prompt)
            if "yes" in response.lower():
                relevant_count += 1

        return relevant_count / len(retrieved_contexts)

    async def context_recall(
        self, expected_answer: str, retrieved_contexts: List[str]
    ) -> float:
        """
        Measure if the retrieved contexts contain the information needed
        to produce the expected answer.
        """
        combined_context = "\n".join(retrieved_contexts)

        prompt = f"""Does the context contain enough information to produce this answer?

Expected Answer: {expected_answer}
Context: {combined_context[:3000]}

Rate from 0.0 (no relevant info) to 1.0 (all needed info is present).
Respond with ONLY a number:"""

        return await self._get_score(prompt)

    async def correctness(self, answer: str, expected_answer: str) -> float:
        """
        Measure the correctness of the answer compared to expected answer.
        Combines semantic similarity and factual comparison.
        """
        try:
            # Embedding similarity
            a_emb = await self.embedding_manager.embed_query(answer)
            e_emb = await self.embedding_manager.embed_query(expected_answer)
            similarity = self.embedding_manager.cosine_similarity(a_emb, e_emb)

            # LLM-based factual comparison
            prompt = f"""Compare these two answers for factual correctness.

Expected Answer: {expected_answer}
Generated Answer: {answer}

Rate how factually correct the generated answer is compared to the expected answer.
Score from 0.0 (completely wrong) to 1.0 (factually identical).
Respond with ONLY a number:"""

            llm_score = await self._get_score(prompt)

            return 0.3 * similarity + 0.7 * llm_score
        except Exception:
            return 0.5

    async def hallucination_detection(self, answer: str, context: str) -> float:
        """
        Detect hallucinations in the answer.
        Score: 0.0 (no hallucination) to 1.0 (complete hallucination)
        """
        prompt = f"""Detect hallucinations in this answer given the context.

Context:
{context[:3000]}

Answer:
{answer}

A hallucination is any claim NOT supported by or contradicted by the context.

Rate the hallucination level:
0.0 = No hallucinations, everything is grounded
0.5 = Some unsupported claims mixed with grounded ones
1.0 = Mostly or entirely hallucinated

Respond with ONLY a number:"""

        return await self._get_score(prompt)

    async def _get_score(self, prompt: str) -> float:
        """Get a numeric score from the LLM."""
        try:
            response = await self.llm.generate(prompt)
            score = float(response.strip().split()[0])
            return max(0.0, min(1.0, score))
        except (ValueError, IndexError):
            return 0.5

    @staticmethod
    def aggregate_metrics(
        all_metrics: List[Dict[str, float]]
    ) -> Dict[str, float]:
        """Aggregate metrics across multiple samples."""
        if not all_metrics:
            return {}

        aggregated = {}
        keys = all_metrics[0].keys()

        for key in keys:
            values = [m[key] for m in all_metrics if key in m]
            if values:
                aggregated[f"{key}_mean"] = float(np.mean(values))
                aggregated[f"{key}_std"] = float(np.std(values))
                aggregated[f"{key}_min"] = float(np.min(values))
                aggregated[f"{key}_max"] = float(np.max(values))

        return aggregated
