"""Cross-encoder reranking for improved retrieval precision."""

from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from app.core.llm import LLMManager
from app.models.database import DocumentChunk


class Reranker:
    """
    Rerank retrieved chunks using LLM-based relevance scoring.
    
    Uses the LLM as a cross-encoder to score query-document relevance,
    providing more accurate ranking than embedding similarity alone.
    """

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self.llm = llm_manager or LLMManager(temperature=0.0)

    async def rerank(
        self,
        query: str,
        chunks: List[Tuple[DocumentChunk, float]],
        k: int = 5,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Rerank chunks using LLM-based relevance scoring."""
        if len(chunks) <= k:
            return chunks

        # Score each chunk's relevance to the query
        scored_chunks = []
        for chunk, original_score in chunks[:min(len(chunks), k * 3)]:
            try:
                relevance_score = await self._score_relevance(query, chunk.content)
                # Combine original score with reranking score
                combined_score = 0.4 * original_score + 0.6 * relevance_score
                scored_chunks.append((chunk, combined_score))
            except Exception as e:
                logger.warning(f"Reranking failed for chunk {chunk.id}: {e}")
                scored_chunks.append((chunk, original_score))

        # Sort by combined score
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        return scored_chunks[:k]

    async def _score_relevance(self, query: str, content: str) -> float:
        """Score the relevance of a document chunk to a query."""
        prompt = f"""Rate the relevance of the following document to the query on a scale of 0 to 1.

Query: {query}

Document: {content[:1000]}

Respond with ONLY a number between 0 and 1 (e.g., 0.85).
- 1.0 = perfectly relevant, directly answers the query
- 0.7 = mostly relevant, contains useful information
- 0.4 = somewhat relevant, tangentially related
- 0.1 = barely relevant
- 0.0 = not relevant at all"""

        try:
            response = await self.llm.generate(prompt)
            score = float(response.strip().split()[0])
            return max(0.0, min(1.0, score))
        except (ValueError, IndexError):
            return 0.5  # Default score on parse failure

    async def batch_rerank(
        self,
        query: str,
        chunks: List[Tuple[DocumentChunk, float]],
        k: int = 5,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Batch reranking for efficiency - scores multiple chunks in one LLM call."""
        if len(chunks) <= k:
            return chunks

        candidates = chunks[:min(len(chunks), k * 3)]

        # Build batch prompt
        docs_text = "\n".join(
            f"[Doc {i+1}]: {chunk.content[:500]}"
            for i, (chunk, _) in enumerate(candidates)
        )

        prompt = f"""Rate the relevance of each document to the query on a scale of 0 to 1.

Query: {query}

{docs_text}

Respond with ONLY the scores, one per line, in format:
Doc 1: 0.XX
Doc 2: 0.XX
..."""

        try:
            response = await self.llm.generate(prompt)
            scores = self._parse_batch_scores(response, len(candidates))

            scored = []
            for i, (chunk, original_score) in enumerate(candidates):
                combined = 0.4 * original_score + 0.6 * scores.get(i, 0.5)
                scored.append((chunk, combined))

            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:k]

        except Exception as e:
            logger.warning(f"Batch reranking failed: {e}")
            return candidates[:k]

    def _parse_batch_scores(self, response: str, expected_count: int) -> Dict[int, float]:
        """Parse batch scoring response."""
        scores = {}
        for line in response.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                # Parse "Doc N: 0.XX" format
                parts = line.split(":")
                if len(parts) >= 2:
                    idx = int("".join(c for c in parts[0] if c.isdigit())) - 1
                    score = float(parts[1].strip().split()[0])
                    scores[idx] = max(0.0, min(1.0, score))
            except (ValueError, IndexError):
                continue
        return scores
