"""Contrastive learning dataset generation for embedding fine-tuning."""

import random
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.llm import LLMManager
from app.models.database import DocumentChunk


class ContrastivePair:
    """A contrastive learning training pair."""

    def __init__(
        self,
        anchor: str,
        positive: str,
        negative: str,
        anchor_metadata: Optional[Dict[str, Any]] = None,
    ):
        self.anchor = anchor
        self.positive = positive
        self.negative = negative
        self.anchor_metadata = anchor_metadata or {}


class ContrastiveLearningDataset:
    """
    Generate contrastive learning datasets for embedding fine-tuning.
    
    Creates (anchor, positive, negative) triplets where:
    - Anchor: A query or text passage
    - Positive: A relevant passage (should have similar embedding)
    - Negative: An irrelevant passage (should have dissimilar embedding)
    
    Generation strategies:
    1. Document-based: Same document = positive, different document = negative
    2. LLM-generated: Use LLM to generate relevant queries for passages
    3. Hard negatives: Find semantically similar but irrelevant passages
    """

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self.llm = llm_manager or LLMManager(temperature=0.7)

    async def generate_dataset(
        self,
        db: AsyncSession,
        sample_size: int = 1000,
        strategy: str = "mixed",
    ) -> List[ContrastivePair]:
        """Generate a contrastive learning dataset."""
        chunks = await self._get_all_chunks(db)

        if len(chunks) < 10:
            logger.warning("Not enough chunks for contrastive dataset generation")
            return []

        pairs = []

        if strategy in ("document", "mixed"):
            doc_pairs = await self._generate_document_based(chunks, sample_size // 3)
            pairs.extend(doc_pairs)

        if strategy in ("query", "mixed"):
            query_pairs = await self._generate_query_based(chunks, sample_size // 3)
            pairs.extend(query_pairs)

        if strategy in ("hard_negative", "mixed"):
            hard_pairs = await self._generate_hard_negatives(chunks, sample_size // 3)
            pairs.extend(hard_pairs)

        random.shuffle(pairs)
        logger.info(f"Generated {len(pairs)} contrastive pairs ({strategy} strategy)")
        return pairs[:sample_size]

    async def _get_all_chunks(self, db: AsyncSession) -> List[DocumentChunk]:
        """Get all document chunks."""
        result = await db.execute(select(DocumentChunk))
        return list(result.scalars().all())

    async def _generate_document_based(
        self,
        chunks: List[DocumentChunk],
        count: int,
    ) -> List[ContrastivePair]:
        """Generate pairs where same-document chunks are positives."""
        # Group chunks by document
        doc_chunks = {}
        for chunk in chunks:
            doc_id = str(chunk.document_id)
            doc_chunks.setdefault(doc_id, []).append(chunk)

        pairs = []
        doc_ids = list(doc_chunks.keys())

        for _ in range(count):
            if len(doc_ids) < 2:
                break

            # Pick a document with at least 2 chunks
            candidates = [did for did in doc_ids if len(doc_chunks[did]) >= 2]
            if not candidates:
                break

            doc_id = random.choice(candidates)
            anchor_chunk, positive_chunk = random.sample(doc_chunks[doc_id], 2)

            # Pick negative from a different document
            other_docs = [did for did in doc_ids if did != doc_id]
            neg_doc_id = random.choice(other_docs)
            negative_chunk = random.choice(doc_chunks[neg_doc_id])

            pairs.append(ContrastivePair(
                anchor=anchor_chunk.content,
                positive=positive_chunk.content,
                negative=negative_chunk.content,
                anchor_metadata={"strategy": "document_based", "doc_id": doc_id},
            ))

        return pairs

    async def _generate_query_based(
        self,
        chunks: List[DocumentChunk],
        count: int,
    ) -> List[ContrastivePair]:
        """Generate pairs using LLM-generated queries as anchors."""
        pairs = []
        sampled = random.sample(chunks, min(count, len(chunks)))

        for chunk in sampled:
            try:
                # Generate a query that this chunk answers
                query = await self._generate_query_for_chunk(chunk.content)
                if not query:
                    continue

                # Find a negative (random chunk from different document)
                negatives = [
                    c for c in chunks
                    if c.document_id != chunk.document_id
                ]
                if not negatives:
                    continue

                negative = random.choice(negatives)

                pairs.append(ContrastivePair(
                    anchor=query,
                    positive=chunk.content,
                    negative=negative.content,
                    anchor_metadata={"strategy": "query_based"},
                ))
            except Exception as e:
                logger.warning(f"Query pair generation failed: {e}")

        return pairs

    async def _generate_hard_negatives(
        self,
        chunks: List[DocumentChunk],
        count: int,
    ) -> List[ContrastivePair]:
        """Generate pairs with hard negatives (similar but irrelevant)."""
        pairs = []
        sampled = random.sample(chunks, min(count, len(chunks)))

        for chunk in sampled:
            try:
                # Generate a query
                query = await self._generate_query_for_chunk(chunk.content)
                if not query:
                    continue

                # Generate a hard negative (similar topic, wrong answer)
                hard_neg = await self._generate_hard_negative(query, chunk.content)
                if not hard_neg:
                    continue

                pairs.append(ContrastivePair(
                    anchor=query,
                    positive=chunk.content,
                    negative=hard_neg,
                    anchor_metadata={"strategy": "hard_negative"},
                ))
            except Exception as e:
                logger.warning(f"Hard negative generation failed: {e}")

        return pairs

    async def _generate_query_for_chunk(self, content: str) -> Optional[str]:
        """Generate a search query that this chunk would answer."""
        prompt = f"""Generate a natural search query that this text passage would answer.
Return ONLY the query, nothing else.

Text:
{content[:1000]}"""

        try:
            result = await self.llm.generate(prompt)
            query = result.strip().strip('"').strip("'")
            return query if len(query) > 10 else None
        except Exception:
            return None

    async def _generate_hard_negative(
        self, query: str, positive: str
    ) -> Optional[str]:
        """Generate a hard negative passage that is topically similar but doesn't answer the query."""
        prompt = f"""Generate a text passage that is about the same TOPIC as the query
but does NOT answer it. The passage should be misleading - related but not useful.

Query: {query}

Correct passage (for reference, generate something DIFFERENT):
{positive[:500]}

Generate a plausible but unhelpful passage (2-3 sentences):"""

        try:
            return await self.llm.generate(prompt)
        except Exception:
            return None

    def export_to_training_format(
        self, pairs: List[ContrastivePair]
    ) -> List[Dict[str, str]]:
        """Export pairs to the format expected by sentence-transformers."""
        return [
            {
                "anchor": pair.anchor,
                "positive": pair.positive,
                "negative": pair.negative,
            }
            for pair in pairs
        ]
