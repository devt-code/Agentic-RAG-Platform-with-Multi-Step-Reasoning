"""Synthetic Q&A pair generator for RAG evaluation."""

import random
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.llm import LLMManager
from app.models.database import DocumentChunk
from app.models.schemas import SyntheticQAPair


class SyntheticDataGenerator:
    """
    Generate synthetic question-answer pairs from document chunks for evaluation.
    
    Supports generating:
    - Factual questions (direct answers from context)
    - Reasoning questions (require inference)
    - Multi-hop questions (need multiple chunks)
    - Comparison questions (compare information across chunks)
    - Unanswerable questions (test hallucination resistance)
    """

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self.llm = llm_manager or LLMManager(temperature=0.7)

    async def generate(
        self,
        db: AsyncSession,
        sample_size: int = 50,
        question_types: Optional[List[str]] = None,
    ) -> List[SyntheticQAPair]:
        """Generate synthetic Q&A pairs from document chunks."""
        if not question_types:
            question_types = ["factual", "reasoning", "multi_hop", "comparison", "unanswerable"]

        # Sample random chunks
        chunks = await self._sample_chunks(db, sample_size * 2)
        if not chunks:
            logger.warning("No document chunks found for synthetic data generation")
            return []

        pairs = []
        per_type = max(1, sample_size // len(question_types))

        for qtype in question_types:
            type_pairs = await self._generate_type(chunks, qtype, per_type)
            pairs.extend(type_pairs)

        random.shuffle(pairs)
        logger.info(f"Generated {len(pairs)} synthetic Q&A pairs")
        return pairs[:sample_size]

    async def _sample_chunks(
        self, db: AsyncSession, n: int
    ) -> List[DocumentChunk]:
        """Sample random chunks from the database."""
        result = await db.execute(
            select(DocumentChunk)
            .order_by(func.random())
            .limit(n)
        )
        return list(result.scalars().all())

    async def _generate_type(
        self,
        chunks: List[DocumentChunk],
        question_type: str,
        count: int,
    ) -> List[SyntheticQAPair]:
        """Generate Q&A pairs of a specific type."""
        generators = {
            "factual": self._generate_factual,
            "reasoning": self._generate_reasoning,
            "multi_hop": self._generate_multi_hop,
            "comparison": self._generate_comparison,
            "unanswerable": self._generate_unanswerable,
        }

        generator = generators.get(question_type, self._generate_factual)
        pairs = []

        for i in range(min(count, len(chunks))):
            try:
                if question_type == "multi_hop" and len(chunks) > 1:
                    # Use two random chunks for multi-hop
                    selected = random.sample(chunks, min(2, len(chunks)))
                    pair = await generator(selected)
                elif question_type == "comparison" and len(chunks) > 1:
                    selected = random.sample(chunks, min(2, len(chunks)))
                    pair = await generator(selected)
                else:
                    pair = await generator([chunks[i % len(chunks)]])

                if pair:
                    pairs.append(pair)
            except Exception as e:
                logger.warning(f"Failed to generate {question_type} pair: {e}")

        return pairs

    async def _generate_factual(
        self, chunks: List[DocumentChunk]
    ) -> Optional[SyntheticQAPair]:
        """Generate a factual Q&A pair from a single chunk."""
        chunk = chunks[0]

        prompt = f"""Based on the following text, generate a factual question and its answer.
The question should be answerable DIRECTLY from the text.

Text:
{chunk.content[:2000]}

Format:
QUESTION: [your question]
ANSWER: [the answer, grounded in the text]
DIFFICULTY: easy/medium/hard"""

        response = await self.llm.generate(prompt)
        return self._parse_qa_pair(response, chunk.content, "factual")

    async def _generate_reasoning(
        self, chunks: List[DocumentChunk]
    ) -> Optional[SyntheticQAPair]:
        """Generate a reasoning Q&A pair that requires inference."""
        chunk = chunks[0]

        prompt = f"""Based on the following text, generate a question that requires
reasoning or inference (not just fact lookup).

Text:
{chunk.content[:2000]}

The question should require:
- Drawing conclusions from the text
- Understanding implications
- Making logical connections

Format:
QUESTION: [your reasoning question]
ANSWER: [the reasoned answer, grounded in the text]
DIFFICULTY: medium/hard"""

        response = await self.llm.generate(prompt)
        return self._parse_qa_pair(response, chunk.content, "reasoning")

    async def _generate_multi_hop(
        self, chunks: List[DocumentChunk]
    ) -> Optional[SyntheticQAPair]:
        """Generate a multi-hop Q&A pair requiring information from multiple chunks."""
        if len(chunks) < 2:
            return None

        combined_context = f"Passage 1:\n{chunks[0].content[:1000]}\n\nPassage 2:\n{chunks[1].content[:1000]}"

        prompt = f"""Based on the following TWO passages, generate a question that
requires information from BOTH passages to answer.

{combined_context}

The question must need facts from both passages to be answered correctly.

Format:
QUESTION: [your multi-hop question]
ANSWER: [answer combining information from both passages]
DIFFICULTY: hard"""

        response = await self.llm.generate(prompt)
        return self._parse_qa_pair(response, combined_context, "multi_hop")

    async def _generate_comparison(
        self, chunks: List[DocumentChunk]
    ) -> Optional[SyntheticQAPair]:
        """Generate a comparison Q&A pair."""
        if len(chunks) < 2:
            return None

        combined_context = f"Passage 1:\n{chunks[0].content[:1000]}\n\nPassage 2:\n{chunks[1].content[:1000]}"

        prompt = f"""Based on the following two passages, generate a comparison question.

{combined_context}

The question should ask to compare, contrast, or relate concepts from the passages.

Format:
QUESTION: [your comparison question]
ANSWER: [comparison answer using both passages]
DIFFICULTY: medium/hard"""

        response = await self.llm.generate(prompt)
        return self._parse_qa_pair(response, combined_context, "comparison")

    async def _generate_unanswerable(
        self, chunks: List[DocumentChunk]
    ) -> Optional[SyntheticQAPair]:
        """Generate a question that CANNOT be answered from the context."""
        chunk = chunks[0]

        prompt = f"""Based on the following text, generate a question that is RELATED
to the topic but CANNOT be answered from the text alone.

Text:
{chunk.content[:2000]}

The question should be plausible but require information not in the text.

Format:
QUESTION: [your unanswerable question]
ANSWER: This question cannot be answered from the provided context because [explanation]
DIFFICULTY: hard"""

        response = await self.llm.generate(prompt)
        return self._parse_qa_pair(response, chunk.content, "unanswerable")

    def _parse_qa_pair(
        self, response: str, context: str, question_type: str
    ) -> Optional[SyntheticQAPair]:
        """Parse the LLM response into a SyntheticQAPair."""
        question = ""
        answer = ""
        difficulty = "medium"

        for line in response.strip().split("\n"):
            line = line.strip()
            if line.startswith("QUESTION:"):
                question = line.split(":", 1)[1].strip()
            elif line.startswith("ANSWER:"):
                answer = line.split(":", 1)[1].strip()
            elif line.startswith("DIFFICULTY:"):
                difficulty = line.split(":", 1)[1].strip().lower()

        if question and answer:
            return SyntheticQAPair(
                question=question,
                expected_answer=answer,
                context=context[:3000],
                difficulty=difficulty,
                question_type=question_type,
            )

        return None
