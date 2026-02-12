"""Response generation with context-aware prompting and citation support."""

from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from loguru import logger

from app.core.llm import LLMManager
from app.models.database import DocumentChunk


SYSTEM_PROMPT = """You are an advanced AI assistant with access to a knowledge base.
Your responses should be:
1. Accurate and grounded in the provided context
2. Well-structured with clear reasoning
3. Transparent about uncertainty or gaps in knowledge
4. Include citations referencing the source documents when possible

When you cannot find relevant information in the context, clearly state that and provide
your best general knowledge response, noting it's not from the knowledge base.

Use [Source N] notation to cite specific sources."""


class ResponseGenerator:
    """Generate responses with context from retrieved documents."""

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self.llm = llm_manager or LLMManager()

    async def generate(
        self,
        query: str,
        context_chunks: List[Tuple[DocumentChunk, float]],
        history: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Generate a response using retrieved context."""
        context = self._format_context(context_chunks)

        prompt = self._build_prompt(query, context)

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=system_prompt or SYSTEM_PROMPT,
            history=history,
        )

        return response

    async def generate_stream(
        self,
        query: str,
        context_chunks: List[Tuple[DocumentChunk, float]],
        history: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream a response using retrieved context."""
        context = self._format_context(context_chunks)
        prompt = self._build_prompt(query, context)

        async for chunk in self.llm.generate_stream(
            prompt=prompt,
            system_prompt=system_prompt or SYSTEM_PROMPT,
            history=history,
        ):
            yield chunk

    async def generate_with_chain_of_thought(
        self,
        query: str,
        context_chunks: List[Tuple[DocumentChunk, float]],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Generate a response with explicit chain-of-thought reasoning."""
        context = self._format_context(context_chunks)

        cot_prompt = f"""Given the following context and question, reason step by step to arrive at the answer.

Context:
{context}

Question: {query}

Please structure your response as follows:

**Reasoning:**
1. [First reasoning step]
2. [Second reasoning step]
...

**Answer:**
[Your comprehensive answer with citations]

**Confidence:** [High/Medium/Low] - [Brief explanation of confidence level]"""

        response = await self.llm.generate(
            prompt=cot_prompt,
            system_prompt=SYSTEM_PROMPT,
            history=history,
        )

        # Parse the structured response
        reasoning = ""
        answer = ""
        confidence = "medium"

        parts = response.split("**Answer:**")
        if len(parts) == 2:
            reasoning = parts[0].replace("**Reasoning:**", "").strip()
            answer_parts = parts[1].split("**Confidence:**")
            answer = answer_parts[0].strip()
            if len(answer_parts) == 2:
                confidence = answer_parts[1].strip().lower()
        else:
            answer = response

        return {
            "reasoning": reasoning,
            "answer": answer,
            "confidence": confidence,
        }

    def _format_context(self, context_chunks: List[Tuple[DocumentChunk, float]]) -> str:
        """Format retrieved chunks into a context string with source labels."""
        if not context_chunks:
            return "No relevant context found in the knowledge base."

        context_parts = []
        for i, (chunk, score) in enumerate(context_chunks, 1):
            source_info = ""
            if chunk.metadata_:
                source_info = f" (Source: {chunk.metadata_.get('source', 'Unknown')})"

            context_parts.append(
                f"[Source {i}]{source_info} (Relevance: {score:.2f}):\n{chunk.content}"
            )

        return "\n\n---\n\n".join(context_parts)

    def _build_prompt(self, query: str, context: str) -> str:
        """Build the final prompt combining query and context."""
        return f"""Based on the following context from our knowledge base, answer the question.

Context:
{context}

Question: {query}

Provide a comprehensive answer based on the context. Cite sources using [Source N] notation."""
