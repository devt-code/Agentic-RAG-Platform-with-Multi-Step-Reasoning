"""Query decomposition for complex multi-hop questions."""

from typing import Any, Dict, List, Optional

from loguru import logger
from pydantic import BaseModel, Field

from app.core.llm import LLMManager


class SubQuery(BaseModel):
    """A decomposed sub-query."""
    query: str = Field(description="The sub-query text")
    depends_on: List[int] = Field(default_factory=list, description="Indices of sub-queries this depends on")
    reasoning: str = Field(default="", description="Why this sub-query is needed")


class DecomposedQuery(BaseModel):
    """Result of query decomposition."""
    original_query: str
    is_complex: bool = Field(description="Whether the query required decomposition")
    sub_queries: List[SubQuery] = Field(default_factory=list)
    strategy: str = Field(default="direct", description="Decomposition strategy used")


class QueryDecomposer:
    """
    Decompose complex multi-hop questions into simpler sub-queries.
    
    Supports strategies:
    - Direct: Simple questions, no decomposition needed
    - Sequential: Sub-queries that build on each other
    - Parallel: Independent sub-queries that can be answered simultaneously
    - Comparative: Questions comparing multiple entities
    - Causal: Questions about cause-and-effect relationships
    """

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self.llm = llm_manager or LLMManager(temperature=0.0)

    async def decompose(self, query: str) -> DecomposedQuery:
        """Analyze and decompose a query if it's complex."""
        # First, determine if decomposition is needed
        complexity = await self._assess_complexity(query)

        if not complexity["is_complex"]:
            return DecomposedQuery(
                original_query=query,
                is_complex=False,
                sub_queries=[SubQuery(query=query, reasoning="Simple direct query")],
                strategy="direct",
            )

        # Decompose the complex query
        sub_queries = await self._decompose_query(query, complexity["strategy"])

        return DecomposedQuery(
            original_query=query,
            is_complex=True,
            sub_queries=sub_queries,
            strategy=complexity["strategy"],
        )

    async def _assess_complexity(self, query: str) -> Dict[str, Any]:
        """Assess whether a query needs decomposition."""
        prompt = f"""Analyze this question and determine if it requires multi-step reasoning.

Question: {query}

Respond in this exact format (no extra text):
IS_COMPLEX: true/false
STRATEGY: direct/sequential/parallel/comparative/causal
REASON: Brief explanation

Rules:
- "direct": Simple factual question answerable in one step
- "sequential": Multi-hop question where each step depends on previous
- "parallel": Question with multiple independent parts
- "comparative": Comparing two or more things
- "causal": Asking about causes, effects, or implications"""

        response = await self.llm.generate(prompt)

        is_complex = False
        strategy = "direct"

        for line in response.strip().split("\n"):
            line = line.strip()
            if line.startswith("IS_COMPLEX:"):
                is_complex = "true" in line.lower()
            elif line.startswith("STRATEGY:"):
                strategy = line.split(":", 1)[1].strip().lower()

        return {"is_complex": is_complex, "strategy": strategy}

    async def _decompose_query(self, query: str, strategy: str) -> List[SubQuery]:
        """Decompose a complex query into sub-queries based on strategy."""
        prompt = f"""Decompose this complex question into simpler sub-questions.
Strategy: {strategy}

Question: {query}

Rules:
- Create 2-4 sub-questions that together answer the original question
- For "sequential" strategy: later questions may depend on earlier answers
- For "parallel" strategy: questions should be independent
- For "comparative" strategy: one question per entity being compared, plus a comparison question
- For "causal" strategy: identify cause, mechanism, and effect questions

Format each sub-question as:
Q[N]: <question>
DEPENDS: <comma-separated indices of dependencies, or "none">
REASON: <why this sub-question is needed>"""

        response = await self.llm.generate(prompt)
        sub_queries = self._parse_sub_queries(response)

        if not sub_queries:
            # Fallback: return original query
            sub_queries = [SubQuery(query=query, reasoning="Decomposition failed, using original")]

        logger.info(f"Decomposed '{query[:80]}...' into {len(sub_queries)} sub-queries ({strategy})")
        return sub_queries

    def _parse_sub_queries(self, response: str) -> List[SubQuery]:
        """Parse the LLM response into SubQuery objects."""
        sub_queries = []
        current_query = None
        current_depends = []
        current_reason = ""

        for line in response.strip().split("\n"):
            line = line.strip()
            if not line:
                continue

            if line.startswith("Q[") or line.startswith("Q "):
                # Save previous query
                if current_query:
                    sub_queries.append(SubQuery(
                        query=current_query,
                        depends_on=current_depends,
                        reasoning=current_reason,
                    ))

                # Parse new query
                parts = line.split(":", 1)
                current_query = parts[1].strip() if len(parts) > 1 else line
                current_depends = []
                current_reason = ""

            elif line.startswith("DEPENDS:"):
                deps = line.split(":", 1)[1].strip()
                if deps.lower() != "none":
                    try:
                        current_depends = [int(d.strip()) - 1 for d in deps.split(",") if d.strip().isdigit()]
                    except ValueError:
                        current_depends = []

            elif line.startswith("REASON:"):
                current_reason = line.split(":", 1)[1].strip()

        # Save last query
        if current_query:
            sub_queries.append(SubQuery(
                query=current_query,
                depends_on=current_depends,
                reasoning=current_reason,
            ))

        return sub_queries

    async def merge_answers(
        self,
        original_query: str,
        sub_answers: List[Dict[str, str]],
    ) -> str:
        """Merge sub-query answers into a comprehensive final answer."""
        answers_text = "\n".join(
            f"Sub-question: {a['query']}\nAnswer: {a['answer']}\n"
            for a in sub_answers
        )

        prompt = f"""Synthesize the following sub-answers into a comprehensive response to the original question.

Original Question: {original_query}

Sub-answers:
{answers_text}

Provide a unified, coherent answer that:
1. Addresses the original question completely
2. Integrates information from all sub-answers
3. Maintains proper citations from the sub-answers
4. Highlights any contradictions or gaps found"""

        return await self.llm.generate(prompt)
