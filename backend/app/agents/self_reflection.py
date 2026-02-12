"""Self-reflection and self-correction engine for improving agent responses."""

from typing import Any, Dict, List, Optional

from loguru import logger
from pydantic import BaseModel, Field

from app.core.llm import LLMManager


class ReflectionResult(BaseModel):
    """Result of a self-reflection cycle."""
    original_answer: str
    is_satisfactory: bool
    issues: List[str] = Field(default_factory=list)
    improved_answer: Optional[str] = None
    confidence: float = 0.0
    iterations: int = 0


class SelfReflectionEngine:
    """
    Self-reflection and self-correction engine.
    
    The engine:
    1. Evaluates the quality of a generated response
    2. Identifies issues (factual errors, missing info, contradictions)
    3. Iteratively improves the response
    4. Provides confidence scoring
    """

    def __init__(
        self,
        llm_manager: Optional[LLMManager] = None,
        max_iterations: int = 3,
    ):
        self.llm = llm_manager or LLMManager(temperature=0.1)
        self.max_iterations = max_iterations

    async def reflect_and_improve(
        self,
        query: str,
        answer: str,
        context: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> ReflectionResult:
        """
        Reflect on an answer and iteratively improve it.
        
        Process:
        1. Critique the answer for issues
        2. If issues found, generate improved answer
        3. Repeat until satisfactory or max iterations reached
        """
        current_answer = answer
        all_issues = []
        iteration = 0

        for iteration in range(self.max_iterations):
            # Step 1: Critique
            critique = await self._critique(query, current_answer, context)

            if critique["is_satisfactory"]:
                logger.info(f"Answer satisfactory after {iteration + 1} iterations")
                return ReflectionResult(
                    original_answer=answer,
                    is_satisfactory=True,
                    issues=all_issues,
                    improved_answer=current_answer if current_answer != answer else None,
                    confidence=critique["confidence"],
                    iterations=iteration + 1,
                )

            all_issues.extend(critique["issues"])

            # Step 2: Improve
            current_answer = await self._improve(
                query, current_answer, context, critique["issues"]
            )

            logger.info(f"Reflection iteration {iteration + 1}: {len(critique['issues'])} issues found")

        # Final evaluation after max iterations
        final_critique = await self._critique(query, current_answer, context)

        return ReflectionResult(
            original_answer=answer,
            is_satisfactory=final_critique["is_satisfactory"],
            issues=all_issues,
            improved_answer=current_answer if current_answer != answer else None,
            confidence=final_critique["confidence"],
            iterations=self.max_iterations,
        )

    async def _critique(
        self,
        query: str,
        answer: str,
        context: str,
    ) -> Dict[str, Any]:
        """Critique an answer for quality issues."""
        prompt = f"""Critically evaluate this answer to the question.

Question: {query}

Context (source of truth):
{context[:3000]}

Answer to evaluate:
{answer}

Evaluate the answer on these criteria:
1. **Factual Accuracy**: Is the answer supported by the context? Any hallucinations?
2. **Completeness**: Does it address all aspects of the question?
3. **Coherence**: Is the answer well-structured and logical?
4. **Citation Quality**: Are sources properly referenced?
5. **Relevance**: Does it stay on topic?

Format your response EXACTLY as:
IS_SATISFACTORY: true/false
CONFIDENCE: 0.X (0 to 1)
ISSUES:
- [issue 1]
- [issue 2]
...
(or "none" if no issues)"""

        response = await self.llm.generate(prompt)
        return self._parse_critique(response)

    def _parse_critique(self, response: str) -> Dict[str, Any]:
        """Parse critique response into structured format."""
        result = {
            "is_satisfactory": False,
            "confidence": 0.5,
            "issues": [],
        }

        lines = response.strip().split("\n")
        in_issues = False

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if line.startswith("IS_SATISFACTORY:"):
                result["is_satisfactory"] = "true" in line.lower()
            elif line.startswith("CONFIDENCE:"):
                try:
                    result["confidence"] = float(line.split(":")[1].strip())
                except ValueError:
                    pass
            elif line.startswith("ISSUES:"):
                in_issues = True
            elif in_issues and line.startswith("- "):
                issue = line[2:].strip()
                if issue.lower() != "none":
                    result["issues"].append(issue)
            elif in_issues and line.lower() == "none":
                in_issues = False

        return result

    async def _improve(
        self,
        query: str,
        answer: str,
        context: str,
        issues: List[str],
    ) -> str:
        """Generate an improved answer addressing identified issues."""
        issues_text = "\n".join(f"- {issue}" for issue in issues)

        prompt = f"""Improve this answer by addressing the identified issues.

Question: {query}

Context (source of truth):
{context[:3000]}

Current Answer:
{answer}

Issues to Fix:
{issues_text}

Requirements:
1. Fix all identified issues
2. Keep information that was correct
3. Stay grounded in the context
4. Maintain proper citations using [Source N] format
5. Be comprehensive but concise

Provide the improved answer:"""

        return await self.llm.generate(prompt)

    async def verify_facts(
        self,
        answer: str,
        context: str,
    ) -> Dict[str, Any]:
        """Verify factual claims in an answer against the context."""
        prompt = f"""Extract and verify each factual claim in this answer against the context.

Answer:
{answer}

Context:
{context[:3000]}

For each claim, determine if it is:
- SUPPORTED: Directly supported by the context
- UNSUPPORTED: Not mentioned in the context (potential hallucination)
- CONTRADICTED: Contradicts the context

Format:
CLAIM: [extracted claim]
STATUS: SUPPORTED/UNSUPPORTED/CONTRADICTED
EVIDENCE: [relevant context quote or "none"]

---
(repeat for each claim)

SUMMARY:
TOTAL_CLAIMS: X
SUPPORTED: X
UNSUPPORTED: X
CONTRADICTED: X
FACTUALITY_SCORE: 0.X"""

        response = await self.llm.generate(prompt)

        # Parse summary scores
        factuality_score = 0.5
        for line in response.strip().split("\n"):
            if "FACTUALITY_SCORE:" in line:
                try:
                    factuality_score = float(line.split(":")[1].strip())
                except ValueError:
                    pass

        return {
            "full_analysis": response,
            "factuality_score": factuality_score,
        }
