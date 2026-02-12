"""Chain-of-thought reasoning engine for multi-step problem solving."""

from typing import Any, Dict, List, Optional

from loguru import logger
from pydantic import BaseModel, Field

from app.core.llm import LLMManager
from app.models.schemas import AgentAction, ReasoningStep


class ThoughtStep(BaseModel):
    """A single step in the chain of thought."""
    thought: str = Field(description="The reasoning for this step")
    action: str = Field(description="The action to take")
    action_input: str = Field(default="", description="Input for the action")
    observation: str = Field(default="", description="Result of the action")


class ChainOfThoughtReasoner:
    """
    Implements chain-of-thought reasoning for complex queries.
    
    The reasoner:
    1. Analyzes the question to determine required steps
    2. Plans a sequence of thought-action-observation cycles
    3. Maintains context across steps
    4. Synthesizes a final answer from all observations
    """

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self.llm = llm_manager or LLMManager(temperature=0.2)

    async def reason(
        self,
        query: str,
        available_tools: List[Dict[str, str]],
        context: str = "",
        max_steps: int = 5,
    ) -> Dict[str, Any]:
        """
        Execute chain-of-thought reasoning.
        
        Returns a plan of reasoning steps with actions to take.
        """
        tools_desc = "\n".join(
            f"- {t['name']}: {t['description']}" for t in available_tools
        )

        plan_prompt = f"""You are a reasoning engine that solves complex questions step by step.

Available tools:
{tools_desc}
- rag_search: Search the knowledge base for relevant information
- graph_query: Query the knowledge graph for entity relationships
- respond: Provide the final answer to the user

Context from knowledge base:
{context if context else "No context yet - you may need to search first."}

Question: {query}

Plan your reasoning as a sequence of THOUGHT → ACTION → ACTION_INPUT steps.

Format:
STEP 1:
THOUGHT: [Your reasoning about what to do]
ACTION: [tool name to use]
ACTION_INPUT: [input for the tool]

STEP 2:
THOUGHT: [Your reasoning based on potential results]
ACTION: [next tool to use]
ACTION_INPUT: [input for the tool]

...

FINAL STEP:
THOUGHT: [How to synthesize all information]
ACTION: respond
ACTION_INPUT: [comprehensive answer]

Important:
- Use {max_steps} steps or fewer
- Always end with a "respond" action
- Each step should build on previous observations
- Use rag_search for knowledge base queries
- Use calculator for math, code_executor for code tasks
- Use web_search only when knowledge base lacks current information"""

        response = await self.llm.generate(plan_prompt)
        steps = self._parse_reasoning_steps(response)

        logger.info(f"Generated {len(steps)} reasoning steps for query: {query[:80]}...")
        return {
            "query": query,
            "steps": steps,
            "raw_plan": response,
        }

    def _parse_reasoning_steps(self, response: str) -> List[ReasoningStep]:
        """Parse the LLM response into structured reasoning steps."""
        steps = []
        current_thought = ""
        current_action = ""
        current_input = ""
        step_num = 0

        for line in response.strip().split("\n"):
            line = line.strip()
            if not line:
                continue

            if line.upper().startswith("STEP") or line.upper().startswith("FINAL"):
                # Save previous step
                if current_thought and current_action:
                    step_num += 1
                    steps.append(ReasoningStep(
                        step=step_num,
                        action=self._map_action(current_action),
                        thought=current_thought,
                        result=current_input,
                    ))
                current_thought = ""
                current_action = ""
                current_input = ""

            elif line.upper().startswith("THOUGHT:"):
                current_thought = line.split(":", 1)[1].strip()
            elif line.upper().startswith("ACTION:"):
                current_action = line.split(":", 1)[1].strip()
            elif line.upper().startswith("ACTION_INPUT:"):
                current_input = line.split(":", 1)[1].strip()

        # Save last step
        if current_thought and current_action:
            step_num += 1
            steps.append(ReasoningStep(
                step=step_num,
                action=self._map_action(current_action),
                thought=current_thought,
                result=current_input,
            ))

        return steps

    def _map_action(self, action: str) -> AgentAction:
        """Map action string to AgentAction enum."""
        action_map = {
            "rag_search": AgentAction.SEARCH,
            "search": AgentAction.SEARCH,
            "web_search": AgentAction.WEB_SEARCH,
            "calculator": AgentAction.CALCULATE,
            "code_executor": AgentAction.CODE_EXECUTE,
            "code_execute": AgentAction.CODE_EXECUTE,
            "respond": AgentAction.SYNTHESIZE,
            "synthesize": AgentAction.SYNTHESIZE,
            "clarify": AgentAction.CLARIFY,
            "graph_query": AgentAction.GRAPH_QUERY,
            "reflect": AgentAction.REFLECT,
            "decompose": AgentAction.DECOMPOSE,
        }
        return action_map.get(action.lower().strip(), AgentAction.SYNTHESIZE)

    async def evaluate_plan(
        self,
        query: str,
        steps: List[ReasoningStep],
    ) -> Dict[str, Any]:
        """Evaluate the quality of a reasoning plan before execution."""
        steps_text = "\n".join(
            f"Step {s.step}: {s.action.value} - {s.thought}" for s in steps
        )

        prompt = f"""Evaluate this reasoning plan for the question.

Question: {query}

Plan:
{steps_text}

Evaluate on:
1. COMPLETENESS: Does the plan address all aspects of the question? (0-1)
2. EFFICIENCY: Are there unnecessary steps? (0-1, higher = more efficient)
3. CORRECTNESS: Is the reasoning logic sound? (0-1)

Format:
COMPLETENESS: 0.X
EFFICIENCY: 0.X
CORRECTNESS: 0.X
SUGGESTION: [any improvement suggestion or "none"]"""

        response = await self.llm.generate(prompt)

        evaluation = {"completeness": 0.5, "efficiency": 0.5, "correctness": 0.5, "suggestion": ""}

        for line in response.strip().split("\n"):
            line = line.strip()
            try:
                if line.startswith("COMPLETENESS:"):
                    evaluation["completeness"] = float(line.split(":")[1].strip())
                elif line.startswith("EFFICIENCY:"):
                    evaluation["efficiency"] = float(line.split(":")[1].strip())
                elif line.startswith("CORRECTNESS:"):
                    evaluation["correctness"] = float(line.split(":")[1].strip())
                elif line.startswith("SUGGESTION:"):
                    evaluation["suggestion"] = line.split(":", 1)[1].strip()
            except (ValueError, IndexError):
                continue

        return evaluation
