"""
Main agent orchestrator that coordinates RAG, tools, reasoning, and self-reflection.

This is the brain of the agentic RAG system. It decides:
- When to search the knowledge base
- When to use tools (web search, calculator, code execution)
- When to ask clarifying questions
- How to decompose complex queries
- When to reflect and self-correct
"""

import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple
from uuid import UUID

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.reasoning import ChainOfThoughtReasoner
from app.agents.self_reflection import SelfReflectionEngine
from app.agents.tools import ToolRegistry
from app.config import get_settings
from app.core.embeddings import EmbeddingManager
from app.core.llm import LLMManager
from app.core.vector_store import VectorStore
from app.models.database import DocumentChunk
from app.models.schemas import (
    AgentAction,
    ChatResponse,
    ReasoningStep,
    Source,
)
from app.rag.generator import ResponseGenerator
from app.rag.query_decomposer import QueryDecomposer
from app.rag.retriever import AdvancedRetriever

settings = get_settings()


ORCHESTRATOR_SYSTEM_PROMPT = """You are an advanced AI agent that helps users by searching a knowledge base,
using tools, and reasoning step by step.

You have access to the following capabilities:
1. **Knowledge Base Search**: Search indexed documents for relevant information
2. **Web Search**: Search the internet for current information
3. **Calculator**: Evaluate mathematical expressions
4. **Code Executor**: Run Python code for data analysis or computation
5. **Graph Query**: Query the knowledge graph for entity relationships

Your decision process:
- For factual questions about indexed content → Search the knowledge base
- For current events or real-time data → Use web search
- For mathematical computations → Use calculator
- For data processing or complex logic → Use code executor
- For relationship questions → Use graph query
- For ambiguous questions → Ask for clarification
- For complex multi-part questions → Decompose into sub-questions

Always think step by step and explain your reasoning."""


class AgentOrchestrator:
    """
    Agentic RAG orchestrator that coordinates all components.
    
    Workflow:
    1. Analyze the query (complexity, intent)
    2. Plan the approach (direct answer, decompose, use tools)
    3. Execute the plan (search, tool calls, reasoning)
    4. Self-reflect and improve the response
    5. Return the final answer with sources and reasoning
    """

    def __init__(
        self,
        db: Optional[AsyncSession] = None,
        llm_manager: Optional[LLMManager] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
    ):
        self.llm = llm_manager or LLMManager()
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.vector_store = VectorStore(self.embedding_manager)
        self.retriever = AdvancedRetriever(self.vector_store, self.llm, self.embedding_manager)
        self.generator = ResponseGenerator(self.llm)
        self.decomposer = QueryDecomposer(self.llm)
        self.reasoner = ChainOfThoughtReasoner(self.llm)
        self.reflector = SelfReflectionEngine(self.llm)
        self.tools = ToolRegistry()

    async def process_query(
        self,
        db: AsyncSession,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        max_sources: int = 5,
        use_reflection: bool = True,
        use_graph_rag: bool = False,
    ) -> ChatResponse:
        """
        Process a user query through the full agentic pipeline.
        """
        start_time = time.time()
        reasoning_steps: List[ReasoningStep] = []
        tool_calls: List[Dict[str, Any]] = []
        all_sources: List[Source] = []
        step_counter = 0

        try:
            # Step 1: Analyze query intent and complexity
            step_counter += 1
            intent = await self._analyze_intent(query)
            reasoning_steps.append(ReasoningStep(
                step=step_counter,
                action=AgentAction.DECOMPOSE,
                thought=f"Query intent: {intent['intent']}. Complexity: {intent['complexity']}",
                confidence=intent.get("confidence", 0.8),
            ))

            # Step 2: Handle based on intent
            if intent["intent"] == "clarify":
                return ChatResponse(
                    message=intent["clarification_question"],
                    conversation_id=UUID(int=0),
                    reasoning_steps=reasoning_steps,
                    metadata={"intent": "clarification"},
                )

            # Step 3: For complex queries, decompose
            if intent["complexity"] == "complex":
                answer, sub_sources, sub_steps = await self._handle_complex_query(
                    db, query, conversation_history, max_sources
                )
                reasoning_steps.extend(sub_steps)
                all_sources.extend(sub_sources)
            else:
                # Step 4: Simple query - direct retrieval and generation
                answer, sub_sources, sub_steps = await self._handle_simple_query(
                    db, query, conversation_history, max_sources
                )
                reasoning_steps.extend(sub_steps)
                all_sources.extend(sub_sources)

            # Step 5: Execute any needed tool calls
            if intent.get("needs_tools"):
                for tool_name in intent["tools"]:
                    step_counter += 1
                    tool_result = await self._execute_tool(tool_name, query)
                    tool_calls.append({
                        "tool": tool_name,
                        "input": query,
                        "output": tool_result,
                    })
                    reasoning_steps.append(ReasoningStep(
                        step=step_counter,
                        action=self._map_tool_action(tool_name),
                        thought=f"Using {tool_name} for additional information",
                        result=tool_result[:500],
                    ))

                    # Augment the answer with tool results if relevant
                    if tool_result and "Error" not in tool_result:
                        answer = await self._augment_with_tool_result(
                            query, answer, tool_name, tool_result
                        )

            # Step 6: Graph RAG augmentation
            if use_graph_rag:
                step_counter += 1
                try:
                    from app.graph_rag.graph_retriever import GraphRetriever
                    graph_retriever = GraphRetriever()
                    graph_context = await graph_retriever.retrieve(db, query)
                    if graph_context:
                        answer = await self._augment_with_graph(query, answer, graph_context)
                        reasoning_steps.append(ReasoningStep(
                            step=step_counter,
                            action=AgentAction.GRAPH_QUERY,
                            thought="Augmented answer with knowledge graph relationships",
                            result=f"Found {len(graph_context.get('entities', []))} relevant entities",
                        ))
                except Exception as e:
                    logger.warning(f"Graph RAG augmentation failed: {e}")

            # Step 7: Self-reflection and improvement
            if use_reflection and all_sources:
                step_counter += 1
                context = "\n".join(s.content for s in all_sources[:5])
                reflection = await self.reflector.reflect_and_improve(
                    query, answer, context
                )

                if reflection.improved_answer:
                    answer = reflection.improved_answer

                reasoning_steps.append(ReasoningStep(
                    step=step_counter,
                    action=AgentAction.REFLECT,
                    thought=f"Self-reflection: confidence={reflection.confidence:.2f}, "
                            f"iterations={reflection.iterations}",
                    result=f"Issues found: {len(reflection.issues)}",
                    confidence=reflection.confidence,
                ))

            elapsed_ms = (time.time() - start_time) * 1000

            return ChatResponse(
                message=answer,
                conversation_id=UUID(int=0),  # Will be set by the route handler
                sources=all_sources,
                reasoning_steps=reasoning_steps,
                tool_calls=tool_calls,
                metadata={
                    "intent": intent["intent"],
                    "complexity": intent["complexity"],
                    "latency_ms": round(elapsed_ms, 2),
                    "total_sources": len(all_sources),
                },
            )

        except Exception as e:
            logger.error(f"Agent orchestration error: {e}")
            raise

    async def _analyze_intent(self, query: str) -> Dict[str, Any]:
        """Analyze the user's query to determine intent and complexity."""
        prompt = f"""Analyze this user query and determine:

Query: {query}

Respond in this EXACT format:
INTENT: question/clarify/calculate/code/compare
COMPLEXITY: simple/complex
NEEDS_TOOLS: true/false
TOOLS: [comma-separated tool names if needed, or "none"]
CONFIDENCE: 0.X
CLARIFICATION: [question to ask if intent is "clarify", otherwise "none"]

Rules:
- "question": Factual question answerable from knowledge base
- "clarify": Query is too vague, need more info
- "calculate": Needs mathematical computation
- "code": Needs code execution
- "compare": Comparing multiple entities
- "complex": Multi-hop or multi-part question
- Tools: calculator, code_executor, web_search"""

        response = await self.llm.generate(prompt)

        result = {
            "intent": "question",
            "complexity": "simple",
            "needs_tools": False,
            "tools": [],
            "confidence": 0.8,
            "clarification_question": "",
        }

        for line in response.strip().split("\n"):
            line = line.strip()
            if line.startswith("INTENT:"):
                result["intent"] = line.split(":")[1].strip().lower()
            elif line.startswith("COMPLEXITY:"):
                result["complexity"] = line.split(":")[1].strip().lower()
            elif line.startswith("NEEDS_TOOLS:"):
                result["needs_tools"] = "true" in line.lower()
            elif line.startswith("TOOLS:"):
                tools = line.split(":")[1].strip()
                if tools.lower() != "none":
                    result["tools"] = [t.strip() for t in tools.split(",") if t.strip()]
            elif line.startswith("CONFIDENCE:"):
                try:
                    result["confidence"] = float(line.split(":")[1].strip())
                except ValueError:
                    pass
            elif line.startswith("CLARIFICATION:"):
                clarification = line.split(":", 1)[1].strip()
                if clarification.lower() != "none":
                    result["clarification_question"] = clarification

        return result

    async def _handle_simple_query(
        self,
        db: AsyncSession,
        query: str,
        history: Optional[List[Dict[str, str]]],
        max_sources: int,
    ) -> Tuple[str, List[Source], List[ReasoningStep]]:
        """Handle a simple, single-step query."""
        steps = []

        # Retrieve relevant chunks
        results = await self.retriever.retrieve(
            db, query, k=max_sources, strategy="hybrid"
        )

        sources = self._build_sources(results)

        steps.append(ReasoningStep(
            step=1,
            action=AgentAction.SEARCH,
            thought=f"Searched knowledge base, found {len(results)} relevant chunks",
            result=f"Top score: {results[0][1]:.3f}" if results else "No results",
        ))

        # Generate response
        response = await self.generator.generate(query, results, history)

        steps.append(ReasoningStep(
            step=2,
            action=AgentAction.SYNTHESIZE,
            thought="Generated response from retrieved context",
        ))

        return response, sources, steps

    async def _handle_complex_query(
        self,
        db: AsyncSession,
        query: str,
        history: Optional[List[Dict[str, str]]],
        max_sources: int,
    ) -> Tuple[str, List[Source], List[ReasoningStep]]:
        """Handle a complex, multi-step query with decomposition."""
        steps = []

        # Decompose the query
        decomposed = await self.decomposer.decompose(query)
        steps.append(ReasoningStep(
            step=1,
            action=AgentAction.DECOMPOSE,
            thought=f"Decomposed into {len(decomposed.sub_queries)} sub-queries ({decomposed.strategy})",
        ))

        # Process each sub-query
        sub_answers = []
        all_sources = []

        for i, sub_query in enumerate(decomposed.sub_queries):
            # Check dependencies
            context = ""
            if sub_query.depends_on:
                context = "\n".join(
                    f"Previous finding: {sub_answers[dep]['answer']}"
                    for dep in sub_query.depends_on
                    if dep < len(sub_answers)
                )

            # Retrieve for sub-query
            augmented_query = f"{sub_query.query}\n{context}" if context else sub_query.query
            results = await self.retriever.retrieve(
                db, augmented_query, k=max_sources, strategy="hybrid"
            )

            sources = self._build_sources(results)
            all_sources.extend(sources)

            # Generate sub-answer
            sub_response = await self.generator.generate(sub_query.query, results, history)
            sub_answers.append({"query": sub_query.query, "answer": sub_response})

            steps.append(ReasoningStep(
                step=i + 2,
                action=AgentAction.SEARCH,
                thought=f"Sub-query {i+1}: {sub_query.query[:100]}",
                result=sub_response[:200],
            ))

        # Merge answers
        final_answer = await self.decomposer.merge_answers(query, sub_answers)

        steps.append(ReasoningStep(
            step=len(decomposed.sub_queries) + 2,
            action=AgentAction.SYNTHESIZE,
            thought="Synthesized final answer from all sub-query results",
        ))

        # Deduplicate sources
        seen_ids = set()
        unique_sources = []
        for source in all_sources:
            if source.chunk_id not in seen_ids:
                seen_ids.add(source.chunk_id)
                unique_sources.append(source)

        return final_answer, unique_sources[:max_sources], steps

    async def _execute_tool(self, tool_name: str, query: str) -> str:
        """Execute a specific tool."""
        tool = self.tools.get(tool_name)
        if not tool:
            return f"Tool '{tool_name}' not found"

        # Determine tool input from query
        if tool_name == "calculator":
            # Extract mathematical expression from query
            expr = await self._extract_tool_input(query, tool_name)
            return await tool.execute(expression=expr)
        elif tool_name == "code_executor":
            code = await self._extract_tool_input(query, tool_name)
            return await tool.execute(code=code)
        elif tool_name == "web_search":
            return await tool.execute(query=query)
        else:
            return await tool.execute(query=query)

    async def _extract_tool_input(self, query: str, tool_name: str) -> str:
        """Use LLM to extract the appropriate input for a tool from the query."""
        prompt = f"""Extract the input for the {tool_name} tool from this query.

Query: {query}

{"Return ONLY the mathematical expression." if tool_name == "calculator" else "Return ONLY the Python code to execute."}"""

        return await self.llm.generate(prompt)

    async def _augment_with_tool_result(
        self,
        query: str,
        current_answer: str,
        tool_name: str,
        tool_result: str,
    ) -> str:
        """Augment the current answer with tool results."""
        prompt = f"""Integrate the following tool result into the answer.

Question: {query}

Current Answer:
{current_answer}

{tool_name} result:
{tool_result}

Provide an updated answer that naturally incorporates this information:"""

        return await self.llm.generate(prompt)

    async def _augment_with_graph(
        self,
        query: str,
        current_answer: str,
        graph_context: Dict[str, Any],
    ) -> str:
        """Augment answer with knowledge graph information."""
        entities = graph_context.get("entities", [])
        relations = graph_context.get("relations", [])

        graph_info = "Knowledge Graph findings:\n"
        for entity in entities[:10]:
            graph_info += f"- Entity: {entity['name']} ({entity['type']})\n"
        for relation in relations[:10]:
            graph_info += f"- {relation['source']} --[{relation['type']}]--> {relation['target']}\n"

        prompt = f"""Enhance this answer with the following knowledge graph relationships.

Question: {query}

Current Answer:
{current_answer}

{graph_info}

Provide an enhanced answer that incorporates relevant relationships:"""

        return await self.llm.generate(prompt)

    def _build_sources(self, results: List[Tuple[DocumentChunk, float]]) -> List[Source]:
        """Build source objects from retrieval results."""
        sources = []
        for chunk, score in results:
            sources.append(Source(
                chunk_id=chunk.id,
                document_title=chunk.metadata_.get("title", "Unknown") if chunk.metadata_ else "Unknown",
                content=chunk.content,
                score=score,
                metadata=chunk.metadata_ or {},
            ))
        return sources

    def _map_tool_action(self, tool_name: str) -> AgentAction:
        """Map tool name to agent action."""
        mapping = {
            "calculator": AgentAction.CALCULATE,
            "code_executor": AgentAction.CODE_EXECUTE,
            "web_search": AgentAction.WEB_SEARCH,
            "summarizer": AgentAction.SYNTHESIZE,
        }
        return mapping.get(tool_name, AgentAction.SEARCH)
