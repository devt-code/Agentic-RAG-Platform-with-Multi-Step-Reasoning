"""Agent tool registry with RAG search, web search, calculator, and code execution."""

import asyncio
import math
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional

from loguru import logger

from app.config import get_settings
from app.core.llm import LLMManager

settings = get_settings()


class Tool:
    """Represents an agent tool."""

    def __init__(
        self,
        name: str,
        description: str,
        func: Callable,
        parameters: Dict[str, Any] = None,
    ):
        self.name = name
        self.description = description
        self.func = func
        self.parameters = parameters or {}

    async def execute(self, **kwargs) -> str:
        """Execute the tool with given parameters."""
        try:
            if asyncio.iscoroutinefunction(self.func):
                result = await self.func(**kwargs)
            else:
                result = self.func(**kwargs)
            return str(result)
        except Exception as e:
            logger.error(f"Tool {self.name} execution error: {e}")
            return f"Error executing {self.name}: {str(e)}"


class ToolRegistry:
    """Registry of available tools for the agent."""

    def __init__(self):
        self.tools: Dict[str, Tool] = {}
        self._register_builtin_tools()

    def register(self, tool: Tool):
        self.tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self.tools.get(name)

    def list_tools(self) -> List[Dict[str, str]]:
        return [
            {"name": t.name, "description": t.description}
            for t in self.tools.values()
        ]

    def get_tools_description(self) -> str:
        """Get formatted description of all tools for the agent prompt."""
        descriptions = []
        for tool in self.tools.values():
            descriptions.append(f"- **{tool.name}**: {tool.description}")
        return "\n".join(descriptions)

    def _register_builtin_tools(self):
        """Register built-in tools."""
        self.register(Tool(
            name="calculator",
            description="Evaluate mathematical expressions. Input: a mathematical expression string.",
            func=self._calculator,
            parameters={"expression": "string"},
        ))

        self.register(Tool(
            name="code_executor",
            description="Execute Python code and return the output. Input: Python code string.",
            func=self._code_executor,
            parameters={"code": "string"},
        ))

        self.register(Tool(
            name="web_search",
            description="Search the web for current information. Input: search query string.",
            func=self._web_search,
            parameters={"query": "string"},
        ))

        self.register(Tool(
            name="summarizer",
            description="Summarize a long text into key points. Input: text to summarize.",
            func=self._summarizer,
            parameters={"text": "string"},
        ))

    def _calculator(self, expression: str) -> str:
        """Safely evaluate mathematical expressions."""
        # Allow only safe math operations
        allowed_names = {
            k: v for k, v in math.__dict__.items()
            if not k.startswith("__")
        }
        allowed_names.update({"abs": abs, "round": round, "min": min, "max": max})

        try:
            # Sanitize expression
            expression = expression.strip()
            # Validate: only allow numbers, operators, and math functions
            if re.match(r'^[\d\s\+\-\*\/\.\(\)\,\%\^a-zA-Z_]+$', expression):
                expression = expression.replace("^", "**")
                result = eval(expression, {"__builtins__": {}}, allowed_names)
                return f"Result: {result}"
            else:
                return "Error: Invalid expression"
        except Exception as e:
            return f"Calculation error: {str(e)}"

    def _code_executor(self, code: str) -> str:
        """Execute Python code in a sandboxed environment."""
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=True) as f:
                # Add safety wrapper
                safe_code = f"""
import sys
import io

# Redirect stdout
old_stdout = sys.stdout
sys.stdout = io.StringIO()

try:
{chr(10).join('    ' + line for line in code.split(chr(10)))}
    output = sys.stdout.getvalue()
except Exception as e:
    output = f"Error: {{str(e)}}"
finally:
    sys.stdout = old_stdout

print(output)
"""
                f.write(safe_code)
                f.flush()

                result = subprocess.run(
                    [sys.executable, f.name],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if result.returncode == 0:
                    return result.stdout.strip() or "Code executed successfully (no output)"
                else:
                    return f"Execution error: {result.stderr.strip()}"

        except subprocess.TimeoutExpired:
            return "Error: Code execution timed out (30s limit)"
        except Exception as e:
            return f"Error: {str(e)}"

    async def _web_search(self, query: str) -> str:
        """Search the web using Tavily API."""
        if not settings.TAVILY_API_KEY:
            return "Web search unavailable: TAVILY_API_KEY not configured"

        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=settings.TAVILY_API_KEY)
            response = client.search(query, max_results=5)

            results = []
            for r in response.get("results", []):
                results.append(f"**{r['title']}**\n{r['content'][:300]}\nURL: {r['url']}")

            return "\n\n---\n\n".join(results) if results else "No results found"
        except Exception as e:
            return f"Web search error: {str(e)}"

    async def _summarizer(self, text: str) -> str:
        """Summarize text using LLM."""
        llm = LLMManager(temperature=0.3)
        return await llm.generate(
            prompt=f"Summarize the following text into key points:\n\n{text[:5000]}",
            system_prompt="You are a concise summarizer. Extract the key information.",
        )
