"""Pydantic schemas for API request/response models."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


# ---------- Enums ----------

class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class AgentAction(str, Enum):
    SEARCH = "search"
    SYNTHESIZE = "synthesize"
    CLARIFY = "clarify"
    DECOMPOSE = "decompose"
    WEB_SEARCH = "web_search"
    CALCULATE = "calculate"
    CODE_EXECUTE = "code_execute"
    REFLECT = "reflect"
    GRAPH_QUERY = "graph_query"


# ---------- Document Schemas ----------

class DocumentCreate(BaseModel):
    title: str
    source: Optional[str] = None
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    id: UUID
    title: str
    source: Optional[str]
    content: str
    metadata: Dict[str, Any]
    created_at: datetime
    chunk_count: int = 0

    class Config:
        from_attributes = True


class DocumentChunkResponse(BaseModel):
    id: UUID
    document_id: UUID
    content: str
    chunk_index: int
    metadata: Dict[str, Any]
    score: float = 0.0

    class Config:
        from_attributes = True


# ---------- Chat Schemas ----------

class ChatMessage(BaseModel):
    role: MessageRole
    content: str


class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[UUID] = None
    use_agent: bool = True
    use_graph_rag: bool = False
    stream: bool = False
    max_sources: int = 5
    temperature: float = 0.7


class ReasoningStep(BaseModel):
    step: int
    action: AgentAction
    thought: str
    result: Optional[str] = None
    confidence: float = 0.0


class Source(BaseModel):
    chunk_id: UUID
    document_title: str
    content: str
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    message: str
    conversation_id: UUID
    sources: List[Source] = Field(default_factory=list)
    reasoning_steps: List[ReasoningStep] = Field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ConversationResponse(BaseModel):
    id: UUID
    title: Optional[str]
    created_at: datetime
    updated_at: datetime
    message_count: int = 0

    class Config:
        from_attributes = True


class MessageResponse(BaseModel):
    id: UUID
    role: str
    content: str
    sources: List[Dict[str, Any]]
    reasoning_steps: List[Dict[str, Any]]
    tool_calls: List[Dict[str, Any]]
    created_at: datetime

    class Config:
        from_attributes = True


# ---------- Evaluation Schemas ----------

class SyntheticQAPair(BaseModel):
    question: str
    expected_answer: str
    context: str
    difficulty: str = "medium"
    question_type: str = "factual"


class EvaluationConfig(BaseModel):
    name: str
    sample_size: int = 50
    metrics: List[str] = Field(
        default_factory=lambda: ["faithfulness", "relevancy", "correctness", "context_precision"]
    )
    use_agent: bool = True


class EvaluationMetrics(BaseModel):
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    correctness: float = 0.0
    latency_avg_ms: float = 0.0
    total_samples: int = 0


class EvaluationRunResponse(BaseModel):
    id: UUID
    name: str
    status: str
    config: Dict[str, Any]
    results: Dict[str, Any]
    created_at: datetime
    completed_at: Optional[datetime]

    class Config:
        from_attributes = True


# ---------- Graph RAG Schemas ----------

class EntityResponse(BaseModel):
    id: UUID
    name: str
    entity_type: str
    description: Optional[str]
    properties: Dict[str, Any]

    class Config:
        from_attributes = True


class RelationResponse(BaseModel):
    id: UUID
    source_entity: EntityResponse
    target_entity: EntityResponse
    relation_type: str
    confidence: float

    class Config:
        from_attributes = True


class GraphQueryRequest(BaseModel):
    query: str
    max_hops: int = 2
    max_entities: int = 20


class GraphQueryResponse(BaseModel):
    entities: List[EntityResponse]
    relations: List[RelationResponse]
    summary: str


# ---------- Admin Schemas ----------

class SystemStats(BaseModel):
    total_documents: int
    total_chunks: int
    total_entities: int
    total_relations: int
    total_conversations: int
    total_evaluations: int


class FineTuneRequest(BaseModel):
    name: str
    epochs: int = 3
    batch_size: int = 32
    learning_rate: float = 2e-5
    sample_size: int = 1000
