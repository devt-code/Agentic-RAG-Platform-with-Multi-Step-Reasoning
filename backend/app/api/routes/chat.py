"""Chat API routes for the agentic RAG system."""

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.orchestrator import AgentOrchestrator
from app.models.database import Conversation, Message, get_db
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationResponse,
    MessageResponse,
)

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Send a message and get an AI response with RAG + agentic reasoning.
    
    Features:
    - Automatic knowledge base search
    - Multi-step reasoning for complex queries
    - Tool usage (web search, calculator, code execution)
    - Self-reflection and answer improvement
    - Source citations
    """
    try:
        # Get or create conversation
        conversation = await _get_or_create_conversation(db, request.conversation_id)

        # Load conversation history
        history = await _get_conversation_history(db, conversation.id)

        # Process through agent orchestrator
        orchestrator = AgentOrchestrator()
        response = await orchestrator.process_query(
            db=db,
            query=request.message,
            conversation_history=history,
            max_sources=request.max_sources,
            use_reflection=request.use_agent,
            use_graph_rag=request.use_graph_rag,
        )

        # Save user message
        user_message = Message(
            conversation_id=conversation.id,
            role="user",
            content=request.message,
        )
        db.add(user_message)

        # Save assistant response
        assistant_message = Message(
            conversation_id=conversation.id,
            role="assistant",
            content=response.message,
            sources=[s.model_dump() for s in response.sources],
            reasoning_steps=[s.model_dump() for s in response.reasoning_steps],
            tool_calls=response.tool_calls,
        )
        db.add(assistant_message)

        # Update conversation title if first message
        if not conversation.title:
            conversation.title = request.message[:100]

        await db.commit()

        # Set correct conversation_id
        response.conversation_id = conversation.id

        return response

    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stream")
async def chat_stream(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
):
    """Stream a chat response using Server-Sent Events."""
    import json

    async def event_stream():
        try:
            conversation = await _get_or_create_conversation(db, request.conversation_id)
            history = await _get_conversation_history(db, conversation.id)

            orchestrator = AgentOrchestrator()

            # Send reasoning steps as they happen
            response = await orchestrator.process_query(
                db=db,
                query=request.message,
                conversation_history=history,
                max_sources=request.max_sources,
                use_reflection=request.use_agent,
            )

            # Stream reasoning steps
            for step in response.reasoning_steps:
                yield f"data: {json.dumps({'type': 'reasoning', 'data': step.model_dump()})}\n\n"

            # Stream sources
            for source in response.sources:
                yield f"data: {json.dumps({'type': 'source', 'data': source.model_dump()})}\n\n"

            # Stream final answer
            yield f"data: {json.dumps({'type': 'answer', 'data': {'content': response.message, 'conversation_id': str(conversation.id)}})}\n\n"

            # Save messages
            user_msg = Message(conversation_id=conversation.id, role="user", content=request.message)
            assistant_msg = Message(
                conversation_id=conversation.id, role="assistant", content=response.message,
                sources=[s.model_dump() for s in response.sources],
                reasoning_steps=[s.model_dump() for s in response.reasoning_steps],
            )
            db.add(user_msg)
            db.add(assistant_msg)
            await db.commit()

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'data': {'message': str(e)}})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("/conversations", response_model=list[ConversationResponse])
async def list_conversations(
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
):
    """List all conversations."""
    result = await db.execute(
        select(Conversation)
        .order_by(Conversation.updated_at.desc())
        .offset(skip)
        .limit(limit)
    )
    conversations = result.scalars().all()

    responses = []
    for conv in conversations:
        msg_count = await db.execute(
            select(func.count(Message.id)).where(Message.conversation_id == conv.id)
        )
        responses.append(ConversationResponse(
            id=conv.id,
            title=conv.title,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
            message_count=msg_count.scalar() or 0,
        ))

    return responses


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageResponse])
async def get_conversation_messages(
    conversation_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get all messages for a conversation."""
    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
    )
    messages = result.scalars().all()

    return [
        MessageResponse(
            id=msg.id,
            role=msg.role,
            content=msg.content,
            sources=msg.sources or [],
            reasoning_steps=msg.reasoning_steps or [],
            tool_calls=msg.tool_calls or [],
            created_at=msg.created_at,
        )
        for msg in messages
    ]


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Delete a conversation and all its messages."""
    result = await db.execute(
        select(Conversation).where(Conversation.id == conversation_id)
    )
    conversation = result.scalar_one_or_none()
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    await db.delete(conversation)
    await db.commit()
    return {"status": "deleted"}


async def _get_or_create_conversation(
    db: AsyncSession, conversation_id: Optional[uuid.UUID]
) -> Conversation:
    """Get existing or create new conversation."""
    if conversation_id:
        result = await db.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
        conversation = result.scalar_one_or_none()
        if conversation:
            return conversation

    conversation = Conversation()
    db.add(conversation)
    await db.flush()
    return conversation


async def _get_conversation_history(
    db: AsyncSession, conversation_id: uuid.UUID, limit: int = 20
) -> list:
    """Get recent conversation history."""
    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
    )
    messages = list(reversed(result.scalars().all()))
    return [{"role": msg.role, "content": msg.content} for msg in messages]
