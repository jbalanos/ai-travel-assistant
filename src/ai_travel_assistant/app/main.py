from __future__ import annotations
import asyncio
import json
import uuid
from typing import AsyncGenerator, Dict, Any, Optional

from fastapi import FastAPI, Query, HTTPException
from sse_starlette.sse import EventSourceResponse
from langchain_core.messages import HumanMessage, BaseMessage, AIMessage, ToolMessage

from ai_travel_assistant.agent.graph.build_main_agent import MainAgentGraph

app = FastAPI(title="AI Travel Assistant (LangGraph)")

# Build graph with checkpointing enabled
# Using MainAgentGraph for efficient LLM reuse and stateful conversations
agent = MainAgentGraph(enable_mlflow=False)
graph_app = agent.graph

# Default user for demo/testing
DEFAULT_USER = "user0001"


def generate_session_id() -> str:
    """Generate a random session ID."""
    return str(uuid.uuid4())[:8]


def get_or_create_conversation(user: str, conversation_id: Optional[str] = None) -> tuple[str, str]:
    """
    Get existing conversation or create new one.

    Args:
        user: User identifier (stable, e.g., "user0001")
        conversation_id: Conversation session identifier (random, optional - will generate if None)

    Returns:
        Tuple of (thread_id, conversation_id)
        - thread_id: Used by LangGraph checkpointer for state persistence (format: "{user}_{conversation_id}")
        - conversation_id: The conversation session identifier to return to client
    """
    if conversation_id is None:
        conversation_id = generate_session_id()

    thread_id = f"{user}_{conversation_id}"
    return thread_id, conversation_id


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/api/session/new")
def new_session(user: str = Query(DEFAULT_USER, description="User ID")):
    """
    Create a new session.

    Returns:
        Session ID and thread ID for use in subsequent requests
    """
    thread_id, session_id = get_or_create_conversation(user)
    return {
        "user": user,
        "session_id": session_id,
        "thread_id": thread_id,
        "message": "New session created. Use this session_id for subsequent requests."
    }


@app.get("/api/chat/stream")
async def chat_stream(
    q: str = Query(..., description="User query text"),
    user: str = Query(DEFAULT_USER, description="User ID"),
    session: Optional[str] = Query(None, description="Session ID (optional - will create new if not provided)")
):
    """
    SSE streaming endpoint with session support.

    Streams LangGraph node outputs as server-sent events.
    Maintains conversation history using session checkpointing.

    Args:
        q: User query
        user: User identifier (stable across sessions)
        session: Session identifier (use same ID to continue conversation)

    Returns:
        SSE stream with conversation events
    """
    thread_id, session_id = get_or_create_conversation(user, session)

    async def event_generator() -> AsyncGenerator[Dict[str, Any], None]:
        final_content = ""

        try:
            # Send session info
            yield {
                "event": "session",
                "data": json.dumps({"thread_id": thread_id, "session_id": session_id})
            }

            # Use agent's streaming method with thread_id
            async for chunk in agent.astream_run(q, thread_id):
                for node_name, node_output in chunk.items():
                    # Check for messages in output
                    if "messages" in node_output:
                        messages = node_output["messages"]

                        if messages:
                            last_msg = messages[-1]

                            # Stream AI message content
                            if isinstance(last_msg, AIMessage):
                                if last_msg.content:
                                    final_content = last_msg.content
                                    yield {"event": "token", "data": last_msg.content}

                                # Notify about tool calls
                                if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                                    for tc in last_msg.tool_calls:
                                        yield {"event": "tool_start", "data": json.dumps({"tool": tc.get("name", "unknown")})}

            # Send final message
            yield {"event": "final", "data": final_content}

        except Exception as e:
            # Send error as SSE event
            error_msg = f"Error: {str(e)}"
            yield {"event": "error", "data": json.dumps({"error": error_msg})}
            yield {"event": "final", "data": ""}

    return EventSourceResponse(event_generator())


# Simple non-streaming endpoint (useful for tests)
@app.get("/api/chat")
def chat(
    q: str = Query(..., description="User query"),
    user: str = Query(DEFAULT_USER, description="User ID"),
    session: Optional[str] = Query(None, description="Session ID")
):
    """
    Non-streaming chat endpoint with session support.

    Args:
        q: User query
        user: User identifier
        session: Session identifier (optional)

    Returns:
        Final response and session info
    """
    thread_id, session_id = get_or_create_conversation(user, session)

    result = agent.run(q, thread_id)
    last = result["messages"][-1]

    return {
        "final": getattr(last, "content", ""),
        "thread_id": thread_id,
        "session_id": session_id
    }
