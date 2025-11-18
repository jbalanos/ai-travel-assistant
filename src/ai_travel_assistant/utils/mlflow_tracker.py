"""MLflow tracking integration for AI Travel Assistant."""
from __future__ import annotations
import os
import logging
import time
from typing import Dict, Any, List
from contextlib import contextmanager
import mlflow
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from ai_travel_assistant.utils.logger import get_logger

logger = get_logger(__name__)

_mlflow_initialized = False


def init_mlflow(experiment_name: str = "ai-travel-assistant"):
    """
    Initialize MLflow tracking with autologging for LangChain/LangGraph.

    Args:
        experiment_name: Name of the MLflow experiment
    """
    global _mlflow_initialized

    if _mlflow_initialized:
        return

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    # Suppress MLflow trace export warnings (traces work via HTTP, file export not needed)
    logging.getLogger("mlflow.tracing.export.mlflow_v3").setLevel(logging.ERROR)

    # Enable automatic logging for LangChain/LangGraph
    mlflow.langchain.autolog()

    _mlflow_initialized = True

    logger.info(f"MLflow initialized with tracking URI: {tracking_uri}")
    logger.info("MLflow autolog enabled for LangChain/LangGraph")


@contextmanager
def track_graph_execution(user_query: str):
    """
    Context manager to manually track a graph execution with detailed metrics.

    Args:
        user_query: The user's input query

    Usage:
        with track_graph_execution("What's the weather?"):
            result = graph.invoke(state)
            log_graph_result(result)
    """
    with mlflow.start_run(run_name=f"query_{int(time.time())}"):
        mlflow.log_param("user_query", user_query[:500])
        start_time = time.time()

        yield

        duration = time.time() - start_time
        mlflow.log_metric("duration_seconds", duration)


def log_graph_result(state: Dict[str, Any]):
    """
    Log detailed graph execution results.

    Args:
        state: Final state from graph execution
    """
    messages = state.get("messages", [])

    # Count message types
    human_msgs = sum(1 for m in messages if isinstance(m, HumanMessage))
    ai_msgs = sum(1 for m in messages if isinstance(m, AIMessage))
    tool_msgs = sum(1 for m in messages if isinstance(m, ToolMessage))

    mlflow.log_metric("total_messages", len(messages))
    mlflow.log_metric("human_messages", human_msgs)
    mlflow.log_metric("ai_messages", ai_msgs)
    mlflow.log_metric("tool_messages", tool_msgs)

    # Log tool usage
    tools_used = []
    for msg in messages:
        if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls"):
            tool_calls = getattr(msg, "tool_calls", [])
            for tc in tool_calls:
                tools_used.append(tc.get("name", "unknown"))

    if tools_used:
        mlflow.log_param("tools_used", ", ".join(tools_used))
        mlflow.log_metric("tools_called", len(tools_used))

    # Log final response
    final_ai_msg = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    if final_ai_msg:
        mlflow.log_text(str(final_ai_msg.content), "final_response.txt")

        # Log response length
        response_length = len(str(final_ai_msg.content))
        mlflow.log_metric("response_length", response_length)


def log_node_execution(node_name: str, state: Dict[str, Any]):
    """
    Log individual node execution.

    Args:
        node_name: Name of the graph node
        state: Current state after node execution
    """
    mlflow.log_param(f"node_{node_name}_executed", True)
    mlflow.log_metric(f"node_{node_name}_message_count", len(state.get("messages", [])))
