#!/usr/bin/env python3
"""CLI for old deterministic agent (v0.1-v0.3) - LangGraph-based."""

import asyncio
import click
from typing import Dict, Any
from langchain_core.messages import HumanMessage, AIMessage

from ai_travel_assistant.agent.graph.build_main_agent import MainAgentGraph
from .common import (
    generate_thread_id,
    print_banner,
    print_help,
    print_commands,
    handle_exit_command,
    is_help_command,
    is_clear_command,
    get_user_input,
    print_session_info,
)


class OldAgentSession:
    """
    Chat session for old deterministic agent.
    Uses in-memory state management.
    """

    def __init__(self, enable_mlflow: bool = False):
        """
        Initialize old agent session.

        Args:
            enable_mlflow: Whether to enable MLflow tracking
        """
        self.agent = MainAgentGraph(enable_mlflow=enable_mlflow)
        self.graph = self.agent.graph
        self.state: Dict[str, Any] = {"messages": []}

    async def stream_response(self, user_input: str):
        """
        Send message and display response.

        Args:
            user_input: User's message
        """
        self.state["messages"].append(HumanMessage(content=user_input))

        click.echo(click.style("\n🤖 Assistant: ", fg="green"), nl=False)

        try:
            result = await self.graph.ainvoke(self.state)

            if result and "messages" in result:
                messages = result["messages"]
                # Find the last AI message
                for msg in reversed(messages):
                    if isinstance(msg, AIMessage):
                        if msg.content:
                            click.echo(msg.content, nl=False)
                        break

                # Update state with full result
                self.state = result

        except Exception as e:
            click.echo(click.style(f"\n\n❌ Error: {str(e)}", fg="red"))

        click.echo("\n")

    def clear(self):
        """Clear conversation history."""
        self.state = {"messages": []}
        click.echo(click.style("\n✨ Conversation cleared", fg="yellow"))


async def run_interactive(enable_mlflow: bool = False):
    """
    Run interactive chat session with old agent.

    Args:
        enable_mlflow: Whether to enable MLflow tracking
    """
    print_banner(
        "AI Travel Assistant - Old Agent",
        "Deterministic LangGraph-based (v0.1-v0.3)"
    )
    print_commands()
    print_help()

    thread_id, session_id = generate_thread_id()
    print_session_info(session_id, "Old Agent")

    session = OldAgentSession(enable_mlflow=enable_mlflow)

    try:
        while True:
            user_input = get_user_input()

            if not user_input:
                continue

            if handle_exit_command(user_input):
                click.echo(click.style("\n👋 Goodbye!\n", fg="yellow"))
                break

            if is_help_command(user_input):
                print_help()
                continue

            if is_clear_command(user_input):
                session.clear()
                continue

            # Process message
            await session.stream_response(user_input)

    except (KeyboardInterrupt, click.Abort):
        click.echo(click.style("\n\n👋 Goodbye!\n", fg="yellow"))


async def run_single_query(query: str, enable_mlflow: bool = False):
    """
    Run single query with old agent.

    Args:
        query: User query
        enable_mlflow: Whether to enable MLflow tracking
    """
    click.echo(click.style(f"\n🤖 Processing: {query}\n", fg="cyan"))

    session = OldAgentSession(enable_mlflow=enable_mlflow)
    await session.stream_response(query)

    click.echo(click.style("✅ Done!\n", fg="green"))


def main(interactive: bool = True, query: str = None, mlflow: bool = False):
    """
    Main entry point for old agent CLI.

    Args:
        interactive: Run in interactive mode
        query: Single query to process (if not interactive)
        mlflow: Enable MLflow tracking
    """
    if interactive:
        asyncio.run(run_interactive(enable_mlflow=mlflow))
    else:
        asyncio.run(run_single_query(query, enable_mlflow=mlflow))


if __name__ == "__main__":
    main()
