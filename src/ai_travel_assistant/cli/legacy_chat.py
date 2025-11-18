#!/usr/bin/env python3
from __future__ import annotations
import asyncio
import sys
import click
from typing import Dict, Any
from langchain_core.messages import HumanMessage, AIMessage

from ai_travel_assistant.agent.graph.build_main_agent import MainAgentGraph


class ChatSession:
    """
    Ephemeral chat session - all state is in-memory only.
    Nothing is persisted to disk or database.
    """

    def __init__(self, enable_mlflow: bool = False):
        """
        Initialize a new chat session.

        Args:
            enable_mlflow: Whether to enable MLflow tracking for this session
        """
        # Build MainAgentGraph once per session (efficient LLM reuse)
        self.agent = MainAgentGraph(enable_mlflow=enable_mlflow)
        self.graph = self.agent.graph

        # Ephemeral conversation state (in-memory only)
        self.state: Dict[str, Any] = {"messages": []}

    async def stream_response(self, user_input: str):
        """
        Send a message and stream the response.

        Args:
            user_input: User's message
        """
        # Add user message to ephemeral state
        self.state["messages"].append(HumanMessage(content=user_input))

        click.echo(click.style("\n Assistant: ", fg="green"), nl=False)

        # Use invoke instead of astream to get complete final state
        # astream chunks don't preserve full message history properly
        try:
            result = await self.graph.ainvoke(self.state)

            # Display the final AI response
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
            click.echo(click.style(f"\n\nError: {str(e)}", fg="red"))

        click.echo("\n")

    def clear(self):
        """Clear conversation history (reset ephemeral state)."""
        self.state = {"messages": []}
        click.echo(click.style("✨ Conversation cleared", fg="yellow"))

    def get_message_count(self) -> int:
        """Get current message count in ephemeral state."""
        return len(self.state.get("messages", []))


@click.command()
@click.option('--prompt', '-p', help='Single prompt to send to the agent')
@click.option('--mlflow/--no-mlflow', default=False, help='Enable MLflow tracking')
def chat(prompt, mlflow):
    """AI Travel Assistant - Chat with the travel agent."""

    if prompt:
        # Single prompt mode - create ephemeral session
        session = ChatSession(enable_mlflow=mlflow)
        asyncio.run(session.stream_response(prompt))
        return

    # Interactive REPL mode
    click.echo(click.style("=" * 60, fg="blue"))
    click.echo(click.style("AI Travel Assistant CLI", fg="blue", bold=True))
    click.echo(click.style("=" * 60, fg="blue"))
    click.echo("Type your questions below. Commands: /clear, /exit")
    click.echo(click.style("Note: All conversation state is ephemeral (in-memory only)\n", fg="yellow"))

    # Create ephemeral session
    session = ChatSession(enable_mlflow=mlflow)

    try:
        while True:
            user_input = click.prompt(click.style("User", fg="cyan"), type=str).strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.lower() in ["/exit", "/quit", "exit", "quit", "bye"]:
                click.echo(click.style("Goodbye! 👋", fg="yellow"))
                break
            elif user_input.lower() == "/clear":
                session.clear()
                continue

            # Process message
            asyncio.run(session.stream_response(user_input))

    except (KeyboardInterrupt, click.Abort):
        click.echo(click.style("\n\nGoodbye! 👋", fg="yellow"))
        sys.exit(0)


if __name__ == "__main__":
    chat()
