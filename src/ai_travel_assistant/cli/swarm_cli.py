#!/usr/bin/env python3
"""CLI for swarm-based multi-agent system (basic swarm with enhanced flight agent)."""

import asyncio
import uuid
import click

from ai_travel_assistant.new_agent.swarm import create_travel_swarm
from .common import (
    generate_thread_id,
    print_banner,
    print_help,
    print_commands,
    handle_exit_command,
    is_help_command,
    get_user_input,
    print_session_info,
)


async def _cleanup_swarm(swarm):
    """Clean up async resources in the swarm (close database connections)."""
    try:
        # Close AsyncSqliteSaver connection if it exists
        if hasattr(swarm, 'checkpointer') and swarm.checkpointer:
            checkpointer = swarm.checkpointer
            if hasattr(checkpointer, 'conn'):
                # Close the aiosqlite connection
                conn = checkpointer.conn
                if hasattr(conn, 'close'):
                    await conn.close()
    except Exception as e:
        # Silently ignore cleanup errors
        pass


async def run_interactive():
    """Run interactive chat session with swarm agent."""
    print_banner(
        "AI Travel Assistant - Swarm Agent",
        "Multi-agent swarm with enhanced flight assistant"
    )
    print_commands()
    print_help()

    thread_id, session_id = generate_thread_id()
    print_session_info(session_id, "Swarm")

    # Create swarm graph
    swarm = create_travel_swarm()

    # Conversation history
    conversation_messages = []

    try:
        while True:
            user_input = get_user_input()

            if not user_input:
                continue

            if handle_exit_command(user_input):
                click.echo(click.style("\n👋 Goodbye!\n", fg="yellow"))
                # Clean up async resources
                await _cleanup_swarm(swarm)
                break

            if is_help_command(user_input):
                print_help()
                continue

            # Add user message to conversation history (for display only)
            conversation_messages.append({
                "role": "user",
                "content": user_input,
            })

            click.echo(click.style("\n🤖 Assistant: ", fg="green"), nl=False)

            # Stream responses
            all_responses = []
            try:
                config = {
                    "configurable": {
                        "thread_id": thread_id,
                        "user_id": "cli_user",
                    }
                }

                # Pass only the latest user message - let swarm's checkpointer handle conversation state
                # This prevents agents from re-processing old messages after handoffs
                async for chunk in swarm.astream(
                    {"messages": [{"role": "user", "content": user_input}]},
                    config=config
                ):
                    for agent_name, agent_data in chunk.items():
                        if "messages" in agent_data:
                            messages = agent_data["messages"]
                            for msg in messages:
                                if (hasattr(msg, "content") and
                                    msg.content and
                                    msg.__class__.__name__ == "AIMessage"):
                                    # Skip transfer messages
                                    if not msg.content.startswith("Successfully transferred") and \
                                       not msg.content.startswith("Transferring"):
                                        # Check for tool calls
                                        is_tool_call = hasattr(msg, "tool_calls") and msg.tool_calls
                                        if not is_tool_call:
                                            # Only print new responses
                                            if msg.content not in all_responses:
                                                all_responses.append(msg.content)
                                                # Show agent name if sub-agent
                                                if hasattr(msg, "name") and msg.name:
                                                    click.echo(click.style(f"\n[{msg.name.replace('_', ' ').title()}]", fg="magenta"))
                                                click.echo(msg.content)

                # Add final response to conversation
                if all_responses:
                    conversation_messages.append({
                        "role": "assistant",
                        "content": all_responses[-1],
                    })

            except Exception as e:
                click.echo(click.style(f"\n❌ Error: {e}", fg="red"))
                import traceback
                traceback.print_exc()

            click.echo(click.style("\n" + "-" * 80, fg="blue"))

    except (KeyboardInterrupt, click.Abort):
        click.echo(click.style("\n\n👋 Goodbye!\n", fg="yellow"))
        # Clean up async resources
        await _cleanup_swarm(swarm)
    finally:
        # Ensure cleanup happens even on unexpected exit
        try:
            await _cleanup_swarm(swarm)
        except:
            pass


async def run_single_query(query: str):
    """
    Run single query with swarm agent.

    Args:
        query: User query
    """
    click.echo(click.style(f"\n🤖 Processing: {query}\n", fg="cyan"))

    swarm = create_travel_swarm()
    thread_id = str(uuid.uuid4())

    input_data = {
        "messages": [
            {
                "role": "user",
                "content": query,
            }
        ]
    }

    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": "cli_user",
        }
    }

    try:
        async for chunk in swarm.astream(input_data, config=config):
            for agent_name, agent_data in chunk.items():
                if "messages" in agent_data:
                    messages = agent_data["messages"]
                    for msg in messages:
                        if (hasattr(msg, "content") and msg.content and
                            not msg.content.startswith("Successfully transferred") and
                            not msg.content.startswith("Transferring")):
                            is_tool_call = hasattr(msg, "tool_calls") and msg.tool_calls
                            if not is_tool_call and msg.__class__.__name__ == "AIMessage":
                                click.echo(f"\n{msg.content}")

        click.echo(click.style("\n✅ Done!\n", fg="green"))
    finally:
        # Clean up async resources
        await _cleanup_swarm(swarm)


def main(interactive: bool = True, query: str = None):
    """
    Main entry point for swarm CLI.

    Args:
        interactive: Run in interactive mode
        query: Single query to process (if not interactive)
    """
    if interactive:
        asyncio.run(run_interactive())
    else:
        asyncio.run(run_single_query(query))


if __name__ == "__main__":
    main()
