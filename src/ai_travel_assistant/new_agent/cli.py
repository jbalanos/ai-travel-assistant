#!/usr/bin/env python
"""CLI interface for the new multi-agent travel assistant system."""

import sys
import asyncio
import uuid
from dotenv import load_dotenv

from .swarm import create_travel_swarm

# Load environment variables
load_dotenv()


async def run_conversation():
    """Run an interactive async conversation with the travel assistant."""
    print("\n" + "=" * 80)
    print("🤖 AI Travel Assistant - Multi-Agent System")
    print("=" * 80)
    print("\nType 'exit', 'quit', or 'bye' to end the conversation")
    print("Type 'help' for examples\n")

    # Create swarm once for the entire conversation
    swarm = create_travel_swarm()

    # Generate unique thread_id for this conversation session
    thread_id = str(uuid.uuid4())
    user_id = "cli_user"  # In production, this would come from authentication

    print(f"📋 Session ID: {thread_id[:8]}...\n")

    # Store conversation history
    conversation_messages = []

    while True:
        # Get user input
        try:
            user_input = await asyncio.get_event_loop().run_in_executor(
                None, lambda: input("\n👤 You: ").strip()
            )
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 Goodbye!\n")
            break

        if not user_input:
            continue

        # Check for exit commands
        if user_input.lower() in ["exit", "quit", "bye", "q"]:
            print("\n👋 Goodbye!\n")
            break

        # Show help
        if user_input.lower() == "help":
            print("\n📚 Examples:")
            print("  - Book a flight from BOS to JFK on 2025-10-15")
            print("  - What's the weather in Paris?")
            print("  - Find hotels in New York for next weekend")
            print("  - I need to travel to San Francisco, help me plan the trip")
            continue

        # Add user message to conversation history
        conversation_messages.append({
            "role": "user",
            "content": user_input,
        })

        print("\n🤖 Assistant: ", end="", flush=True)

        # Stream responses asynchronously
        all_responses = []
        try:
            # Pass thread_id and user_id via config for state isolation
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "user_id": user_id,
                }
            }
            async for chunk in swarm.astream({"messages": conversation_messages}, config=config):
                for agent_name, agent_data in chunk.items():
                    if "messages" in agent_data:
                        messages = agent_data["messages"]
                        # Process all messages in this chunk
                        for msg in messages:
                            # Check if it's an AI message with actual content
                            if (hasattr(msg, "content") and
                                msg.content and
                                msg.__class__.__name__ == "AIMessage" and
                                not msg.content.startswith("Successfully transferred") and
                                not msg.content.startswith("Transferring")):
                                # Check if it's not a tool call message
                                is_tool_call = hasattr(msg, "tool_calls") and msg.tool_calls
                                if not is_tool_call:
                                    # Only print if we haven't seen this content yet
                                    if msg.content not in all_responses:
                                        all_responses.append(msg.content)
                                        # Add agent name if it's a sub-agent
                                        if hasattr(msg, "name") and msg.name and msg.name != "supervisor":
                                            print(f"\n[{msg.name.replace('_', ' ').title()}]", flush=True)
                                        print(msg.content, flush=True)

            # Add final response to conversation history
            if all_responses:
                # Use the last response as the final response
                conversation_messages.append({
                    "role": "assistant",
                    "content": all_responses[-1],
                })

        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            continue

        print("\n" + "-" * 80)


async def run_single_query():
    """Run a single query from command line arguments asynchronously."""
    if len(sys.argv) < 2:
        print("Usage: uv run python -m ai_travel_assistant.new_agent.cli '<your query>'")
        print("   Or: uv run python -m ai_travel_assistant.new_agent.cli  (for interactive mode)")
        print("\nExamples:")
        print('  uv run python -m ai_travel_assistant.new_agent.cli "Book a flight from BOS to JFK on 2025-10-15"')
        print('  uv run python -m ai_travel_assistant.new_agent.cli "What\'s the weather in Paris?"')
        sys.exit(1)

    # Get user query from command line arguments
    user_query = " ".join(sys.argv[1:])

    print(f"\n🤖 Processing: {user_query}\n")
    print("=" * 80)

    # Create swarm and process query
    swarm = create_travel_swarm()

    # Generate unique thread_id for this single query
    thread_id = str(uuid.uuid4())
    user_id = "cli_user"

    input_data = {
        "messages": [
            {
                "role": "user",
                "content": user_query,
            }
        ]
    }

    # Pass config with thread_id
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
        }
    }

    # Stream responses asynchronously
    async for chunk in swarm.astream(input_data, config=config):
        for agent_name, agent_data in chunk.items():
            if "messages" in agent_data:
                messages = agent_data["messages"]
                for msg in messages:
                    # Only print final supervisor responses
                    if (hasattr(msg, "content") and msg.content and
                        not msg.content.startswith("Successfully transferred") and
                        not msg.content.startswith("Transferring")):
                        is_tool_call = hasattr(msg, "tool_calls") and msg.tool_calls
                        if not is_tool_call and msg.__class__.__name__ == "AIMessage":
                            print(f"\n{msg.content}")
                            print("-" * 80)

    print("\n✅ Done!\n")


def main():
    """Main entry point for the CLI."""
    # If no arguments provided, run interactive mode
    if len(sys.argv) == 1:
        asyncio.run(run_conversation())
    else:
        asyncio.run(run_single_query())


if __name__ == "__main__":
    main()