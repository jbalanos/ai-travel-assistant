"""Main entry point for the new multi-agent travel assistant system."""

import os
import uuid
from typing import Optional
from dotenv import load_dotenv

from .supervisor import create_travel_supervisor

# Load environment variables
load_dotenv()


def run_travel_assistant(
    user_message: str,
    stream: bool = True,
    thread_id: Optional[str] = None,
    user_id: Optional[str] = None
):
    """Run the travel assistant with a user message.

    Args:
        user_message: The user's request or question
        stream: Whether to stream responses (default: True)
        thread_id: Optional thread ID for conversation continuity (generates new if None)
        user_id: Optional user ID for user-specific state

    Returns:
        Generator of response chunks if stream=True, otherwise final result
    """
    supervisor = create_travel_supervisor()

    # Generate thread_id if not provided
    if thread_id is None:
        thread_id = str(uuid.uuid4())

    if user_id is None:
        user_id = "default_user"

    input_data = {
        "messages": [
            {
                "role": "user",
                "content": user_message,
            }
        ]
    }

    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
        }
    }

    if stream:
        return supervisor.stream(input_data, config=config)
    else:
        return supervisor.invoke(input_data, config=config)


def main():
    """Example usage of the travel assistant system."""
    print("=== Travel Assistant Multi-Agent System ===\n")

    # Example 1: Flight and hotel booking
    print("Example 1: Booking flight and hotel")
    print("-" * 50)
    for chunk in run_travel_assistant(
        "I need to book a flight from BOS to JFK on 2025-10-15 and a stay at the McKittrick Hotel from 2025-10-15 to 2025-10-18"
    ):
        print(chunk)
        print()

    print("\n" + "=" * 50 + "\n")

    # Example 2: Weather inquiry
    print("Example 2: Weather forecast")
    print("-" * 50)
    for chunk in run_travel_assistant(
        "What's the weather forecast for New York for the next 5 days?"
    ):
        print(chunk)
        print()

    print("\n" + "=" * 50 + "\n")

    # Example 3: Complex multi-service request
    print("Example 3: Complex travel planning")
    print("-" * 50)
    for chunk in run_travel_assistant(
        "I'm planning a trip to San Francisco. Can you search for flights from BOS on 2025-11-01, "
        "find hotels near downtown, and let me know what the weather will be like?"
    ):
        print(chunk)
        print()


if __name__ == "__main__":
    main()
