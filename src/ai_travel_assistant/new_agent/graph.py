"""
Multi-agent graph with manual handoffs.

This implementation uses explicit handoff tools instead of the supervisor library,
giving more control over agent interactions.
"""

from langgraph.graph import StateGraph, MessagesState, START
from langgraph.types import Command

from .agents import (
    create_flight_assistant,
    create_hotel_assistant,
    create_weather_assistant,
)
from .handoffs import create_handoff_tool


def create_travel_assistant_graph():
    """
    Create a multi-agent travel assistant using manual handoffs.

    This uses a swarm-like pattern where agents can transfer control to each other.
    """
    # Create handoff tools for agent transfers
    transfer_to_flight = create_handoff_tool(
        agent_name="flight_assistant",
        description="Transfer to flight booking assistant for flight searches and bookings"
    )
    transfer_to_hotel = create_handoff_tool(
        agent_name="hotel_assistant",
        description="Transfer to hotel booking assistant for hotel searches and bookings"
    )
    transfer_to_weather = create_handoff_tool(
        agent_name="weather_assistant",
        description="Transfer to weather assistant for weather forecasts"
    )
    transfer_to_coordinator = create_handoff_tool(
        agent_name="coordinator",
        description="Transfer back to main coordinator for general questions or new topics"
    )

    # Create agents with handoff tools
    flight_assistant = create_flight_assistant(
        additional_tools=[transfer_to_hotel, transfer_to_weather, transfer_to_coordinator]
    )
    hotel_assistant = create_hotel_assistant(
        additional_tools=[transfer_to_flight, transfer_to_weather, transfer_to_coordinator]
    )
    weather_assistant = create_weather_assistant(
        additional_tools=[transfer_to_flight, transfer_to_hotel, transfer_to_coordinator]
    )

    # Create coordinator agent (handles greetings and routing)
    coordinator = create_react_agent(
        model="openai:gpt-4o",
        tools=[transfer_to_flight, transfer_to_hotel, transfer_to_weather],
        prompt=(
            "You are a friendly travel assistant coordinator. You help users with:\n"
            "- Flight bookings (use transfer_to_flight_assistant)\n"
            "- Hotel bookings (use transfer_to_hotel_assistant)\n"
            "- Weather information (use transfer_to_weather_assistant)\n\n"
            "Your role:\n"
            "- Greet users warmly\n"
            "- Understand their travel needs\n"
            "- Transfer them to the appropriate specialist\n"
            "- ONLY respond yourself to greetings and general questions\n"
            "- For ANY travel service, transfer immediately\n\n"
            "Be brief, friendly, and transfer quickly."
        ),
        name="coordinator"
    )

    # Build the graph
    graph = StateGraph(MessagesState)

    # Add all agents as nodes
    graph.add_node("coordinator", coordinator)
    graph.add_node("flight_assistant", flight_assistant)
    graph.add_node("hotel_assistant", hotel_assistant)
    graph.add_node("weather_assistant", weather_assistant)

    # Start with coordinator
    graph.add_edge(START, "coordinator")

    # Compile and return
    return graph.compile()
