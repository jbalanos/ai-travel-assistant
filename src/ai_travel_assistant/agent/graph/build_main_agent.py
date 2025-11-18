from __future__ import annotations
from typing import Literal, Optional
from pathlib import Path
import aiosqlite
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from ai_travel_assistant.agent.models.state import AgentState
from ai_travel_assistant.agent.llm import make_llm
from ai_travel_assistant.agent.routing_schema import ControllerDecision
from ai_travel_assistant.utils.mlflow_tracker import init_mlflow
from ai_travel_assistant.utils.logger import get_logger
from ai_travel_assistant.agent.graph.build_flight_booking_agent import build_flight_booking_graph
from ai_travel_assistant.agent.graph.build_weather_agent import build_weather_agent
from ai_travel_assistant.agent.prompts.prompts import build_controller_system_prompt

logger = get_logger(__name__)


# --- MainAgentGraph Class ---

class MainAgentGraph:
    """
    Main agent graph following architecture:
    Controller (tool-less) → Sub-agents → Finalizer (tool-less) → END
    """

    def __init__(self, enable_mlflow: bool = True, checkpoint_db_path: Optional[str] = None):
        """
        Initialize the main agent graph with LLM and controller chain.

        Args:
            enable_mlflow: Whether to enable MLflow tracking
            checkpoint_db_path: Path to SQLite checkpoint database.
                               If None, uses './data/checkpoints.sqlite'
        """
        if enable_mlflow:
            init_mlflow()

        # Set up checkpointing
        if checkpoint_db_path is None:
            checkpoint_db_path = "./data/checkpoints.sqlite"

        # Create data directory if it doesn't exist
        checkpoint_path = Path(checkpoint_db_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initializing Async SQLite checkpointer at: {checkpoint_db_path}")

        # Use absolute path for SQLite connection
        abs_path = Path(checkpoint_db_path).resolve()

        # Create checkpointer using AsyncSqliteSaver with aiosqlite connection
        # aiosqlite.connect() returns a coroutine, so we pass it directly
        self.checkpointer = AsyncSqliteSaver(conn=aiosqlite.connect(str(abs_path)))

        logger.info("Async SQLite checkpointer initialized successfully")

        # Create controller LLM with structured output
        logger.info("Initializing controller LLM")
        controller_model = make_llm().with_structured_output(
            ControllerDecision,
            method="function_calling"
        )

        # Get system prompt
        system_prompt_text = build_controller_system_prompt()
        system_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt_text),
            ("placeholder", "{messages}")
        ])

        # Create controller chain
        self.controller_chain = system_prompt | controller_model

        # Build the graph
        self.graph = self._build_graph()

        logger.info("MainAgentGraph initialized with checkpointing")

    def _build_graph(self):
        """Build the state graph."""
        # Build sub-agents
        weather_subgraph = build_weather_agent()
        flight_subgraph = build_flight_booking_graph()

        graph = StateGraph(AgentState)

        # Add nodes
        graph.add_node("query", self._query_node)
        graph.add_node("controller", self._controller_node)
        graph.add_node("weather", weather_subgraph)
        graph.add_node("flight", flight_subgraph)
        graph.add_node("clarification_handler", self._clarification_handler_node)
        graph.add_node("finalizer", self._finalizer_node)

        # Add edges
        graph.add_edge(START, "query")
        graph.add_edge("query", "controller")

        # Controller routes to sub-agents or finalizer
        graph.add_conditional_edges("controller", self._route_from_controller, {
            "weather": "weather",
            "flight": "flight",
            "finalizer": "finalizer"
        })

        # Sub-agents: check for clarification needs before finalizer
        graph.add_conditional_edges("weather", self._route_from_subagent, {
            "finalizer": "finalizer",
            "clarification": "clarification_handler"  # Handle clarification
        })
        graph.add_conditional_edges("flight", self._route_from_subagent, {
            "finalizer": "finalizer",
            "clarification": "clarification_handler"  # Handle clarification
        })

        # Clarification handler ends (waits for user input)
        graph.add_edge("clarification_handler", END)

        # Finalizer ends
        graph.add_edge("finalizer", END)

        # Compile with checkpointer for state persistence
        return graph.compile(checkpointer=self.checkpointer)

    def _query_node(self, state: AgentState) -> AgentState:
        """
        ENTRY: validates the incoming message.

        Note: With checkpointing, messages list contains full conversation history.
        We just validate that there's at least one message.
        """
        if not state.get("messages"):
            raise ValueError("query_node expects `messages` with at least one message.")

        # With checkpointing, just verify the latest message exists
        # (no need to check if first message is HumanMessage, as history accumulates)
        return state

    def _controller_node(self, state: AgentState) -> AgentState:
        """Controller node - tool-less LLM that routes to sub-agents."""
        messages = state["messages"]

        # Extract latest user request for logging
        user_request = ""
        for m in reversed(messages):
            if isinstance(m, HumanMessage):
                user_request = m.content
                break

        logger.info(f"Controller: {user_request[:100]}")

        # Check if sub-agent is waiting for user input based on handoff phase_hint
        handoff = state.get("handoff", {})
        phase_hint = handoff.get("payload", {}).get("phase_hint")
        context_messages = list(messages)  # Copy messages

        if phase_hint == "PENDING_SELECTION":
            logger.info(f"Controller: Detected phase_hint={phase_hint} - flight selection expected")
            # Add context message to help controller recognize selection intent
            context_msg = SystemMessage(content="CONTEXT: Flight agent is waiting for user to select from flight options shown. Parse user's response for flight selection (1-3).")
            context_messages.append(context_msg)
        elif phase_hint == "CONFIRM_FLIGHT":
            logger.info(f"Controller: Detected phase_hint={phase_hint} - flight confirmation expected")
            # Add context message to help controller recognize confirmation intent
            context_msg = SystemMessage(content="CONTEXT: Flight agent is waiting for user to confirm or reject booking. Parse user's response as yes/no confirmation (flight_confirmation: true/false).")
            context_messages.append(context_msg)

        # Invoke controller chain with full message history + context
        decision: ControllerDecision = self.controller_chain.invoke({"messages": context_messages})

        logger.info(f"→ {decision.target_agent} (confidence: {decision.confidence:.2f})")
        logger.info(f"→ args: {decision.args}")
        logger.info(f"→ missing_fields: {decision.missing_fields}")
        logger.info(f"→ {decision.reasoning}")

        # Create DELEGATE handoff envelope
        handoff = {
            "type": "DELEGATE",
            "target": decision.target_agent,
            "reason": decision.reasoning,
            "payload": decision.args
        }

        # Add missing_fields to needed if present
        if decision.missing_fields:
            handoff["needed"] = decision.missing_fields

        return {
            "route_hint": decision.target_agent,
            "handoff": handoff
        }

    def _route_from_controller(self, state: AgentState) -> Literal["weather", "flight", "finalizer"]:
        """Route based on controller's decision."""
        route_hint = state.get("route_hint", "finalizer")
        logger.info(f"Routing from controller: {route_hint}")

        if route_hint in ["weather", "flight", "finalizer"]:
            return route_hint

        # Default to finalizer
        return "finalizer"

    def _route_from_subagent(self, state: AgentState) -> Literal["finalizer", "clarification"]:
        """
        Route after sub-agent execution.
        If sub-agent needs clarification or confirmation, route to clarification handler.
        Otherwise, continue to finalizer.
        """
        handoff = state.get("handoff", {})

        # Check if sub-agent is asking for clarification or confirmation
        if isinstance(handoff, dict):
            handoff_type = handoff.get("type")

            if handoff_type == "NEEDS_CLARIFICATION":
                payload = handoff.get("payload", {})
                agent_name = payload.get("agent", "unknown")
                needed = handoff.get("needed", [])
                reason = handoff.get("reason", "clarification required")
                logger.warning(f"Sub-agent '{agent_name}' needs clarification: {reason}")
                logger.warning(f"Needed fields: {needed}")
                logger.info("Routing to clarification_handler")
                return "clarification"

            elif handoff_type == "NEEDS_CONFIRMATION":
                payload = handoff.get("payload", {})
                agent_name = payload.get("agent", "unknown")
                reason = handoff.get("reason", "confirmation required")
                logger.warning(f"Sub-agent '{agent_name}' needs confirmation: {reason}")
                logger.info("Routing to clarification_handler (for confirmation)")
                return "clarification"

        # Normal flow: continue to finalizer
        logger.info("Routing to finalizer (sub-agent completed)")
        return "finalizer"

    def _clarification_handler_node(self, state: AgentState) -> AgentState:
        """
        Clarification Handler - Formats NEEDS_CLARIFICATION handoff as user-facing message.

        Extracts the clarification question from the handoff and presents it to the user.
        """
        handoff = state.get("handoff", {})
        payload = handoff.get("payload", {})

        # Get clarification details
        agent_name = payload.get("agent", "assistant")
        needed = handoff.get("needed", [])
        reason = handoff.get("reason", "I need more information")

        # Check if there's a custom message in payload
        message = payload.get("message")
        if message:
            response = message
        else:
            # Generate default clarification message
            needed_str = ", ".join(needed) if needed else "some information"
            response = f"{reason}. Please provide: {needed_str}"

        logger.info(f"Clarification handler: presenting question to user")

        return {
            "messages": [AIMessage(content=response)]
        }

    def _finalizer_node(self, state: AgentState) -> AgentState:
        """Finalizer - synthesizes final response from sub-agent results."""
        handoff = state.get("handoff", {})
        subagent_outputs = state.get("subagent_outputs", {})

        logger.info("Finalizer synthesizing response")

        # Check for RETURN handoff from subagents
        if isinstance(handoff, dict) and handoff.get("type") == "RETURN":
            payload = handoff.get("payload", {})
            agent_name = payload.get("agent", "unknown")
            status = payload.get("status")

            logger.info(f"Finalizer: Processing RETURN handoff from '{agent_name}' with status={status}")

            if agent_name == "flight":
                if status == "booking_completed":
                    # Booking successfully completed
                    pnr = payload.get("pnr", "UNKNOWN")
                    origin = payload.get("origin", "?")
                    destination = payload.get("destination", "?")
                    start_date = payload.get("start_date", "?")
                    flight_number = payload.get("flight_number")
                    price_total = payload.get("price_total")
                    currency = payload.get("currency", "EUR")

                    response = f"✓ Booking confirmed!\n\n"
                    response += f"Booking Reference (PNR): {pnr}\n"
                    response += f"Route: {origin} → {destination}\n"
                    response += f"Date: {start_date}\n"

                    if flight_number:
                        response += f"Flight: {flight_number}\n"

                    if price_total:
                        response += f"Price: {price_total} {currency}\n"

                    response += f"\nYour booking has been saved. Have a great trip!"

                    logger.info(f"Finalizer: Booking completed with PNR={pnr}")

                    # Add system message to mark booking flow as complete
                    # This helps the controller understand that previous booking is done
                    system_msg = SystemMessage(
                        content="SYSTEM: Flight booking process completed successfully. Previous booking conversation should not influence new booking requests."
                    )

                    logger.info("Finalizer: Adding system message to mark booking flow complete")
                    return {
                        "messages": [
                            *state["messages"],
                            AIMessage(content=response),
                            system_msg
                        ]
                    }

                elif status == "success":
                    offers_count = payload.get("offers_count", 0)
                    offers = payload.get("offers", [])

                    # Format flight offers
                    response = f"Found {offers_count} flight options:\n\n"
                    for i, offer in enumerate(offers[:3], 1):
                        price_data = offer.get("price", {})
                        total = price_data.get("total", price_data.get("grandTotal", "N/A"))
                        currency = price_data.get("currency", "EUR")

                        # Get first segment for basic info
                        itineraries = offer.get("itineraries", [])
                        if itineraries:
                            segments = itineraries[0].get("segments", [])
                            if segments:
                                first_seg = segments[0]
                                departure = first_seg.get("departure", {})
                                arrival = first_seg.get("arrival", {})
                                carrier = first_seg.get("carrierCode", "??")

                                dep_time = departure.get("at", "")[:10] if departure.get("at") else ""

                                response += f"{i}. {carrier} flight: {departure.get('iataCode', '?')} → {arrival.get('iataCode', '?')} on {dep_time} - {currency} {total}\n"
                            else:
                                response += f"{i}. Price: {currency} {total}\n"
                        else:
                            response += f"{i}. Price: {currency} {total}\n"

                    response += "\nWhich flight would you like to book? (Reply with 1, 2, or 3)"

                    logger.info("Finalizer: responding with flight search results")

                elif status == "no_results":
                    error = payload.get("error", "No flights found")
                    response = f"Sorry, no flights found. {error}"
                    logger.info("Finalizer: no flight results")

                elif status == "error":
                    error = payload.get("error", "Unknown error")
                    response = f"Flight search failed: {error}"
                    logger.warning(f"Finalizer: flight search error - {error}")

                else:
                    response = "Flight search completed."

            else:
                reason = handoff.get("reason", "Operation completed")
                response = f"{agent_name} agent: {reason}"

        # Check legacy subagent_outputs (weather agent)
        elif "weather" in subagent_outputs:
            weather_data = subagent_outputs["weather"]
            response = weather_data.get("summary", "Weather information retrieved.")
            logger.info("Finalizer: responding with weather data")

        # Default response for greetings/simple queries
        else:
            response = "Hello! I'm your AI travel assistant. I can help with weather forecasts and flight bookings."
            logger.info("Finalizer: default greeting")

        return {"messages": [*state["messages"], AIMessage(content=response)]}

    def _create_initial_state(self, user_query: str) -> AgentState:
        """Create initial state with all required fields."""
        return {
            "messages": [HumanMessage(content=user_query)],
            "route_hint": None,
            "next_agent": None,
            "handoff": None,
            "subagent_outputs": {},
            "safety_flags": {}
        }

    def run(self, user_query: str, thread_id: str) -> dict:
        """
        Run the graph with a user query (synchronous).

        Args:
            user_query: The user's input query
            thread_id: Thread ID for checkpointing (format: "{user}_{session}")

        Returns:
            Final state dictionary after graph execution
        """
        # Append new message to conversation (checkpointer handles state continuity)
        input_state = {"messages": [HumanMessage(content=user_query)]}
        config = {"configurable": {"thread_id": thread_id}}

        # Run the graph
        logger.info(f"Invoking graph with query: {user_query[:100]}, thread_id: {thread_id}")
        final_state = self.graph.invoke(input_state, config)
        logger.info("Graph execution completed")

        return final_state

    async def arun(self, user_query: str, thread_id: str) -> dict:
        """
        Run the graph with a user query (asynchronous, non-streaming).

        Args:
            user_query: The user's input query
            thread_id: Thread ID for checkpointing (format: "{user}_{session}")

        Returns:
            Final state dictionary after graph execution
        """
        # Append new message to conversation (checkpointer handles state continuity)
        input_state = {"messages": [HumanMessage(content=user_query)]}
        config = {"configurable": {"thread_id": thread_id}}

        # Run the graph asynchronously
        logger.info(f"Invoking graph async with query: {user_query[:100]}, thread_id: {thread_id}")
        final_state = await self.graph.ainvoke(input_state, config)
        logger.info("Graph execution completed")

        return final_state

    async def astream_run(self, user_query: str, thread_id: str):
        """
        Run the graph with streaming output (asynchronous).

        Args:
            user_query: The user's input query
            thread_id: Thread ID for checkpointing (format: "{user}_{session}")

        Yields:
            Chunks from graph execution (node_name, node_output)
        """
        # Append new message to conversation (checkpointer handles state continuity)
        input_state = {"messages": [HumanMessage(content=user_query)]}
        config = {"configurable": {"thread_id": thread_id}}

        logger.info(f"Starting streaming graph execution with query: {user_query[:100]}, thread_id: {thread_id}")

        async for chunk in self.graph.astream(input_state, config):
            yield chunk

        logger.info("Graph streaming completed")


# --- Backward Compatibility ---

def build_graph(enable_mlflow: bool = True):
    """
    Build the main agent graph (backward compatibility function).

    Returns:
        Compiled graph from MainAgentGraph instance
    """
    agent = MainAgentGraph(enable_mlflow=enable_mlflow)
    return agent.graph
