"""
Flight Booking Agent - Complete booking flow with LLM-driven orchestration.

This module implements the flight booking agent following the MainAgentGraph pattern.
It orchestrates the complete 3-step Amadeus booking flow:
1. Location resolution (city name → IATA code)
2. Flight search
3. Price confirmation
4. Booking creation
"""

from __future__ import annotations
import json
from typing import Any, Dict, Literal
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import StateGraph, START, END


from ai_travel_assistant.agent.models.state import AgentState, BlackboardState, AuditEvent

from ai_travel_assistant.agent.llm import make_llm
from ai_travel_assistant.tools.amadeus_tools import AMADEUS_TOOLS
from ai_travel_assistant.utils.logger import get_logger

logger = get_logger(__name__)


# --- FlightBookingAgent Class ---

class FlightBookingAgent:
    """
    Flight booking agent following the MainAgentGraph pattern.

    This agent orchestrates the complete flight booking flow:
    1. Validation: Check if required data is present
    2. Execution: LLM-driven booking with tools (location, search, price, booking)
    """

    def __init__(self, temperature: float = 0.2):
        """
        Initialize the flight booking agent.

        Args:
            temperature: LLM temperature (lower for deterministic booking)
        """
        logger.info("Initializing FlightBookingAgent")

        # Create LLM with tools bound
        self.llm = make_llm(temperature=temperature)
        #self.llm_with_tools = self.llm.bind_tools(AMADEUS_TOOLS)

        # Configuration
        self.max_iterations = 10

        # Build the graph
        self.graph = self.build_flight_booking_agent()

        logger.info("FlightBookingAgent initialized")




    def _init_blackboard(self) -> BlackboardState:
        """Initialize a fresh blackboard state."""
        return {
            "goal": "BOOK_FLIGHT",
            "phase": "COLLECT_SLOTS",
            "next_needed": set(),
            "slot_evidence": {},
            "offers_top": [],
            "ticket_numbers": [],
            "events": [],
        }

    def _populate_slots_from_payload(self, blackboard: BlackboardState, payload: dict) -> None:
        """
        Populate blackboard slots from controller's payload.

        Reads extracted arguments from main controller and populates blackboard slots
        with proper provenance tracking (value, confidence, source, timestamp).

        Args:
            blackboard: Blackboard state to populate
            payload: Arguments from main controller (handoff.payload)
        """
        from datetime import datetime, timezone

        logger.info(f"Populating slots from payload: {payload}")

        # Populate origin
        if payload.get("origin") and not blackboard.get("origin"):
            blackboard["origin"] = {
                "value": payload["origin"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            logger.info(f"Set origin = {payload['origin']}")

        # Populate destination
        if payload.get("destination") and not blackboard.get("destination"):
            blackboard["destination"] = {
                "value": payload["destination"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            logger.info(f"Set destination = {payload['destination']}")

        # Populate dates from travel_window
        travel_window = payload.get("travel_window", {})

        # Handle exact departure date (travel_window.departure)
        if travel_window.get("departure") and not blackboard.get("departure_date"):
            blackboard["departure_date"] = {
                "value": travel_window["departure"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            logger.info(f"Set departure_date = {travel_window['departure']}")

        # Handle flexible date range (travel_window.from/to)
        if travel_window.get("from") and not blackboard.get("search_date_from"):
            blackboard["search_date_from"] = {
                "value": travel_window["from"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            logger.info(f"Set search_date_from = {travel_window['from']}")

        if travel_window.get("to") and not blackboard.get("search_date_to"):
            blackboard["search_date_to"] = {
                "value": travel_window["to"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            logger.info(f"Set search_date_to = {travel_window['to']}")

        # Populate return_date (for round trips)
        if travel_window.get("return") and not blackboard.get("return_date"):
            blackboard["return_date"] = {
                "value": travel_window["return"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            logger.info(f"Set return_date = {travel_window['return']}")

        # Populate pax (passengers)
        if payload.get("passengers") and not blackboard.get("pax"):
            blackboard["pax"] = {
                "value": payload["passengers"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            logger.info(f"Set pax = {payload['passengers']}")

        # Populate first_name
        if payload.get("first_name") and not blackboard.get("first_name"):
            blackboard["first_name"] = {
                "value": payload["first_name"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            logger.info(f"Set first_name = {payload['first_name']}")

        # Populate last_name
        if payload.get("last_name") and not blackboard.get("last_name"):
            blackboard["last_name"] = {
                "value": payload["last_name"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            logger.info(f"Set last_name = {payload['last_name']}")

# ============================================================================
# Node: Controller
# ============================================================================

    def _controller_node(self, state: AgentState) -> AgentState:
        """
        Controller Node - Phase orchestrator and handoff detector.

        Logic:
        1. If handoff_pending exists → publish to state.handoff and STOP
        2. If phase is unset → initialize blackboard with phase="COLLECT_SLOTS"
        3. If phase="COLLECT_SLOTS" → route to slots expert
        4. Otherwise → STOP (future phases not implemented in Draft 1)
        """
        blackboard = state.get("blackboard")

        # Initialize blackboard if not present
        if not blackboard:
            logger.info("Controller: Initializing blackboard")
            blackboard = self._init_blackboard()
            # Continue to populate slots from incoming handoff
            # Don't return early - let it flow to slot population

        # Check incoming handoff from main controller for resolution data
        incoming_handoff = state.get("handoff", {})
        incoming_payload = incoming_handoff.get("payload", {})

        # Check for pending handoff (publish to main agent and stop)
        handoff_pending = blackboard.get("handoff_pending")
        state_handoff = state.get("handoff")

        if handoff_pending:
            # Check if this handoff was already published to main state
            # Compare by ID (survives checkpoint serialization/deserialization)
            handoff_pending_id = handoff_pending.get("id")
            state_handoff_id = state_handoff.get("id") if state_handoff else None

            if handoff_pending_id and handoff_pending_id == state_handoff_id:
                # Handoff already published - waiting for response from main agent
                logger.info(f"Controller: Handoff {handoff_pending_id} already published, waiting for resolution")
                phase = blackboard.get("phase")

                # Check if we received resolution data for the handoff
                # For PENDING_SELECTION: need selection in incoming payload
                # For other handoffs: would check for other resolution signals

                if phase == "PENDING_SELECTION":
                    if incoming_payload.get("selection"):
                        # We have the selection, clear handoff and continue routing
                        logger.info("Controller: Received selection - clearing handoff and continuing")
                        blackboard["handoff_pending"] = None
                    else:
                        # Still waiting for selection
                        logger.info("Controller: Still waiting for selection from user - STOPPING")
                        return {"blackboard": blackboard}
                elif phase == "CONFIRM_FLIGHT":
                    if incoming_payload.get("flight_confirmation") is not None:
                        # We have the confirmation, clear handoff and continue routing
                        logger.info("Controller: Received confirmation - clearing handoff and continuing")
                        blackboard["handoff_pending"] = None
                    else:
                        # Still waiting for confirmation
                        logger.info("Controller: Still waiting for confirmation from user - STOPPING")
                        return {"blackboard": blackboard}
                elif phase == "TICKET":
                    # Check if we received passenger names
                    if incoming_payload.get("first_name") or incoming_payload.get("last_name"):
                        # We have name information, clear handoff and continue routing
                        logger.info("Controller: Received passenger names - clearing handoff and continuing")
                        blackboard["handoff_pending"] = None
                    else:
                        # Still waiting for passenger names
                        logger.info("Controller: Still waiting for passenger names from user - STOPPING")
                        return {"blackboard": blackboard}
                else:
                    # For other handoff types, still waiting for main agent
                    logger.info(f"Controller: Still waiting for handoff resolution (phase={phase}) - STOPPING")
                    return {"blackboard": blackboard}
            else:
                # New handoff - publish it to main state
                logger.info("Controller: New handoff detected - publishing to main agent")

                # Check if this is BOOKING_COMPLETED - if so, reset blackboard after publishing
                phase = blackboard.get("phase")
                if phase == "BOOKING_COMPLETED":
                    logger.info("Controller: BOOKING_COMPLETED - resetting blackboard after handoff")
                    # Publish handoff and clear blackboard for next booking
                    return {
                        "blackboard": None,  # Reset blackboard after booking completion
                        "handoff": handoff_pending
                    }

                # Publish handoff to main state
                return {
                    "blackboard": blackboard,
                    "handoff": handoff_pending
                }

        phase = blackboard.get("phase")
        logger.info(f"Controller: Current phase = {phase}")

        # Phase is unset - initialize
        if not phase:
            logger.info("Controller: Phase unset, setting to COLLECT_SLOTS")
            blackboard["phase"] = "COLLECT_SLOTS"
            blackboard["next_needed"] = {"origin", "destination", "departure_date"}
            #append_event(blackboard, "controller", "phase_set", {"phase": "COLLECT_SLOTS"})
            return {"blackboard": blackboard}

        # Phase routing - return updated blackboard so routing can see it
        if phase == "COLLECT_SLOTS":
            logger.info("Controller: Phase is COLLECT_SLOTS - will route to slots expert")
            return {"blackboard": blackboard}

        if phase == "SEARCH":
            logger.info("Controller: Phase is SEARCH - will route to search expert")
            return {"blackboard": blackboard}

        if phase == "PENDING_SELECTION":
            logger.info("Controller: Phase is PENDING_SELECTION - will route to search expert")
            return {"blackboard": blackboard}

        if phase == "CONFIRM_FLIGHT":
            logger.info("Controller: Phase is CONFIRM_FLIGHT - will route to confirm_flight expert")
            return {"blackboard": blackboard}

        if phase == "TICKET":
            logger.info("Controller: Phase is TICKET - will route to ticket_finalizer expert")
            return {"blackboard": blackboard}

        if phase == "BOOKING_COMPLETED":
            logger.info("Controller: Phase is BOOKING_COMPLETED - booking flow complete")
            # The handoff is already created by ticket_finalizer
            # Controller will publish it, then main controller will reset blackboard
            return {"blackboard": blackboard}

        # Other phases not implemented yet (PRESENT, etc.)
        logger.info(f"Controller: Phase '{phase}' not implemented - STOPPING")
        return {"blackboard": blackboard}

    

    def _validate_required_slots(self, blackboard: BlackboardState) -> list[str]:
        """
        Validate required slots in blackboard.

        Returns:
            List of missing slot names (empty if all present)
        """
        origin = blackboard.get("origin")
        destination = blackboard.get("destination")
        departure_date = blackboard.get("departure_date")
        search_date_from = blackboard.get("search_date_from")

        logger.info(f"SlotsExpert: Current slots - origin={origin}, destination={destination}, departure_date={departure_date}, search_date_from={search_date_from}")

        # Check what's missing
        missing = []
        if not origin or not origin.get("value"):
            missing.append("origin")
        if not destination or not destination.get("value"):
            missing.append("destination")

        # Need either exact departure_date OR flexible search_date_from
        has_date = (departure_date and departure_date.get("value")) or (search_date_from and search_date_from.get("value"))
        if not has_date:
            missing.append("departure_date")

        return missing

    def _slots_expert_node(self, state: AgentState) -> AgentState:
        """
        Slots & Preferences Expert Node.

        Role: Populate and validate required slots.

        Logic:
        1. Populate slots from handoff.payload (from main controller)
        2. Validate required slots (origin, destination, departure_date)
        3. If missing → create NEEDS_CLARIFICATION handoff
        4. If complete → transition to SEARCH phase
        """
        import uuid

        blackboard = state.get("blackboard", {})

        logger.info("SlotsExpert: Starting slot population and validation")

        # Step 1: Populate slots from incoming handoff payload
        handoff = state.get("handoff", {})
        payload = handoff.get("payload", {})

        logger.info(f"SlotsExpert: Received handoff type={handoff.get('type')}, payload={payload}")

        if payload:
            logger.info("SlotsExpert: Populating slots from payload...")
            self._populate_slots_from_payload(blackboard, payload)
        else:
            logger.warning("SlotsExpert: No payload found in handoff!")

        # Step 2: Validate required slots
        logger.info("SlotsExpert: Validating required slots")
        missing = self._validate_required_slots(blackboard)

        logger.info(f"SlotsExpert: Missing slots = {missing}")

        # Case A: Missing slots → create handoff
        if missing:
            logger.warning(f"SlotsExpert: Creating NEEDS_CLARIFICATION handoff for {missing}")

            handoff_pending = {
                "id": str(uuid.uuid4()),  # Unique ID for tracking across checkpoints
                "type": "NEEDS_CLARIFICATION",
                "target": "human",
                "reason": "Missing required flight booking information",
                "needed": missing,
                "payload": {
                    "agent": "flight",
                    "phase_hint": "COLLECT_SLOTS",
                    "message": f"To proceed with flight booking, I need: {', '.join(missing)}"
                }
            }

            blackboard["handoff_pending"] = handoff_pending
            blackboard["next_needed"] = set(missing)

            return {"blackboard": blackboard}

        # Case B: All slots present → move to SEARCH phase
        logger.info("SlotsExpert: All required slots present - transitioning to SEARCH")

        blackboard["phase"] = "SEARCH"
        blackboard["handoff_pending"] = None
        blackboard["next_needed"] = set()

        return {"blackboard": blackboard}

    async def _search_expert_node(self, state: AgentState) -> AgentState:
        """
        Search Expert Node - Handles flight search and selection.

        Two-phase operation:
        1. SEARCH phase: Call Amadeus API, present options, set PENDING_SELECTION
        2. PENDING_SELECTION phase: Get selection from handoff, save it, advance to CONFIRM_FLIGHT
        """
        from ai_travel_assistant.mcp.amadeus_server import amadeus_search_flights

        blackboard = state.get("blackboard", {})
        phase = blackboard.get("phase")

        logger.info(f"SearchExpert: Handling phase={phase}")

        # PHASE 2: Handle flight selection (PENDING_SELECTION)
        if phase == "PENDING_SELECTION":
            logger.info("SearchExpert: Processing flight selection")

            # Get selection from incoming handoff (from main controller)
            incoming_handoff = state.get("handoff", {})
            incoming_payload = incoming_handoff.get("payload", {})
            selection = incoming_payload.get("selection")

            if selection is not None:
                selected_index = selection - 1  # Convert to 0-based
                offers = blackboard.get("offers_top", [])

                if selected_index < len(offers):
                    selected_offer = offers[selected_index]
                    logger.info(f"SearchExpert: User selected flight {selection}")

                    # Save selection in blackboard
                    blackboard["selected_offer_index"] = selected_index
                    blackboard["selected_offer"] = selected_offer

                    # Clear the handoff_pending
                    blackboard["handoff_pending"] = None

                    # Advance phase to CONFIRM_FLIGHT
                    blackboard["phase"] = "CONFIRM_FLIGHT"

                    logger.info(f"SearchExpert: Selection saved, advancing to CONFIRM_FLIGHT")

                    return {"blackboard": blackboard}
                else:
                    logger.error(f"SearchExpert: Selection {selection} out of range (have {len(offers)} offers)")
            else:
                logger.error("SearchExpert: No selection found in incoming handoff")

            # If we get here, selection was invalid
            return {"blackboard": blackboard}

        # PHASE 1: Execute flight search (SEARCH)
        logger.info("SearchExpert: Starting flight search")

        # Extract slots
        origin = blackboard.get("origin", {}).get("value")
        destination = blackboard.get("destination", {}).get("value")
        departure_date = blackboard.get("departure_date", {}).get("value")
        return_date = blackboard.get("return_date", {}).get("value")
        pax = blackboard.get("pax", {}).get("value", 1)

        logger.info(f"SearchExpert: Searching {origin} → {destination} on {departure_date}, pax={pax}")

        # Call Amadeus API directly (no MCP wrapper)
        try:
            result_data = await amadeus_search_flights(
                origin=origin,
                destination=destination,
                departure_date=departure_date,
                adults=pax,
                return_date=return_date,
                max_results=5
            )

            if result_data.get("data"):
                offers = result_data["data"]
                logger.info(f"SearchExpert: Found {len(offers)} flight offers")

                # Store offers in blackboard
                blackboard["offers_top"] = offers
                blackboard["phase"] = "PENDING_SELECTION"

                # Create RETURN handoff with success - ask user to select
                import uuid
                handoff_pending = {
                    "id": str(uuid.uuid4()),  # Unique ID for tracking across checkpoints
                    "type": "RETURN",
                    "target": "controller",
                    "reason": f"Found {len(offers)} flight options - please select which flight you want",
                    "payload": {
                        "agent": "flight",
                        "phase_hint": "PENDING_SELECTION",  # For main controller context
                        "status": "success",
                        "offers_count": len(offers),
                        "offers": offers[:3]  # Return top 3 offers
                    }
                }

                blackboard["handoff_pending"] = handoff_pending

                return {"blackboard": blackboard}

            else:
                error = result_data.get("error", "No flights found")
                logger.warning(f"SearchExpert: No results - {error}")

                # Create RETURN handoff with no results
                import uuid
                handoff_pending = {
                    "id": str(uuid.uuid4()),  # Unique ID for tracking across checkpoints
                    "type": "RETURN",
                    "target": "controller",
                    "reason": "No flights found for the specified criteria",
                    "payload": {
                        "agent": "flight",
                        "status": "no_results",
                        "error": error
                    }
                }

                blackboard["handoff_pending"] = handoff_pending
                blackboard["phase"] = "DONE"

                return {"blackboard": blackboard}

        except Exception as e:
            logger.error(f"SearchExpert: Exception - {e}")

            # Create RETURN handoff with error
            import uuid
            handoff_pending = {
                "id": str(uuid.uuid4()),  # Unique ID for tracking across checkpoints
                "type": "RETURN",
                "target": "controller",
                "reason": f"Flight search failed: {str(e)}",
                "payload": {
                    "agent": "flight",
                    "status": "error",
                    "error": str(e)
                }
            }

            blackboard["handoff_pending"] = handoff_pending
            blackboard["phase"] = "ERROR"

            return {"blackboard": blackboard}

    async def _confirm_flight_node(self, state: AgentState) -> AgentState:
        """
        Confirm Flight Node - Price confirmation and final user approval.

        Flow:
        1. Call Amadeus Price API with selected flight
        2. Create handoff asking for final confirmation (yes/no)
        3. Wait for user response
        4. If confirmed → advance to TICKET phase
        5. If rejected → return to search
        """
        from ai_travel_assistant.mcp.amadeus_server import amadeus_price_flight

        blackboard = state.get("blackboard", {})
        phase = blackboard.get("phase")

        logger.info(f"ConfirmExpert: Starting confirmation process")

        # Check if we're waiting for user confirmation
        incoming_handoff = state.get("handoff", {})
        incoming_payload = incoming_handoff.get("payload", {})
        flight_confirmation = incoming_payload.get("flight_confirmation")

        # If we have a confirmation response
        if flight_confirmation is not None:
            logger.info(f"ConfirmExpert: Received confirmation = {flight_confirmation}")

            if flight_confirmation:
                # User confirmed - advance to TICKET
                blackboard["phase"] = "TICKET"
                blackboard["handoff_pending"] = None
                logger.info("ConfirmExpert: User confirmed - advancing to TICKET")
                return {"blackboard": blackboard}
            else:
                # User rejected - go back to search
                blackboard["phase"] = "SEARCH"
                blackboard["handoff_pending"] = None
                blackboard["selected_offer"] = None
                blackboard["selected_offer_index"] = None
                blackboard["priced_offer"] = None
                logger.info("ConfirmExpert: User rejected - returning to SEARCH")
                return {"blackboard": blackboard}

        # Otherwise, we need to price the flight and ask for confirmation
        selected_offer = blackboard.get("selected_offer")

        if not selected_offer:
            logger.error("ConfirmExpert: No selected offer found")
            blackboard["phase"] = "ERROR"
            return {"blackboard": blackboard}

        try:
            logger.info("ConfirmExpert: Calling price API")
            price_result = await amadeus_price_flight(flight_offer=selected_offer)

            if price_result.get("data"):
                priced_offer = price_result["data"]
                logger.info(f"ConfirmExpert: Price confirmed")

                # Save priced offer in blackboard
                blackboard["priced_offer"] = priced_offer

                # Extract price details for user
                price_total = priced_offer.get("price", {}).get("total")
                currency = priced_offer.get("price", {}).get("currency")

                # Create confirmation handoff
                import uuid
                handoff_pending = {
                    "id": str(uuid.uuid4()),  # Unique ID for tracking across checkpoints
                    "type": "NEEDS_CONFIRMATION",
                    "target": "human",
                    "reason": f"Please confirm booking for {price_total} {currency}",
                    "payload": {
                        "agent": "flight",
                        "phase_hint": "CONFIRM_FLIGHT",
                        "priced_offer": priced_offer,
                        "message": f"Final price: {price_total} {currency}. Would you like to proceed with this booking?"
                    }
                }

                blackboard["handoff_pending"] = handoff_pending
                logger.info("ConfirmExpert: Created NEEDS_CONFIRMATION handoff")

                return {"blackboard": blackboard}

            else:
                error = price_result.get("error", "Price confirmation failed")
                logger.error(f"ConfirmExpert: Price API error - {error}")

                # Create error handoff
                import uuid
                handoff_pending = {
                    "id": str(uuid.uuid4()),  # Unique ID for tracking across checkpoints
                    "type": "RETURN",
                    "target": "controller",
                    "reason": f"Price confirmation failed: {error}",
                    "payload": {
                        "agent": "flight",
                        "status": "error",
                        "error": error
                    }
                }

                blackboard["handoff_pending"] = handoff_pending
                blackboard["phase"] = "ERROR"

                return {"blackboard": blackboard}

        except Exception as e:
            logger.error(f"ConfirmExpert: Exception - {e}")

            import uuid
            handoff_pending = {
                "id": str(uuid.uuid4()),  # Unique ID for tracking across checkpoints
                "type": "RETURN",
                "target": "controller",
                "reason": f"Price confirmation failed: {str(e)}",
                "payload": {
                    "agent": "flight",
                    "status": "error",
                    "error": str(e)
                }
            }

            blackboard["handoff_pending"] = handoff_pending
            blackboard["phase"] = "ERROR"

            return {"blackboard": blackboard}

    async def _ticket_finalizer_expert_node(self, state: AgentState) -> AgentState:
        """
        Ticket Finalizer Expert - Creates final booking and saves to database.

        Flow:
        1. Check if passenger names are present (first_name and last_name required)
        2. If missing → create NEEDS_CLARIFICATION handoff
        3. Extract booking details from blackboard (priced_offer, slots)
        4. Generate PNR (Passenger Name Record)
        5. Create ticket object with booking details
        6. Save to database
        7. Return success handoff with PNR
        """
        from ai_travel_assistant.utils.bookings_db import get_bookings_db
        import json

        blackboard = state.get("blackboard", {})
        logger.info("TicketFinalizer: Starting ticket creation")

        # Extract passenger name slots first
        first_name_slot = blackboard.get("first_name", {})
        last_name_slot = blackboard.get("last_name", {})

        # Check if we received names from incoming handoff
        incoming_handoff = state.get("handoff", {})
        incoming_payload = incoming_handoff.get("payload", {})

        # Populate names from incoming payload if present
        if incoming_payload.get("first_name") and not first_name_slot.get("value"):
            from datetime import datetime, timezone
            first_name_slot = {
                "value": incoming_payload["first_name"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            blackboard["first_name"] = first_name_slot
            logger.info(f"TicketFinalizer: Set first_name = {incoming_payload['first_name']}")

        if incoming_payload.get("last_name") and not last_name_slot.get("value"):
            from datetime import datetime, timezone
            last_name_slot = {
                "value": incoming_payload["last_name"],
                "confidence": 1.0,
                "source": "controller",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            blackboard["last_name"] = last_name_slot
            logger.info(f"TicketFinalizer: Set last_name = {incoming_payload['last_name']}")

        # Validate passenger names are present
        first_name = first_name_slot.get("value")
        last_name = last_name_slot.get("value")

        missing = []
        if not first_name:
            missing.append("first_name")
        if not last_name:
            missing.append("last_name")

        # If names are missing, ask for them
        if missing:
            logger.warning(f"TicketFinalizer: Missing passenger information: {missing}")

            import uuid
            handoff_pending = {
                "id": str(uuid.uuid4()),  # Unique ID for tracking across checkpoints
                "type": "NEEDS_CLARIFICATION",
                "target": "human",
                "reason": "Passenger name required to complete booking",
                "needed": missing,
                "payload": {
                    "agent": "flight",
                    "phase_hint": "TICKET",
                    "message": "To complete your booking, I need your first name and last name. What is your full name?"
                }
            }

            blackboard["handoff_pending"] = handoff_pending
            logger.info("TicketFinalizer: Created NEEDS_CLARIFICATION handoff for passenger names")

            return {"blackboard": blackboard}

        # Extract other booking details
        priced_offer = blackboard.get("priced_offer")
        origin_slot = blackboard.get("origin", {})
        destination_slot = blackboard.get("destination", {})
        departure_date_slot = blackboard.get("departure_date", {})
        return_date_slot = blackboard.get("return_date", {})

        origin = origin_slot.get("value", "UNKNOWN")
        destination = destination_slot.get("value", "UNKNOWN")
        start_date = departure_date_slot.get("value", "UNKNOWN")
        end_date = return_date_slot.get("value") if return_date_slot else None

        # Build customer name from first_name and last_name
        first_name = first_name_slot.get("value")
        last_name = last_name_slot.get("value")
        customer_name = None
        if first_name and last_name:
            customer_name = f"{first_name} {last_name}"
        elif first_name:
            customer_name = first_name
        elif last_name:
            customer_name = last_name

        # Extract price info
        price_total = None
        currency = None
        flight_number = None

        if priced_offer:
            price_data = priced_offer.get("price", {})
            price_total = price_data.get("total") or price_data.get("grandTotal")
            currency = price_data.get("currency", "EUR")

            # Extract flight number from first segment
            itineraries = priced_offer.get("itineraries", [])
            if itineraries:
                segments = itineraries[0].get("segments", [])
                if segments:
                    first_seg = segments[0]
                    carrier = first_seg.get("carrierCode", "")
                    number = first_seg.get("number", "")
                    if carrier and number:
                        flight_number = f"{carrier}{number}"

        try:
            # Get database instance
            db = get_bookings_db()

            # Create booking in database
            booking = db.create_booking(
                origin=origin,
                destination=destination,
                start_date=start_date,
                end_date=end_date,
                flight_number=flight_number,
                customer_name=customer_name,
                price_total=str(price_total) if price_total else None,
                currency=currency,
                booking_data=json.dumps(priced_offer) if priced_offer else None
            )

            pnr = booking["pnr"]
            logger.info(f"TicketFinalizer: Booking created with PNR={pnr}")

            # Save PNR to blackboard
            blackboard["pnr"] = pnr
            blackboard["ticket_numbers"] = [pnr]
            blackboard["phase"] = "BOOKING_COMPLETED"

            # Create success handoff with booking details
            import uuid
            handoff_pending = {
                "id": str(uuid.uuid4()),  # Unique ID for tracking across checkpoints
                "type": "RETURN",
                "target": "controller",
                "reason": f"Booking completed successfully with PNR {pnr}",
                "payload": {
                    "agent": "flight",
                    "status": "booking_completed",
                    "pnr": pnr,
                    "origin": origin,
                    "destination": destination,
                    "start_date": start_date,
                    "end_date": end_date,
                    "flight_number": flight_number,
                    "price_total": price_total,
                    "currency": currency,
                    "booking_id": booking["id"]
                }
            }

            blackboard["handoff_pending"] = handoff_pending
            logger.info("TicketFinalizer: Success handoff created with booking confirmation")

            return {"blackboard": blackboard}

        except Exception as e:
            logger.error(f"TicketFinalizer: Exception - {e}")

            # Create error handoff
            import uuid
            handoff_pending = {
                "id": str(uuid.uuid4()),  # Unique ID for tracking across checkpoints
                "type": "RETURN",
                "target": "controller",
                "reason": f"Ticket creation failed: {str(e)}",
                "payload": {
                    "agent": "flight",
                    "status": "error",
                    "error": str(e)
                }
            }

            blackboard["handoff_pending"] = handoff_pending
            blackboard["phase"] = "ERROR"

            return {"blackboard": blackboard}

    def build_flight_booking_agent(self):
        """
        Build Flight Booking Agent using Blackboard Pattern.

        Flow:
        1. START → controller
        2. controller → [slots_expert | search_expert | stop]
        3. slots_expert → controller
        4. search_expert → controller
        5. controller checks handoff_pending → stop

        Stops when:
        - handoff_pending is created (NEEDS_CLARIFICATION or RETURN)
        """
        graph = StateGraph(AgentState)

        # Add nodes
        graph.add_node("controller", self._controller_node)
        graph.add_node("slots_expert", self._slots_expert_node)
        graph.add_node("search_expert", self._search_expert_node)
        graph.add_node("confirm_flight", self._confirm_flight_node)
        graph.add_node("ticket_finalizer", self._ticket_finalizer_expert_node)

        # Routing
        graph.add_edge(START, "controller")

        graph.add_conditional_edges(
            "controller",
            self._route_from_controller,
            {
                "slots_expert": "slots_expert",
                "search_expert": "search_expert",
                "confirm_flight": "confirm_flight",
                "ticket_finalizer": "ticket_finalizer",
                "stop": END,
            }
        )

        # Experts always return to controller
        graph.add_edge("slots_expert", "controller")
        graph.add_edge("search_expert", "controller")
        graph.add_edge("confirm_flight", "controller")
        graph.add_edge("ticket_finalizer", "controller")

        logger.info("FlightBlackboardAgent graph built successfully")
        return graph.compile()


# ============================================================================
# Routing Functions
# ============================================================================

    def _route_from_controller(self, state: AgentState) -> Literal["slots_expert", "search_expert", "confirm_flight", "ticket_finalizer", "stop"]:
        """
        Route after controller node.

        - If handoff just published to main agent → stop
        - If phase="COLLECT_SLOTS" → go to slots expert
        - If phase="SEARCH" or "PENDING_SELECTION" → go to search expert
        - If phase="CONFIRM_FLIGHT" → go to confirm_flight expert
        - If phase="TICKET" → go to ticket_finalizer expert
        - Otherwise → stop
        """
        blackboard = state.get("blackboard", {})

        # Check if controller just published a handoff to main agent
        # Compare by ID (survives checkpoint serialization/deserialization)
        handoff_pending = blackboard.get("handoff_pending")
        state_handoff = state.get("handoff")

        handoff_pending_id = handoff_pending.get("id") if handoff_pending else None
        state_handoff_id = state_handoff.get("id") if state_handoff else None

        if handoff_pending_id and handoff_pending_id == state_handoff_id:
            logger.info(f"Routing: Handoff {handoff_pending_id} just published to main agent → STOP")
            return "stop"

        phase = blackboard.get("phase")

        if phase == "COLLECT_SLOTS":
            logger.info("Routing: Phase is COLLECT_SLOTS → slots_expert")
            return "slots_expert"

        if phase == "SEARCH" or phase == "PENDING_SELECTION":
            logger.info(f"Routing: Phase is {phase} → search_expert")
            return "search_expert"

        if phase == "CONFIRM_FLIGHT":
            logger.info("Routing: Phase is CONFIRM_FLIGHT → confirm_flight")
            return "confirm_flight"

        if phase == "TICKET":
            logger.info("Routing: Phase is TICKET → ticket_finalizer")
            return "ticket_finalizer"

        # All other phases → stop (not implemented yet)
        logger.info(f"Routing: Phase '{phase}' → STOP (not implemented)")
        return "stop"


    def _route_from_slots_expert(self, state: AgentState) -> Literal["controller"]:
        """
        Route after slots expert node.

        Always return to controller - controller handles handoff publishing and stopping.
        """
        logger.info("Routing: Slots expert complete → return to controller")
        return "controller"



    def _build_system_prompt(self, flight_params: Dict[str, Any]) -> str:
        """
        Build system prompt for flight booking agent.

        Args:
            flight_params: Validated flight parameters from handoff

        Returns:
            System prompt string
        """
        return f"""You are a flight booking specialist AI. Your job is to complete a 3-step flight booking process using the Amadeus API.

        **LOCATION HANDLING (IMPORTANT):**

        Before searching flights, check if origin/destination are IATA codes:
        - **If city name** (e.g., "Athens", "New York", "Paris"):
        1. Use `search_location(keyword="city_name")` to get IATA code
        2. Prefer CITY type codes (covers all airports in that city)
        3. Use first result (most relevant)

        - **If already IATA code** (3 letters uppercase, e.g., "ATH", "JFK"):
        Use directly in flight search

        **Examples:**
        - "Athens" → search_location("Athens") → "ATH" ✓
        - "New York" → search_location("New York") → "NYC" or "JFK" ✓
        - "ATH" → Already IATA code, use directly ✓

        **BOOKING FLOW:**

        1. **LOCATION RESOLUTION**: Convert city names to IATA codes (if needed)
        - Use `search_location` for city names
        - Skip if already IATA codes

        2. **SEARCH**: Use `search_flights` to find available flights
        - Use IATA codes from step 1
        - Consider cabin class, max stops, budget constraints
        - Get top 3-5 flight offers

        3. **PRICE CONFIRMATION**: Use `price_flight_offer` to confirm selected flight
        - CRITICAL: Always confirm price before booking
        - Handle price discrepancies (code 37200) by searching again
        - Handle availability issues by selecting alternative flight

        4. **BOOKING**: Use `create_flight_booking` to create reservation
        - Use the PRICED offer from step 3 (not from search)
        - Include complete traveler information
        - Do NOT include payment info (self-service account)

        **ERROR HANDLING:**

        - **Price Discrepancy (37200)**: Search again, prices changed
        - **Not Available**: Select next best flight from search results
        - **Location Not Found**: Ask user for clarification
        - **Missing Info**: Return error with missing field details

        **CURRENT BOOKING REQUEST:**

        {json.dumps(flight_params, indent=2)}

        **IMPORTANT RULES:**

        1. Always resolve locations → search → price → book (in this order)
        2. Never skip location resolution if city names provided
        3. Never skip price confirmation
        4. If price changes, re-search and select new option
        5. Prefer direct flights if available and within budget
        6. Select best value (balance price/duration/stops)
        7. If booking fails, provide clear error message

        **OUTPUT:**

        When complete, provide a summary including:
        - Selected flight details (airline, flight number, times)
        - Final confirmed price
        - PNR (booking reference)
        - Any warnings or important notes

        Begin the booking process now.
        """


# ============================================================================
# Backward Compatibility Function
# ============================================================================

def build_flight_booking_graph(temperature: float = 0.2):
    """
    Build the flight booking subgraph (backward compatibility function).

    This function provides backward compatibility for the main agent graph.
    It creates a FlightBookingAgent instance and returns its compiled graph.

    Args:
        temperature: LLM temperature (unused in blackboard implementation)

    Returns:
        Compiled flight booking subgraph using blackboard pattern
    """
    agent = FlightBookingAgent(temperature=temperature)
    return agent.graph