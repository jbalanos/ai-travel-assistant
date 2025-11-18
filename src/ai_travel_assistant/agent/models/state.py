from __future__ import annotations
from typing import TypedDict, Dict, Any, List, Optional, Annotated, Literal, Set
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class FlightAgentState(TypedDict, total=False):
    # agent-local storage
    slots: Dict[str, Any]
    progress: Literal["idle","collecting","searching","await_user_choice","booked","done"]
    offers: List[Dict[str, Any]]
    booking_ref: Optional[str]

    # a readonly view of some main keys (snapshot)
    context: Dict[str, Any]  # e.g., {"messages": [...], "counts": {...}}

class Handoff(TypedDict, total=False):
    """
    Generic handoff envelope for inter-agent communication.

    Fields:
        type: Handoff type (e.g., "NEEDS_CLARIFICATION", "DELEGATE", "RETURN", "ERROR", "DONE")
        target: Where to hand off to (e.g., "controller", "human", "finalizer")
        reason: Human-readable explanation of why handoff is occurring
        needed: List of field names that are required (e.g., ["city", "origin"])
        payload: Agent-specific data (e.g., question text, examples, agent name)
    """
    type: Optional[str]
    target: Optional[Literal["controller","human","finalizer"]]
    reason: Optional[str]
    needed: Optional[List[str]]
    payload: Optional[Dict[str, Any]]


# ============================================================================
# Blackboard Pattern State for Flight Booking Agent
# ============================================================================

class SlotEvidence(TypedDict, total=False):
    """Evidence linking user input to normalized slot values."""
    user_phrase: str              # Original user input
    normalized_value: Any         # Normalized/validated value
    confidence: float             # 0.0-1.0
    source: str                   # e.g., "user_query", "llm_extraction", "api_validation"
    timestamp: str                # ISO timestamp


class Slot(TypedDict, total=False):
    """Individual slot with provenance tracking."""
    value: Any                    # The actual value (IATA code, date, etc.)
    confidence: float             # 0.0-1.0
    source: str                   # Where it came from (e.g., "user", "llm", "api")
    timestamp: str                # When it was set
    evidence: Optional[SlotEvidence]  # Traceability to user input


class FlightOffer(TypedDict, total=False):
    """Normalized flight offer with ranking metadata."""
    offer_id: str                 # Unique identifier
    raw_data: Dict[str, Any]      # Original API response
    price_total: float            # Total price
    currency: str                 # Currency code
    duration_minutes: int         # Total journey time
    stops: int                    # Number of stops
    repricing_hash: str           # For idempotency in price confirmation
    rank: int                     # Ranking (1=best)
    explanation: str              # Human-readable reason for ranking
    airline: str                  # Carrier code
    departure_time: str           # ISO timestamp
    arrival_time: str             # ISO timestamp


class AuditEvent(TypedDict, total=False):
    """Event-sourced audit log entry."""
    timestamp: str                # ISO timestamp
    actor: str                    # Who/what triggered this (e.g., "user", "validator", "search_node")
    action: str                   # What happened (e.g., "slot_set", "search_complete", "offer_selected")
    details: Dict[str, Any]       # Additional context
    idempotency_key: Optional[str]  # For deduplication


class BlackboardState(TypedDict, total=False):
    """
    Blackboard-pattern state for flight booking agent.

    Organized into sections for goals, slots, search context, decisions,
    events, and handoffs. Each item tracks provenance (source, confidence, timestamp).
    """

    # ========== A. Goals & Phase ==========
    goal: str                     # e.g., "BOOK_FLIGHT"
    phase: Literal[
        "COLLECT_SLOTS",          # Gathering required information
        "SEARCH",                 # Searching for flights
        "PENDING_SELECTION",      # Waiting for user to select flight
        "CONFIRM_FLIGHT",         # Price confirmation and user approval
        "PRESENT",                # Presenting options to user
        "HOLD",                   # Holding a reservation (optional)
        "CONFIRM",                # Confirming price
        "TICKET",                 # Creating booking/PNR
        "DONE",                   # Successfully completed
        "ERROR"                   # Error state
    ]
    next_needed: Set[str]         # Missing or requested slots (e.g., {"departure_date"})

    # ========== B. Slots (canonical, machine-checked) ==========
    # Required slots
    origin: Optional[Slot]        # Origin IATA code
    destination: Optional[Slot]   # Destination IATA code
    departure_date: Optional[Slot]  # ISO date
    pax: Optional[Slot]           # Number of passengers (default: 1)

    # Optional slots
    return_date: Optional[Slot]   # ISO date (for round-trip)
    cabin: Optional[Slot]         # Cabin class (ECONOMY, BUSINESS, etc.)
    bags: Optional[Slot]          # Baggage preferences

    # Soft preferences
    price_cap: Optional[Slot]     # Maximum price
    prefer_nonstop: Optional[Slot]  # Boolean preference
    avoid_red_eye: Optional[Slot]   # Boolean preference
    flex_days: Optional[Slot]     # Flexible date range (+/- N days)
    loyalty: Optional[Slot]       # Airline loyalty program

    # Evidence mapping (traceability)
    slot_evidence: Dict[str, List[SlotEvidence]]  # Maps slot names to evidence chain

    # ========== C. Search Context ==========
    search_params: Optional[Dict[str, Any]]  # Derived from slots, ready for API
    offers_raw: Optional[Dict[str, Any]]     # Raw API response (retained briefly)
    offers_top: List[FlightOffer]            # Top ≤5 normalized & ranked offers

    # ========== D. Decision & Commit ==========
    selected_offer_index: Optional[int]      # Index of selected offer in offers_top
    selected_offer: Optional[Dict[str, Any]] # The selected flight offer
    priced_offer: Optional[Dict[str, Any]]   # Priced offer from confirmation API
    selected_offer_id: Optional[str]         # Which offer user chose
    hold_token: Optional[str]                # Reservation hold token (if supported)
    hold_expires_at: Optional[str]           # ISO timestamp
    ticket_numbers: List[str]                # Issued ticket numbers
    pnr: Optional[str]                       # Passenger Name Record
    receipt_url: Optional[str]               # Booking confirmation URL

    # ========== E. Events & Audit (event-sourced) ==========
    events: List[AuditEvent]                 # Append-only audit log

    # ========== F. Handoff (to outer controller) ==========
    handoff_pending: Optional[Handoff]       # Current handoff request
                                             # Cleared by outer controller after delivery


# ============================================================================
# Main Agent State
# ============================================================================

class AgentState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]
    route_hint: Optional[str]                 # "weather" | "faq" | "flight" | "finalizer"
    next_agent: Optional[str]
    handoff: Optional[Handoff]                # Handoff envelope for inter-agent communication
    subagent_outputs: Dict[str, Any]          # {"weather": {...}, "faq": {...}, "flight": {...}}
    safety_flags: Dict[str, bool]

    # Flight agent blackboard (when flight agent is active)
    blackboard: Optional[BlackboardState]
