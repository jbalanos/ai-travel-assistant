# flight_state.py
from __future__ import annotations
from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, Field

class Slots(BaseModel):
    # raw texts (pre-normalization)
    origin_text: Optional[str] = None
    destination_text: Optional[str] = None
    # normalized
    origin_iata: Optional[str] = None       # e.g., "ATH"
    destination_iata: Optional[str] = None  # e.g., "CDG"
    # dates
    departure_date: Optional[str] = None    # YYYY-MM-DD
    return_date: Optional[str] = None
    # pax
    adults: int = 1

class SearchRef(BaseModel):
    offers_key: Optional[str] = None   # KV key in store for exact offers list
    summaries_key: Optional[str] = None  # KV key for compact list used in prompt
    offers_fresh: bool = False
    total_count: int = 0

class SelectionRef(BaseModel):
    selected_index: Optional[int] = None
    priced_offer_key: Optional[str] = None  # KV key for exact priced offer

class Confirmation(BaseModel):
    status: Literal["none", "pending", "confirmed"] = "none"
    amadeus_pnr: Optional[str] = None
    tracking_pnr: Optional[str] = None

class Traveler(BaseModel):
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    date_of_birth: Optional[str] = None  # YYYY-MM-DD
    email: Optional[str] = None
    phone: Optional[str] = None

class Travelers(BaseModel):
    primary: Traveler = Field(default_factory=Traveler)

class FlightAgentState(BaseModel):
    """
    Checkpointed state kept small:
    - messages: chat turns (managed by the prebuilt agent / parent graph)
    - slots/search/selection pointers: small fields & store keys
    """
    messages: List[Any] = Field(default_factory=list)
    slots: Slots = Field(default_factory=Slots)
    search: SearchRef = Field(default_factory=SearchRef)
    selection: SelectionRef = Field(default_factory=SelectionRef)
    confirmation: Confirmation = Field(default_factory=Confirmation)
    travelers: Travelers = Field(default_factory=Travelers)



def _append_messages(old: List[Any] | None, new: List[Any] | None) -> List[Any]:
    return (old or []) + (new or [])

def _last_write(old, new):
    return new if new is not None else old

FlightReducers: Dict[str, Any] = {
    "messages": _append_messages,
    "slots": _last_write,
    "search": _last_write,
    "selection": _last_write,
    "confirmation": _last_write,
    "travelers": _last_write,
}