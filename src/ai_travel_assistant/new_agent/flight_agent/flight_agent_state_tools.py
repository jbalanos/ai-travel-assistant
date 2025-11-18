# flight_state_tools.py
from __future__ import annotations
import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

# ---- Helpers -----------------------------------------------------------------

def _thread_id(config: Optional[RunnableConfig] = None) -> str:
    """Extract thread_id from config or execution context."""
    # Try explicit config parameter first (legacy)
    if config:
        return config.get("configurable", {}).get("thread_id", "default")

    # Fall back to ensure_config() to get from execution context
    try:
        from langchain_core.runnables import ensure_config
        runtime_config = ensure_config()
        return runtime_config.get("configurable", {}).get("thread_id", "default")
    except Exception:
        return "default"

def _ns(thread_id: str) -> Tuple[str, str]:
    # (collection, keyspace) – simple and predictable
    return ("flight", thread_id)

def _ok(message: str, **extra) -> str:
    return json.dumps({"status": "OK", "message": message, **extra})

def _err(message: str) -> str:
    return json.dumps({"status": "ERROR", "message": message})

def _to_int(x) -> Optional[int]:
    try:
        return int(x) if x is not None else None
    except Exception:
        return None

def _get_value(item, default=None):
    """Extract .value from Item object returned by store.get()"""
    return item.value if item else default

# ---- Factories ---------------------------------------------------------------

def make_slots_tools(store):
    @tool
    def set_slots(
        origin_iata: Optional[str] = None,
        destination_iata: Optional[str] = None,
        departure_date: Optional[str] = None,
        return_date: Optional[str] = None,
        adults: Optional[int] = None,
        origin_text: Optional[str] = None,
        destination_text: Optional[str] = None,
        config: Optional[RunnableConfig] = None,
    ) -> str:
        """Update slot fields you are certain about. Omitting a field leaves it unchanged."""
        tid = _thread_id(config); bucket = _ns(tid)
        current: Dict[str, Any] = _get_value(store.get(bucket, "slots"), {})
        if origin_iata is not None: current["origin_iata"] = origin_iata.strip().upper()
        if destination_iata is not None: current["destination_iata"] = destination_iata.strip().upper()
        if departure_date is not None: current["departure_date"] = departure_date.strip()
        if return_date is not None: current["return_date"] = return_date.strip()
        if adults is not None:
            ai = _to_int(adults)
            if not ai or ai <= 0:
                return _err("adults must be a positive integer")
            current["adults"] = ai
        if origin_text is not None: current["origin_text"] = origin_text.strip()
        if destination_text is not None: current["destination_text"] = destination_text.strip()
        store.put(bucket, "slots", current)
        return _ok("slots updated", slots=current)

    @tool
    def get_slots(config: Optional[RunnableConfig] = None) -> str:
        """Retrieve current slot values."""
        tid = _thread_id(config); bucket = _ns(tid)
        return json.dumps(_get_value(store.get(bucket, "slots"), {}))
    return set_slots, get_slots


def make_offer_tools(store):
    @tool
    def remember_flight_offers(offers_json: str, config: Optional[RunnableConfig] = None) -> str:
        """
        Persist the EXACT Amadeus flight search results.
        Pass the complete JSON result from amadeus_search_flights (can be whole response or just data array).
        Also derive small summaries for UI/prompt.
        Returns a KV key you can keep in checkpointed state.
        """
        tid = _thread_id(config); bucket = _ns(tid)
        try:
            parsed = json.loads(offers_json)

            # Handle both formats: whole response {"data": [...]} or just the array [...]
            if isinstance(parsed, dict) and "data" in parsed:
                offers = parsed["data"]
            elif isinstance(parsed, list):
                offers = parsed
            else:
                return _err("offers_json must be a JSON array or object with 'data' field")

            if not offers:
                return _err("offers array is empty")
        except Exception as e:
            return _err(f"invalid JSON: {e}")

        offers_key = f"offers:{uuid.uuid4()}"
        store.put(bucket, offers_key, offers)

        # Build compact summaries (cap to avoid bloat)
        summaries: List[Dict[str, Any]] = []
        for i, off in enumerate(offers[:10]):
            price = off.get("price") or {}
            itins = off.get("itineraries") or []
            seg0 = (itins[0]["segments"][0] if itins and itins[0].get("segments") else {})
            summaries.append({
                "index": i,
                "airline": seg0.get("carrierCode") or (seg0.get("operating") or {}).get("carrierCode"),
                "depart_time": (seg0.get("departure") or {}).get("at"),
                "duration": itins[0].get("duration") if itins else None,
                "price_total": price.get("total"),
                "currency": price.get("currency"),
            })
        summaries_key = f"summaries:{uuid.uuid4()}"
        store.put(bucket, summaries_key, summaries)

        # For convenience, also set the "current" pointers
        # (These are KV pointers; you’ll copy them into checkpointed state from the agent flow if you wish.)
        store.put(bucket, "current_offers_key", offers_key)
        store.put(bucket, "current_summaries_key", summaries_key)
        store.put(bucket, "current_offers_count", len(offers))
        return _ok("stored flight offers", offers_key=offers_key, summaries_key=summaries_key, count=len(offers))

    @tool
    def get_saved_flight_offers(offers_key: Optional[str] = None, config: Optional[RunnableConfig] = None) -> str:
        """
        Fetch the exact offers list by key. If key omitted, use 'current_offers_key'.
        """
        tid = _thread_id(config); bucket = _ns(tid)
        key = offers_key or _get_value(store.get(bucket, "current_offers_key"))
        if not key:
            return json.dumps([])
        return json.dumps(_get_value(store.get(bucket, key), []))

    @tool
    def get_flight_offer_summaries(summaries_key: Optional[str] = None, config: Optional[RunnableConfig] = None) -> str:
        """Fetch flight offer summaries by key. If key omitted, use 'current_summaries_key'."""
        tid = _thread_id(config); bucket = _ns(tid)
        key = summaries_key or _get_value(store.get(bucket, "current_summaries_key"))
        if not key:
            return json.dumps([])
        return json.dumps(_get_value(store.get(bucket, key), []))
    return remember_flight_offers, get_saved_flight_offers, get_flight_offer_summaries


def make_selection_and_pricing_tools(store):
    @tool
    def set_selection(index: int, config: Optional[RunnableConfig] = None) -> str:
        """
        Select an offer by index from the current offers_key and persist selection.
        """
        tid = _thread_id(config); bucket = _ns(tid)
        offers_key = _get_value(store.get(bucket, "current_offers_key"))
        offers = _get_value(store.get(bucket, offers_key)) if offers_key else None
        if not offers:
            return _err("no offers stored; call remember_flight_offers first")
        idx = _to_int(index)
        if idx is None or idx < 0 or idx >= len(offers):
            return _err(f"index out of range 0..{len(offers)-1}")
        # Persist selection snapshot (exact offer)
        selection = {"selected_index": idx, "selected_offer": offers[idx]}
        store.put(bucket, "selection", selection)
        return _ok("selection stored", selected_index=idx)

    @tool
    def get_selection(config: Optional[RunnableConfig] = None) -> str:
        """Retrieve the current selection."""
        tid = _thread_id(config); bucket = _ns(tid)
        return json.dumps(_get_value(store.get(bucket, "selection"), {"selected_index": None, "selected_offer": None}))

    @tool
    def remember_priced_offer(priced_offer_json: str, config: Optional[RunnableConfig] = None) -> str:
        """
        Persist a PRICED offer (exact JSON object). Returns a priced_offer_key.
        """
        tid = _thread_id(config); bucket = _ns(tid)
        try:
            obj = json.loads(priced_offer_json)
            if not isinstance(obj, dict):
                return _err("priced_offer_json must be a JSON object")
        except Exception as e:
            return _err(f"invalid JSON: {e}")
        key = f"priced:{uuid.uuid4()}"
        store.put(bucket, key, obj)
        store.put(bucket, "current_priced_offer_key", key)
        return _ok("priced offer stored", priced_offer_key=key)

    @tool
    def get_priced_offer(priced_offer_key: Optional[str] = None, config: Optional[RunnableConfig] = None) -> str:
        """Retrieve a priced offer by key. If key omitted, use 'current_priced_offer_key'."""
        tid = _thread_id(config); bucket = _ns(tid)
        key = priced_offer_key or _get_value(store.get(bucket, "current_priced_offer_key"))
        return json.dumps(_get_value(store.get(bucket, key), {}))
    return set_selection, get_selection, remember_priced_offer, get_priced_offer


def make_confirmation_and_traveler_tools(store):
    @tool
    def set_confirmation(
        status: Optional[str] = None,  # "none" | "pending" | "confirmed"
        amadeus_pnr: Optional[str] = None,
        tracking_pnr: Optional[str] = None,
        config: Optional[RunnableConfig] = None,
    ) -> str:
        """Set booking confirmation status and PNR information."""
        tid = _thread_id(config); bucket = _ns(tid)
        confirm = _get_value(store.get(bucket, "confirmation"), {"status": "none"})
        if status is not None:
            if status not in ("none", "pending", "confirmed"):
                return _err("status must be one of: none|pending|confirmed")
            confirm["status"] = status
        if amadeus_pnr is not None:
            confirm["amadeus_pnr"] = amadeus_pnr.strip()
        if tracking_pnr is not None:
            confirm["tracking_pnr"] = tracking_pnr.strip()
        store.put(bucket, "confirmation", confirm)
        return _ok("confirmation updated", confirmation=confirm)

    @tool
    def get_confirmation(config: Optional[RunnableConfig] = None) -> str:
        """Retrieve current booking confirmation status and PNR information."""
        tid = _thread_id(config); bucket = _ns(tid)
        return json.dumps(_get_value(store.get(bucket, "confirmation"), {"status": "none"}))

    @tool
    def set_traveler(
        first_name: Optional[str] = None,
        last_name: Optional[str] = None,
        date_of_birth: Optional[str] = None,
        email: Optional[str] = None,
        phone: Optional[str] = None,
        config: Optional[RunnableConfig] = None,
    ) -> str:
        """Set traveler information for the booking."""
        tid = _thread_id(config); bucket = _ns(tid)
        travelers = _get_value(store.get(bucket, "travelers"), {"primary": {}})
        primary = travelers.get("primary") or {}
        if first_name is not None: primary["first_name"] = first_name.strip()
        if last_name is not None: primary["last_name"] = last_name.strip()
        if date_of_birth is not None: primary["date_of_birth"] = date_of_birth.strip()
        if email is not None: primary["email"] = email.strip()
        if phone is not None: primary["phone"] = phone.strip()
        travelers["primary"] = primary
        store.put(bucket, "travelers", travelers)
        return _ok("traveler updated", primary=primary)

    @tool
    def get_traveler(config: Optional[RunnableConfig] = None) -> str:
        """Retrieve current traveler information."""
        tid = _thread_id(config); bucket = _ns(tid)
        return json.dumps(_get_value(store.get(bucket, "travelers"), {"primary": {}}))
    return set_confirmation, get_confirmation, set_traveler, get_traveler
