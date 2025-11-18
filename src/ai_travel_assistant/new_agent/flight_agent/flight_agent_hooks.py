# flight_pre_hook.py
from __future__ import annotations
from typing import Dict, Any, Optional, Tuple
from langchain_core.messages import SystemMessage
from langchain_core.runnables import ensure_config

def make_pre_model_hook(store):
    def _tid() -> str:
        """Extract thread_id from the current execution context."""
        try:
            config = ensure_config()
            return config.get("configurable", {}).get("thread_id", "default")
        except Exception:
            return "default"

    def _ns(thread_id: str) -> Tuple[str, str]:
        return ("flight", thread_id)

    def pre_model_hook(state: Dict[str, Any]) -> Dict[str, Any]:
        # state parameter required by hook signature, but we use ensure_config() for thread_id
        tid = _tid(); bucket = _ns(tid)

        # Extract .value from Item objects returned by store.get()
        slots_item = store.get(bucket, "slots")
        slots = slots_item.value if slots_item else {}

        offers_key_item = store.get(bucket, "current_offers_key")
        offers_key = offers_key_item.value if offers_key_item else None

        summaries_key_item = store.get(bucket, "current_summaries_key")
        summaries_key = summaries_key_item.value if summaries_key_item else None

        count_item = store.get(bucket, "current_offers_count")
        count = count_item.value if count_item else 0

        selection_item = store.get(bucket, "selection")
        selection = selection_item.value if selection_item else {}
        selected_index = selection.get("selected_index") if selection else None

        priced_key_item = store.get(bucket, "current_priced_offer_key")
        priced_key = priced_key_item.value if priced_key_item else None

        confirmation_item = store.get(bucket, "confirmation")
        confirmation = confirmation_item.value if confirmation_item else {"status": "none"}

        origin = slots.get("origin_iata") or "∅"
        dest   = slots.get("destination_iata") or "∅"
        dep    = slots.get("departure_date") or "∅"
        ret    = slots.get("return_date") or "∅"
        adults = slots.get("adults") or 1

        lines = [
            "=== FLIGHT BOOKING STATE (CRITICAL) ===",
            f"Slots: origin={origin}, dest={dest}, date={dep}, return={ret}, adults={adults}",
            f"Stored Offers: {'YES - ' + str(count) + ' offers available' if offers_key else 'NO - must search first'}",
            f"User Selection: {'YES - index ' + str(selected_index) if selected_index is not None else 'NO - awaiting selection'}",
            f"Priced Offer: {'YES - ready for booking' if priced_key else 'NO - must price selection first'}",
            f"Booking Status: {confirmation.get('status','none')} | PNR: {confirmation.get('amadeus_pnr','none')}",
            "",
            "=== CRITICAL RULES (MUST FOLLOW) ===",
        ]

        # Add context-specific guardrails based on current state
        if offers_key and count > 0 and selected_index is None:
            lines.append(f"⚠️  YOU ALREADY HAVE {count} OFFERS STORED - DO NOT SEARCH AGAIN!")
            lines.append(f"⚠️  User needs to select from existing offers using set_selection(index=...)")
        elif offers_key and selected_index is not None and not priced_key:
            lines.append(f"⚠️  Selection made (index={selected_index}) - DO NOT SEARCH AGAIN!")
            lines.append(f"⚠️  Call get_selection() then price_flight_offer() with the exact offer")
        elif not offers_key:
            lines.append("✓ No offers stored yet - search is needed")
            lines.append("✓ After search, MUST call remember_flight_offers()")

        lines.extend([
            "",
            "General rules:",
            "- NEVER call amadeus_search_flights if offers are already stored (count > 0)",
            "- NEVER re-search when user selects an option - use set_selection() instead",
            "- ALWAYS call remember_flight_offers immediately after search",
            "- ALWAYS use get_selection() to retrieve the exact offer for pricing",
        ])
        return {"messages": [SystemMessage(content="\n".join(lines))]}
    return pre_model_hook
