from __future__ import annotations
import json
from langchain_core.tools import tool

@tool
def hotels_tool(city: str, start_date: str, end_date: str, guests: int = 1) -> str:
    """Search hotels (mock). Returns a JSON array of hotels."""
    payload = [{
        "name": "Hotel Central", "city": city,
        "check_in": start_date, "check_out": end_date,
        "price": {"amount": 95.0, "currency": "EUR"},
        "guests": guests
    }]
    return json.dumps(payload)
